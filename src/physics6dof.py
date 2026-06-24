"""
6-degree-of-freedom (6DOF) equations of motion for a rocket.

STATE VECTOR  y[13]:
    y[0:3]   position   [x, y, z]   world ENU frame  (m)
    y[3:6]   velocity   [vx,vy,vz]  world ENU frame  (m/s)
    y[6:10]  quaternion [w, x, y, z] body→world rotation
    y[10:13] angular velocity [ωx,ωy,ωz]  body frame  (rad/s)

COORDINATE FRAMES:
    World (ENU): X = East, Y = North, Z = Up
    Body:        body-Z axis points from tail toward nose (longitudinal axis)
                 body-X and body-Y are transverse (pitch/yaw axes)

QUATERNION CONVENTION:
    q = [w, x, y, z]  (scalar first, Hamilton).
    rotate_vector(q, v) converts v from body to world frame.
    Initial condition for a vertical rocket: q = [1,0,0,0] (identity).

FORCES MODELLED:
    1. Thrust      — along body-Z axis in world frame
    2. Axial drag  — opposing relative velocity (body velocity vs. air)
    3. Normal force (aerodynamic lift) — perpendicular to body axis,
                     acts at the center of pressure (CP)
    4. Gravity     — downward (-Z world)

MOMENTS MODELLED:
    1. Restoring moment — normal force at CP creates a torque about CG
                          that aligns the rocket axis with the relative wind
                          (weathercocking for a stable rocket, CP aft of CG)
    2. Pitch damping    — moment opposing transverse angular rate, proportional
                          to the pitch-damping derivative C_mq
"""

import numpy as np
from src import quaternion_utils as qu
from src.atmosphere import density_at
from src.physics import G_ACCEL        # reuse the constant from Phase 1


def equations_of_motion_6dof(
    t: float,
    y: np.ndarray,
    rocket,
    atmosphere_fn=density_at,
    wind=None,
    chute_deployed: bool = False,
    thrust_scale: float = 1.0,
) -> np.ndarray:
    """
    Compute dy/dt for the 13-element 6DOF state vector.

    Args:
        t              : current time (s)
        y              : state vector [pos(3), vel(3), quat(4), omega(3)]
        rocket         : RocketParams instance (with 6DOF fields populated)
        atmosphere_fn  : callable(altitude_m) -> rho (kg/m³)
        wind           : WindModel instance (or None for calm air)
        chute_deployed : if True, use parachute drag and kill rotational dynamics

    Returns:
        dy_dt : time derivative of y (length 13)
    """
    pos   = y[0:3]
    vel   = y[3:6]
    q     = y[6:10]
    omega = y[10:13]   # angular velocity in body frame (rad/s)

    altitude = pos[2]
    rho = atmosphere_fn(altitude)
    m   = rocket.mass_at(t)

    # ── Orientation ──────────────────────────────────────────────────────────
    # body-Z axis (nose direction) expressed in world frame
    nose_world = qu.rotate_vector(q, np.array([0.0, 0.0, 1.0]))

    # ── Relative velocity (body vs. air) ────────────────────────────────────
    wind_vel = wind.velocity_at(altitude) if wind is not None else np.zeros(3)
    v_rel    = vel - wind_vel          # velocity of rocket body relative to air
    v_mag    = np.linalg.norm(v_rel)

    # ── Thrust ───────────────────────────────────────────────────────────────
    # thrust_scale lets Monte Carlo vary total impulse (motor-to-motor variance).
    T = rocket.thrust_at(t) * thrust_scale
    F_thrust = T * nose_world          # thrust acts along body-Z in world frame

    # ── Gravity ──────────────────────────────────────────────────────────────
    F_gravity = np.array([0.0, 0.0, -m * G_ACCEL])

    # ── Aerodynamic forces and moments ───────────────────────────────────────
    if chute_deployed:
        # After parachute opens: large drag opposing motion, no lift, no moment
        if v_mag > 1e-4:
            chute_drag = (
                0.5 * rho * v_mag**2
                * rocket.chute_cd * rocket.chute_area
            )
            F_drag_world = -chute_drag * (v_rel / v_mag)
        else:
            F_drag_world = np.zeros(3)

        F_normal   = np.zeros(3)
        M_aero     = np.zeros(3)   # no aerodynamic moment under chute

    elif v_mag < 1.0:
        # Very low speed: aerodynamic forces negligible, avoid divide-by-zero
        F_drag_world = np.zeros(3)
        F_normal     = np.zeros(3)
        M_aero       = np.zeros(3)

    else:
        q_dyn = 0.5 * rho * v_mag**2      # dynamic pressure (Pa)

        # ── Axial drag (opposes relative velocity) ────────────────────────
        # F_drag = Cd * A * q_dyn, opposing v_rel
        F_drag_world = -(rocket.drag_coeff * rocket.ref_area * q_dyn) * (v_rel / v_mag)

        # ── Angle of attack α ─────────────────────────────────────────────
        # α = angle between body-Z and the relative velocity vector
        # v_rel · nose_world = v_mag * cos(α) (signed; positive when nearly aligned)
        v_rel_hat    = v_rel / v_mag
        cos_a        = np.clip(np.dot(nose_world, v_rel_hat), -1.0, 1.0)

        # Component of v_rel perpendicular to body axis (drives normal force)
        v_perp       = v_rel_hat - cos_a * nose_world
        sin_a        = np.linalg.norm(v_perp)   # = sin(α) for α in [0, π]

        if sin_a > 1e-6:
            alpha        = np.arcsin(min(sin_a, 1.0))   # angle of attack (rad)
            n_hat        = v_perp / sin_a                # unit vector: perp. to nose, toward v_rel

            # Normal force: N = cn_alpha * α * q_dyn * A_ref
            # The air pushes the rocket OPPOSITE to the body's transverse motion
            # through the air (if body drifts west through air, air pushes east).
            # Force is in the -n_hat direction (n_hat = v_perp/|v_perp| = direction
            # of body transverse motion through air).
            #
            # IMPORTANT: clamp alpha to 20 deg before applying the linear model.
            # cn_alpha * alpha is only valid for small angles (< ~15–20 deg).
            # Beyond that the rocket enters aerodynamic stall and the real force
            # levels off; the linear model would otherwise over-estimate the force
            # and cause numerical blow-up during large-angle intermediate RK4 evals.
            alpha_clamped = min(alpha, np.radians(20.0))
            N = rocket.cn_alpha * alpha_clamped * q_dyn * rocket.ref_area
            F_normal = N * (-n_hat)   # negative: air pushes opposite to body motion

            # ── Restoring moment about CG ─────────────────────────────────
            # Vector from CG to CP in world frame.
            # CP is aft of CG: distance = x_cp - x_cg (both measured from nose).
            # "Aft" means in the -nose_world direction.
            stab_arm     = rocket.x_cp_from_nose - rocket.x_cg_from_nose   # > 0 for stable
            r_cg_to_cp   = -stab_arm * nose_world   # vector from CG toward tail

            M_aero_world = np.cross(r_cg_to_cp, F_normal)

            # ── Pitch damping moment ──────────────────────────────────────
            # Opposes transverse angular rate; standard non-dimensional form:
            #   M_damp = C_mq * (ω_T * L / (2*V)) * q_dyn * A_ref * L
            # where ω_T = transverse angular rate, L = body_length.
            #
            # In body frame: transverse components of omega are [omega_x, omega_y]
            # (omega_z = roll, not driven by pitching moment).
            # C_mq is negative, so M_damp opposes positive omega.
            L              = rocket.body_length
            omega_body     = omega.copy()
            omega_transverse_body = np.array([omega_body[0], omega_body[1], 0.0])
            M_damp_body    = (
                rocket.C_mq
                * (L / (2.0 * v_mag))
                * q_dyn * rocket.ref_area * L
                * omega_transverse_body
            )
            # Convert damping moment from body to world frame
            M_damp_world  = qu.rotate_vector(q, M_damp_body)

            M_aero = M_aero_world + M_damp_world

        else:
            # No angle of attack → no normal force or restoring moment
            F_normal = np.zeros(3)
            M_aero   = np.zeros(3)

    # ── Translational acceleration ────────────────────────────────────────────
    F_total = F_thrust + F_drag_world + F_normal + F_gravity
    accel   = F_total / m

    # ── Quaternion kinematics: dq/dt = 0.5 * q ⊗ [0, ω_body] ───────────────
    # This propagates the body orientation forward in time.
    omega_pure = np.array([0.0, omega[0], omega[1], omega[2]])
    dq         = 0.5 * qu.multiply(q, omega_pure)

    # ── Rotational dynamics (Euler's equation in body frame) ─────────────────
    # I * dω/dt = M_body − ω × (I * ω)
    # where I = diag(I_roll, I_trans, I_trans)
    if chute_deployed:
        # Under parachute the rocket tumbles freely; we stop driving rotation
        domega = np.zeros(3)
    else:
        # Convert aerodynamic moment to body frame
        M_body = qu.rotate_vector_inv(q, M_aero)

        # Body-X and body-Y are the TRANSVERSE (pitch/yaw) axes → I_transverse.
        # Body-Z is the LONGITUDINAL (roll) axis → I_roll.
        I  = np.diag([rocket.I_transverse, rocket.I_transverse, rocket.I_roll])
        Iw = I @ omega                        # I * ω
        gyro = np.cross(omega, Iw)            # ω × (I*ω)  [gyroscopic term]
        domega = np.linalg.solve(I, M_body - gyro)

    return np.concatenate([vel, accel, dq, domega])
