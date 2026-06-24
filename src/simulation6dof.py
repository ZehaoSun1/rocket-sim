"""
6DOF simulation runner.

Integrates the 6DOF equations of motion (13-element state vector) using
the same RK4 stepper as Phase 1. Extra responsibilities versus the 3DOF runner:

  1. Quaternion renormalization after every RK4 step (integration drift
     causes |q| to creep away from 1; renormalizing keeps the rotation valid).
  2. Apogee detection: watch for vertical velocity going negative after launch.
  3. Parachute deployment: switch aerodynamic model at apogee.
  4. Landing detection: z ≤ 0 after launch.

Initial conditions allow a small launch-rail cant angle (degrees from vertical)
in a given azimuth direction. This is the dominant source of lateral dispersion
and is also what triggers weathercocking to become visible.
"""

import numpy as np

from src.integrator       import rk4_step
from src.physics6dof      import equations_of_motion_6dof
from src import quaternion_utils as qu
from src.atmosphere       import density_at
from src.wind             import NO_WIND


def _initial_state(cant_angle_deg: float = 0.0, cant_azimuth_deg: float = 0.0) -> np.ndarray:
    """
    Build the initial 13-element state vector.

    Args:
        cant_angle_deg   : tilt from vertical (deg); 0 = perfectly vertical
        cant_azimuth_deg : direction of cant (deg CW from North); e.g. 90 = East

    The launch rail cant is encoded as a small rotation of the initial
    quaternion away from the identity (rocket pointing straight up).
    """
    pos   = np.zeros(3)
    vel   = np.zeros(3)
    omega = np.zeros(3)

    if cant_angle_deg == 0.0:
        q = np.array([1.0, 0.0, 0.0, 0.0])   # identity: body-Z = world-Z
    else:
        theta = np.radians(cant_angle_deg)
        phi   = np.radians(cant_azimuth_deg)

        # Rotation axis: perpendicular to world-Z in the direction of the cant.
        # Cant "toward azimuth phi" means tilting body-Z toward direction phi.
        # Rotation axis is 90° behind the cant direction (right-hand rule).
        rot_axis = np.array([-np.cos(phi), np.sin(phi), 0.0])
        rot_axis /= np.linalg.norm(rot_axis)

        q = np.array([
            np.cos(theta / 2.0),
            *(np.sin(theta / 2.0) * rot_axis),
        ])

    return np.concatenate([pos, vel, q, omega])


def run_simulation_6dof(
    rocket,
    wind=None,
    atmosphere_fn=density_at,
    cant_angle_deg: float = 2.0,
    cant_azimuth_deg: float = 90.0,   # default: cant toward East
    thrust_scale: float = 1.0,        # multiplicative motor impulse factor
    chute_delay_s: float = 0.0,       # seconds of free-fall after apogee before chute opens
    dt: float = 0.01,
    t_max: float = 400.0,
) -> dict:
    """
    Integrate 6DOF equations of motion until landing.

    Args:
        rocket           : RocketParams with 6DOF fields populated
        wind             : WindModel (or None for calm air)
        atmosphere_fn    : callable(altitude_m) -> rho
        cant_angle_deg   : launch rail tilt from vertical (deg)
        cant_azimuth_deg : direction of that tilt (deg CW from North)
        dt               : time step (s)
        t_max            : safety limit (s)

    Returns dict with keys:
        time       : (N,)   time stamps (s)
        pos        : (N,3)  position [x,y,z] world ENU (m)
        vel        : (N,3)  velocity [vx,vy,vz] world ENU (m/s)
        quat       : (N,4)  quaternion [w,x,y,z]
        omega      : (N,3)  body angular velocity (rad/s)
        nose_world : (N,3)  nose unit vector in world frame (for tilt angle)
        chute_time : float  time of parachute deployment (s), or None
    """
    if wind is None:
        wind = NO_WIND

    y = _initial_state(cant_angle_deg, cant_azimuth_deg)

    times     = [0.0]
    states    = [y.copy()]

    has_launched      = False
    chute_deployed    = False
    chute_time        = None
    was_ascending     = False
    apogee_time       = None   # time when descent began; chute opens after chute_delay_s
    numerically_valid = True   # set False if quaternion overflows to NaN

    t = 0.0

    def ode(t_: float, y_: np.ndarray) -> np.ndarray:
        return equations_of_motion_6dof(
            t_, y_, rocket,
            atmosphere_fn=atmosphere_fn,
            wind=wind,
            chute_deployed=chute_deployed,
            thrust_scale=thrust_scale,
        )

    # Physical cap on angular rate.  The linear aero model (cn_alpha·α, C_mq·ω)
    # is only valid for moderate angular rates; beyond this the rocket is in a
    # deep tumble and the real damping would limit spin rate.  Clamping prevents
    # the RK4 intermediate sub-steps from amplifying omega into numerical blow-up.
    OMEGA_MAX = 50.0   # rad/s  (≈ 8 Hz — already extremely fast for a hobby rocket)

    while t < t_max:
        y = rk4_step(ode, t, y, dt)
        t += dt

        # Clamp angular rate before it can overflow intermediate RK4 substeps.
        omega_mag = np.linalg.norm(y[10:13])
        if omega_mag > OMEGA_MAX:
            y[10:13] *= OMEGA_MAX / omega_mag

        # Guard against Inf/NaN in any state variable (should be rare after clamping).
        if not np.isfinite(y).all():
            numerically_valid = False
            break
        q_norm = np.linalg.norm(y[6:10])
        if q_norm > 1e-10:
            y[6:10] /= q_norm

        times.append(t)
        states.append(y.copy())

        altitude = y[2]
        vz       = y[5]

        if altitude > 0.5:
            has_launched = True

        if has_launched and vz > 0.0:
            was_ascending = True

        # Apogee detection: note time when descent begins, then wait for chute_delay_s.
        # A positive delay models a parachute ejection charge that fires late.
        if was_ascending and vz < 0.0 and not chute_deployed:
            if apogee_time is None:
                apogee_time = t
            if t >= apogee_time + chute_delay_s:
                chute_deployed = True
                chute_time     = t

        # Landing: back at ground level after launch
        if has_launched and altitude <= 0.0:
            break

    times  = np.array(times)
    states = np.array(states)

    # Compute nose unit vectors for each time step (for tilt-angle plots)
    nose_world = np.array([
        qu.rotate_vector(states[i, 6:10], np.array([0.0, 0.0, 1.0]))
        for i in range(len(times))
    ])

    return {
        "time":             times,
        "pos":              states[:, 0:3],
        "vel":              states[:, 3:6],
        "quat":             states[:, 6:10],
        "omega":            states[:, 10:13],
        "nose_world":       nose_world,
        "chute_time":       chute_time,
        "numerically_valid": numerically_valid,
    }
