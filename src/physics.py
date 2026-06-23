"""
3DOF vertical equations of motion for a point-mass rocket.

The rocket is modelled as a particle moving along the vertical (z) axis.
Three forces act on it at every instant:

  1. Thrust   T(t)  — produced by the motor, acts upward (+z) during burn
  2. Drag     F_d   — aerodynamic resistance, always opposes velocity
  3. Weight   W     — gravitational pull, acts downward (−z) at all times

Applying Newton's 2nd Law along the vertical axis:

    m(t) · a = T(t) − F_d − m(t)·g

    a = [T(t) − F_d] / m(t) − g          ← equation implemented below

Drag force (magnitude):
    F_d = ½ · ρ · v² · Cd · A_ref

Using v·|v| instead of v² automatically handles the sign:
    v > 0 (ascending)  → F_d > 0 → subtracts from net upward force
    v < 0 (descending) → F_d < 0 → adds to net upward force (slows descent)
"""

import numpy as np

# Standard gravitational acceleration at Earth's surface (m/s²)
G_ACCEL: float = 9.80665

# ISA sea-level air density (kg/m³) — used as a constant in Phase 1.
# Phase 2 will replace this with the U.S. Standard Atmosphere model.
RHO_SEA_LEVEL: float = 1.225


def equations_of_motion(
    t: float,
    state: np.ndarray,
    rocket,
    air_density: float = RHO_SEA_LEVEL,
) -> np.ndarray:
    """
    Compute the time derivative of the vertical state vector.

    State:   [altitude (m),      vertical_velocity (m/s)]
    Returns: [d(altitude)/dt,    d(velocity)/dt        ]
             = [velocity,        acceleration           ]

    Args:
        t           : current simulation time (s)
        state       : current [altitude, velocity]
        rocket      : RocketParams instance
        air_density : air density ρ (kg/m³); set to 0.0 to disable drag
    """
    altitude, velocity = state

    m = rocket.mass_at(t)    # current rocket mass (kg)
    T = rocket.thrust_at(t)  # thrust force (N), upward

    # Drag force: ½ρ·v|v|·Cd·A  — v|v| preserves the sign of velocity
    F_drag = (
        0.5 * air_density
        * velocity * abs(velocity)
        * rocket.drag_coeff
        * rocket.ref_area
    )

    # Newton's 2nd Law: a = (T − F_drag) / m − g
    acceleration = (T - F_drag) / m - G_ACCEL

    # State derivative: [dz/dt, dv/dt]
    return np.array([velocity, acceleration])
