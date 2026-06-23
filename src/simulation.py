"""
Phase 1 simulation runner: integrates the 3DOF vertical equations of motion
using RK4 until the rocket returns to ground level.
"""

import numpy as np

from src.integrator import rk4_step
from src.physics import equations_of_motion, RHO_SEA_LEVEL


def run_simulation(
    rocket,
    dt: float = 0.01,
    t_max: float = 300.0,
    air_density: float = RHO_SEA_LEVEL,
) -> dict:
    """
    Integrate vertical 3DOF equations of motion using RK4.

    Integration stops when either:
      • the rocket returns to altitude ≤ 0 after having launched, or
      • t_max is reached (safety limit).

    Args:
        rocket      : RocketParams instance
        dt          : time step (s); 0.01 s gives good accuracy for hobby rockets
        t_max       : maximum integration time (s)
        air_density : air density ρ (kg/m³); override to 0.0 to disable drag

    Returns:
        dict with keys:
            'time'     : 1-D array, time stamps (s)
            'altitude' : 1-D array, altitude above launch site (m)
            'velocity' : 1-D array, vertical velocity, + = up (m/s)
    """

    def ode(t: float, state: np.ndarray) -> np.ndarray:
        return equations_of_motion(t, state, rocket, air_density)

    # Initial state: sitting on the launch pad, at rest
    t = 0.0
    y = np.array([0.0, 0.0])  # [altitude (m), velocity (m/s)]

    times  = [t]
    states = [y.copy()]

    has_launched = False  # true once the rocket is clearly off the pad

    while t < t_max:
        y = rk4_step(ode, t, y, dt)
        t += dt

        times.append(t)
        states.append(y.copy())

        altitude = y[0]

        # Detect liftoff: rocket is meaningfully above the pad
        if altitude > 0.5:
            has_launched = True

        # Stop integration once the rocket reaches the ground after launch
        if has_launched and altitude <= 0.0:
            break

    times  = np.array(times)
    states = np.array(states)

    return {
        "time":     times,
        "altitude": states[:, 0],
        "velocity": states[:, 1],
    }
