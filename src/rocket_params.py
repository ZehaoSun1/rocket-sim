"""
Rocket physical parameters for Phase 1 (3DOF vertical simulation).

All units are SI unless otherwise noted: kg, m, N, s.
"""

import numpy as np
from dataclasses import dataclass


@dataclass
class RocketParams:
    """
    Describes a rocket's mass, motor, and aerodynamic properties.

    Phase 1 uses a constant-thrust motor model; Phase 2 will replace
    avg_thrust/burn_time with a thrust curve loaded from a file.
    """

    # ── Mass ─────────────────────────────────────────────────────────────
    mass_wet: float   # Total lift-off mass, propellant included (kg)
    mass_dry: float   # Mass after all propellant is consumed (kg)

    # ── Motor (constant-thrust model) ────────────────────────────────────
    avg_thrust: float  # Constant thrust during burn (N)
    burn_time: float   # Motor burn duration (s)

    # ── Aerodynamics ─────────────────────────────────────────────────────
    drag_coeff: float    # Drag coefficient Cd (dimensionless)
    ref_diameter: float  # Body-tube outer diameter used as reference (m)

    # ── Derived properties ───────────────────────────────────────────────

    @property
    def mass_propellant(self) -> float:
        """Propellant mass = wet mass − dry mass (kg)."""
        return self.mass_wet - self.mass_dry

    @property
    def ref_area(self) -> float:
        """Cross-sectional reference area from body diameter (m²)."""
        return np.pi * (self.ref_diameter / 2.0) ** 2

    def mass_at(self, t: float) -> float:
        """
        Rocket mass as a function of time.

        Assumes propellant burns at a constant mass-flow rate (linear
        decrease). This is the simplest physical model; Phase 2 can
        refine it using a measured propellant regression curve.

            dm/dt = −(mass_propellant / burn_time)  for 0 ≤ t ≤ burn_time
            m(t)  = mass_wet − mass_propellant * (t / burn_time)
        """
        if t <= 0.0:
            return self.mass_wet
        elif t >= self.burn_time:
            return self.mass_dry
        else:
            return self.mass_wet - self.mass_propellant * (t / self.burn_time)

    def thrust_at(self, t: float) -> float:
        """
        Thrust force (N) as a function of time.

        Constant during the burn window, zero before ignition and after
        burnout. Phase 2 will replace this with a piecewise-linear
        interpolation of a real thrust curve.
        """
        return self.avg_thrust if 0.0 <= t <= self.burn_time else 0.0


# ── Default test rocket ───────────────────────────────────────────────────────
# Loosely inspired by a hobby mid-power rocket on an F-class motor.
#   Total impulse ≈ 50 N × 2 s = 100 N·s  →  high-end F / low G class
#   T/W at liftoff  = 50 / (0.5 × 9.81) ≈ 10.2  (well above the 1.0 needed)
DEFAULT_ROCKET = RocketParams(
    mass_wet=0.5,        # kg  (500 g all-up)
    mass_dry=0.4,        # kg  (100 g propellant)
    avg_thrust=50.0,     # N
    burn_time=2.0,       # s
    drag_coeff=0.4,      # Cd — typical for a well-finished tube-finned rocket
    ref_diameter=0.054,  # m   (54 mm body tube)
)
