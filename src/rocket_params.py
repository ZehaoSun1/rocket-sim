"""
Rocket physical parameters for both 3DOF (Phase 1) and 6DOF (Phase 2+).

All units are SI unless otherwise noted: kg, m, N, s, rad.
"""

import numpy as np
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class RocketParams:
    """
    Describes a rocket's mass, motor, and aerodynamic properties.

    Required fields (no defaults) must be specified for every rocket.
    Optional 6DOF fields have defaults and only matter for Phase 2+.
    """

    # ── Mass ─────────────────────────────────────────────────────────────────
    mass_wet: float   # Total lift-off mass, propellant included (kg)
    mass_dry: float   # Mass after all propellant is consumed (kg)

    # ── Motor ────────────────────────────────────────────────────────────────
    avg_thrust: float  # Average (or constant) thrust during burn (N)
    burn_time: float   # Motor burn duration (s); also used as the time axis
                       # boundary for the thrust-curve model

    # ── Aerodynamics (axial) ─────────────────────────────────────────────────
    drag_coeff: float    # Axial drag coefficient Cd (dimensionless)
    ref_diameter: float  # Body-tube outer diameter, used as reference length (m)

    # ── 6DOF: rotational inertia ─────────────────────────────────────────────
    # Moment of inertia about the pitch/yaw axes (I_yy = I_zz for a symmetric body).
    # Approximated as a solid cylinder: I ≈ m*L²/12 + m*r²/4
    # For our rocket (m≈0.45 kg, L≈0.5 m, r=0.027 m): I ≈ 0.009 kg·m²
    I_transverse: float = 0.009   # kg·m²

    # Moment of inertia about the roll axis (I_xx). Much smaller than I_transverse.
    # For a solid cylinder: I_roll ≈ m*r²/2 ≈ 0.5*0.45*0.027² ≈ 0.000164 kg·m²
    I_roll: float = 0.00016       # kg·m²

    # ── 6DOF: CP/CG positions ────────────────────────────────────────────────
    # Both measured from the NOSE, along the body axis (m).
    # STABILITY REQUIREMENT: x_cp_from_nose > x_cg_from_nose
    #   (CP must be aft of CG; difference divided by diameter = "stability margin")
    #   Typical range for hobby rockets: 1–2 calibers.
    x_cg_from_nose: float = 0.22   # m  (≈ 44% of a 0.5 m rocket)
    x_cp_from_nose: float = 0.29   # m  (≈ 58% of body length)
    # stability_margin = (0.29 - 0.22) / 0.054 ≈ 1.3 calibers

    # ── 6DOF: aerodynamic coefficients ───────────────────────────────────────
    # Normal force coefficient slope (per radian).
    # For a finned rocket, Barrowman's method gives ~10–15 /rad.
    cn_alpha: float = 12.0   # 1/rad

    # Pitch damping derivative (dimensionless, negative = damping).
    # Relates pitching moment to non-dimensional pitch rate q_hat = ω*L/(2*V).
    # Typical range: −10 to −20 for hobby rockets.
    C_mq: float = -10.0

    # Body length (m); used as reference length for pitch damping.
    body_length: float = 0.5   # m

    # ── Parachute ────────────────────────────────────────────────────────────
    chute_cd: float   = 1.5    # Parachute drag coefficient (round canopy ≈ 1.5)
    chute_area: float = 0.20   # Parachute reference area (m²); ~50 cm diameter

    # ── Thrust curve (optional) ───────────────────────────────────────────────
    # If provided, this Nx2 array [[t1,F1],[t2,F2],...] replaces the constant
    # avg_thrust model. Loaded via load_thrust_curve().
    thrust_curve: np.ndarray = field(default=None, repr=False)

    # ── Derived properties ───────────────────────────────────────────────────

    @property
    def mass_propellant(self) -> float:
        return self.mass_wet - self.mass_dry

    @property
    def ref_area(self) -> float:
        """Cross-sectional reference area (m²)."""
        return np.pi * (self.ref_diameter / 2.0) ** 2

    @property
    def stability_margin_calibers(self) -> float:
        """(CP − CG) / diameter in 'calibers' (standard stability measure)."""
        return (self.x_cp_from_nose - self.x_cg_from_nose) / self.ref_diameter

    def mass_at(self, t: float) -> float:
        """
        Rocket mass as a function of time.

        Linear propellant burn: dm/dt = −mass_propellant / burn_time
        for 0 ≤ t ≤ burn_time, then constant at mass_dry.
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

        Uses piecewise-linear interpolation of the thrust curve if one has
        been loaded; otherwise falls back to the constant avg_thrust model.
        """
        if self.thrust_curve is not None:
            # np.interp extrapolates to 0 outside the data range (left/right=0.0)
            return float(np.interp(
                t,
                self.thrust_curve[:, 0],
                self.thrust_curve[:, 1],
                left=0.0, right=0.0,
            ))
        return self.avg_thrust if 0.0 <= t <= self.burn_time else 0.0

    def load_thrust_curve(self, filepath: str | Path) -> "RocketParams":
        """
        Load a thrust curve from a CSV file (time_s, thrust_N columns).
        Lines beginning with '#' and non-numeric header rows are both skipped.
        Returns self to allow chaining.
        """
        rows = []
        with open(filepath, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                try:
                    parts = [float(x) for x in line.split(",")]
                    if len(parts) >= 2:
                        rows.append(parts[:2])
                except ValueError:
                    continue   # skip any header row with text
        if not rows:
            raise ValueError(f"No numeric data found in thrust curve file: {filepath}")
        self.thrust_curve = np.array(rows)
        return self


# ── Default rockets ───────────────────────────────────────────────────────────

# Phase 1 / Phase 2 baseline (constant-thrust model)
DEFAULT_ROCKET = RocketParams(
    mass_wet=0.5,
    mass_dry=0.4,
    avg_thrust=50.0,
    burn_time=2.0,
    drag_coeff=0.4,
    ref_diameter=0.054,
)

# Phase 2 rocket: same airframe, but with the realistic thrust curve loaded.
# Call load_thrust_curve() before using in 6DOF simulation.
def make_6dof_rocket(thrust_curve_path: str | Path | None = None) -> RocketParams:
    """
    Create a RocketParams instance fully configured for 6DOF simulation.
    Optionally loads a thrust curve CSV from thrust_curve_path.
    """
    rocket = RocketParams(
        mass_wet=0.5,
        mass_dry=0.4,
        avg_thrust=50.0,   # used as fallback if no curve loaded
        burn_time=2.0,
        drag_coeff=0.4,
        ref_diameter=0.054,
        I_transverse=0.009,
        I_roll=0.00016,
        x_cg_from_nose=0.22,
        x_cp_from_nose=0.29,
        cn_alpha=12.0,
        C_mq=-10.0,
        body_length=0.5,
        chute_cd=1.5,
        chute_area=0.20,
    )
    if thrust_curve_path is not None:
        rocket.load_thrust_curve(thrust_curve_path)
    return rocket
