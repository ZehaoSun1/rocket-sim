"""
Simple wind shear model for Phase 2.

Real atmospheric wind varies in both speed and direction with altitude (wind
shear). For a first-order simulation the most common engineering model is the
power-law wind profile:

    v_wind(z) = v_ref * (z / z_ref)^alpha

where:
    v_ref  = wind speed at reference height z_ref (typically 10 m, per WMO)
    alpha  = shear exponent (0.143 = 1/7, typical for open terrain / Hellmann)

At z < z_ref the profile is clamped to v_ref so we don't extrapolate to zero
right at the surface (winds are gusty and rarely zero at 0 m in the real world,
but any value there is fine for dispersion modelling).

The wind blows in a fixed horizontal direction in the world (ENU) frame;
direction is measured as degrees clockwise from North (meteorological convention).
"""

import numpy as np


class WindModel:
    """
    Constant-direction power-law wind shear.

    Attributes:
        speed_at_10m : wind speed at the reference height of 10 m (m/s)
        direction_deg: direction wind blows TOWARD, degrees clockwise from North.
                       0° = wind blows North (+Y), 90° = blows East (+X).
        shear_exp    : power-law exponent α (default 1/7 ≈ 0.143)
        z_ref        : reference height (m), default 10.0
    """

    def __init__(
        self,
        speed_at_10m: float = 5.0,
        direction_deg: float = 90.0,  # blowing East by default
        shear_exp: float = 1.0 / 7.0,
        z_ref: float = 10.0,
    ) -> None:
        self.speed_at_10m = speed_at_10m
        self.direction_deg = direction_deg
        self.shear_exp = shear_exp
        self.z_ref = z_ref

        # Pre-compute unit vector for wind direction in world ENU frame
        # direction_deg is "blows toward" CW from North
        # North = +Y, East = +X in ENU
        theta = np.radians(direction_deg)
        self._dir_unit = np.array([np.sin(theta), np.cos(theta), 0.0])

    def speed_at(self, altitude_m: float) -> float:
        """Wind speed (m/s) at given altitude using power-law shear."""
        if altitude_m <= 0.0:
            return self.speed_at_10m
        # power-law profile; reference height is z_ref
        return self.speed_at_10m * (max(altitude_m, 1.0) / self.z_ref) ** self.shear_exp

    def velocity_at(self, altitude_m: float) -> np.ndarray:
        """Wind velocity vector [vx, vy, 0] in world ENU frame (m/s)."""
        return self.speed_at(altitude_m) * self._dir_unit


# Convenience: calm air (no wind)
NO_WIND = WindModel(speed_at_10m=0.0)
