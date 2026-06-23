"""
Phase 2 validation tests.

Tests are grouped into:
  1. Atmosphere model — physical values at known altitudes
  2. Wind model — power-law speed profile
  3. Thrust curve — CSV loading and impulse integral
  4. 6DOF weathercocking — rocket drifts downwind; landing X > 0 with East wind
  5. Static stability — CP must be aft of CG
  6. Quaternion utilities — rotation consistency check
"""

import numpy as np
import pytest
from pathlib import Path

from src.atmosphere       import properties_at, density_at
from src.wind             import WindModel, NO_WIND
from src.quaternion_utils import multiply, conjugate, normalize, rotate_vector, rotate_vector_inv
from src.rocket_params    import make_6dof_rocket
from src.simulation6dof   import run_simulation_6dof

THRUST_CURVE = Path(__file__).parent.parent / "data" / "motor_f50_thrustcurve.csv"


# ─── 1. Atmosphere model ──────────────────────────────────────────────────────

class TestAtmosphere:
    def test_sea_level_density(self):
        """ISA sea-level density should be 1.225 kg/m³."""
        rho, T, P = properties_at(0.0)
        assert abs(rho - 1.225) < 0.005, f"rho at z=0: {rho:.4f}"

    def test_sea_level_temperature(self):
        """ISA sea-level temperature: 288.15 K."""
        _, T, _ = properties_at(0.0)
        assert abs(T - 288.15) < 0.01

    def test_sea_level_pressure(self):
        """ISA sea-level pressure: 101 325 Pa."""
        _, _, P = properties_at(0.0)
        assert abs(P - 101325.0) < 1.0

    def test_density_decreases_with_altitude(self):
        """Density must be monotonically decreasing with altitude."""
        altitudes = [0, 500, 1000, 2000, 5000, 10000, 15000]
        densities = [density_at(h) for h in altitudes]
        for i in range(len(densities) - 1):
            assert densities[i] > densities[i + 1], (
                f"Density did not decrease between {altitudes[i]} m and {altitudes[i+1]} m"
            )

    def test_negative_altitude_clamped(self):
        """Negative altitudes should return sea-level values (clamped)."""
        rho_neg, _, _ = properties_at(-100.0)
        rho_sl, _, _  = properties_at(0.0)
        assert abs(rho_neg - rho_sl) < 1e-10

    def test_troposphere_temperature_gradient(self):
        """Temperature should drop ~6.5 K per km in troposphere."""
        _, T0, _ = properties_at(0.0)
        _, T1, _ = properties_at(1000.0)
        lapse = (T0 - T1) / 1.0   # K/km
        assert abs(lapse - 6.5) < 0.1, f"Lapse rate: {lapse:.2f} K/km"

    def test_density_at_1km(self):
        """At 1 000 m, ISA density should be about 1.112 kg/m³."""
        rho = density_at(1000.0)
        assert abs(rho - 1.112) < 0.005, f"rho at 1 km: {rho:.4f}"


# ─── 2. Wind model ────────────────────────────────────────────────────────────

class TestWind:
    def test_no_wind_zero_velocity(self):
        """NO_WIND model should return zero velocity at any altitude."""
        for h in [0, 100, 500, 1000]:
            v = NO_WIND.velocity_at(h)
            assert np.allclose(v, 0.0), f"NO_WIND returned {v} at h={h}"

    def test_speed_increases_with_altitude(self):
        """Power-law model: wind speed must increase with altitude."""
        wm = WindModel(speed_at_10m=5.0, direction_deg=90.0)
        speeds = [wm.speed_at(h) for h in [10, 50, 100, 300, 500]]
        for i in range(len(speeds) - 1):
            assert speeds[i] < speeds[i + 1], "Wind speed did not increase with altitude"

    def test_direction_east(self):
        """direction_deg=90 (East) should give velocity with positive X, zero Y."""
        wm = WindModel(speed_at_10m=10.0, direction_deg=90.0)
        v  = wm.velocity_at(100.0)
        assert v[0] > 0.0,  "East wind should have positive X component"
        assert abs(v[1]) < 1e-10, "East wind should have zero Y component"
        assert abs(v[2]) < 1e-10, "Wind has no vertical component"

    def test_direction_north(self):
        """direction_deg=0 (North) should give positive Y, zero X."""
        wm = WindModel(speed_at_10m=10.0, direction_deg=0.0)
        v  = wm.velocity_at(100.0)
        assert v[1] > 0.0,        "North wind should have positive Y component"
        assert abs(v[0]) < 1e-10, "North wind should have zero X component"


# ─── 3. Thrust curve ─────────────────────────────────────────────────────────

class TestThrustCurve:
    def setup_method(self):
        self.rocket = make_6dof_rocket(THRUST_CURVE)

    def test_zero_thrust_before_ignition(self):
        assert self.rocket.thrust_at(-0.1) == 0.0

    def test_zero_thrust_after_burnout(self):
        assert self.rocket.thrust_at(2.5) == 0.0

    def test_peak_thrust_at_ignition(self):
        """Thrust should peak near t=0 (ignition spike)."""
        ts = np.linspace(0.0, 0.1, 100)
        peak = max(self.rocket.thrust_at(t) for t in ts)
        assert peak > 70.0, f"Expected ignition spike > 70 N, got {peak:.1f} N"

    def test_total_impulse(self):
        """Integrate thrust curve; should be approximately 100 N·s (F-class)."""
        ts = np.linspace(0.0, 2.0, 10000)
        dt_i = ts[1] - ts[0]
        impulse = sum(self.rocket.thrust_at(t) * dt_i for t in ts)
        assert 80.0 < impulse < 130.0, f"Total impulse: {impulse:.1f} N·s"


# ─── 4. 6DOF weathercocking ──────────────────────────────────────────────────

class TestWeathercocking:
    """
    With a steady East wind, the rocket should land East of the launch pad.
    No wind: rocket should land within a few meters of the pad.
    """

    def _run(self, wind, cant_angle=2.0, cant_azimuth=90.0):
        rocket = make_6dof_rocket(THRUST_CURVE)
        return run_simulation_6dof(
            rocket, wind=wind,
            cant_angle_deg=cant_angle,
            cant_azimuth_deg=cant_azimuth,
            dt=0.01,
        )

    def test_landing_downwind_with_east_wind(self):
        """With East wind, landing X coordinate must be significantly > 0."""
        east_wind = WindModel(speed_at_10m=5.0, direction_deg=90.0)
        result    = self._run(east_wind)
        landing_x = result["pos"][-1, 0]
        assert landing_x > 20.0, (
            f"Expected to land East (x > 20 m) with East wind, landed at x = {landing_x:.1f} m"
        )

    def test_landing_near_pad_with_no_wind(self):
        """Without wind, rocket should land within 20 m of the pad."""
        result      = self._run(NO_WIND, cant_angle=0.0)
        landing_pos = result["pos"][-1, :2]   # [x, y]
        drift = np.linalg.norm(landing_pos)
        assert drift < 20.0, (
            f"Expected near-zero drift with no wind, got {drift:.1f} m"
        )

    def test_parachute_deploys(self):
        """Parachute must deploy before landing."""
        east_wind = WindModel(speed_at_10m=5.0, direction_deg=90.0)
        result    = self._run(east_wind)
        assert result["chute_time"] is not None, "Parachute never deployed"

    def test_apogee_positive(self):
        """Rocket must reach positive altitude."""
        east_wind = WindModel(speed_at_10m=5.0, direction_deg=90.0)
        result    = self._run(east_wind)
        assert result["pos"][:, 2].max() > 100.0


# ─── 5. Static stability ─────────────────────────────────────────────────────

class TestStaticStability:
    def test_cp_aft_of_cg(self):
        """CP must be further from nose than CG (stability requirement)."""
        rocket = make_6dof_rocket()
        assert rocket.x_cp_from_nose > rocket.x_cg_from_nose, (
            f"CP ({rocket.x_cp_from_nose} m) is not aft of CG ({rocket.x_cg_from_nose} m)"
        )

    def test_stability_margin_positive(self):
        """Stability margin must be > 0 calibers."""
        rocket = make_6dof_rocket()
        sm = rocket.stability_margin_calibers
        assert sm > 0.0, f"Stability margin is {sm:.2f} calibers"

    def test_stability_margin_in_range(self):
        """Typical range: 1–3 calibers for a hobby rocket."""
        rocket = make_6dof_rocket()
        sm = rocket.stability_margin_calibers
        assert 0.5 < sm < 4.0, f"Stability margin {sm:.2f} cal is outside expected 0.5–4 range"


# ─── 6. Quaternion utilities ─────────────────────────────────────────────────

class TestQuaternionUtils:
    def test_identity_rotation_leaves_vector_unchanged(self):
        q_id = np.array([1.0, 0.0, 0.0, 0.0])
        v    = np.array([1.0, 2.0, 3.0])
        assert np.allclose(rotate_vector(q_id, v), v, atol=1e-12)

    def test_conjugate_inverse_rotation(self):
        """rotate_vector followed by rotate_vector_inv should recover original."""
        q = normalize(np.array([0.6, 0.2, 0.7, 0.3]))
        v = np.array([1.0, 0.0, 0.0])
        v_rot  = rotate_vector(q, v)
        v_back = rotate_vector_inv(q, v_rot)
        assert np.allclose(v_back, v, atol=1e-12)

    def test_multiply_identity(self):
        """q ⊗ q* should equal identity [1,0,0,0]."""
        q   = normalize(np.array([0.5, 0.5, 0.5, 0.5]))
        q_c = conjugate(q)
        result = multiply(q, q_c)
        assert np.allclose(result, [1.0, 0.0, 0.0, 0.0], atol=1e-12)

    def test_90_degree_rotation_about_z(self):
        """Rotating world-X by 90° about world-Z should give world-Y."""
        theta = np.pi / 2
        q_90z = np.array([np.cos(theta / 2), 0.0, 0.0, np.sin(theta / 2)])
        x_hat = np.array([1.0, 0.0, 0.0])
        result = rotate_vector(q_90z, x_hat)
        assert np.allclose(result, [0.0, 1.0, 0.0], atol=1e-12)

    def test_rotation_preserves_length(self):
        """Rotation must not change vector length."""
        q = normalize(np.array([0.3, 0.1, 0.9, 0.2]))
        v = np.array([3.0, -1.0, 2.0])
        assert abs(np.linalg.norm(rotate_vector(q, v)) - np.linalg.norm(v)) < 1e-12
