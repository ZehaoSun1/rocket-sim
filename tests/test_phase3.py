"""
Phase 3 validation tests.

Tests are grouped into:
  1. Dispersion ellipse math — unit tests with synthetic point clouds (no simulation)
  2. Monte Carlo engine — integration tests with small N for speed
"""

import numpy as np
import pytest
from pathlib import Path

from src.dispersion   import fit_dispersion_ellipse, ellipse_xy
from src.monte_carlo  import MonteCarloConfig, run_monte_carlo

THRUST_CURVE = Path(__file__).parent.parent / "data" / "motor_f50_thrustcurve.csv"


# ─── 1. Dispersion ellipse math ───────────────────────────────────────────────

class TestDispersionEllipse:
    """Unit tests for fit_dispersion_ellipse and ellipse_xy (no simulation)."""

    def _isotropic_cloud(self, n=4000, seed=0):
        """Symmetric Gaussian cloud centred at origin."""
        rng = np.random.default_rng(seed)
        return rng.multivariate_normal([0.0, 0.0], [[1.0, 0.0], [0.0, 1.0]], size=n)

    def test_center_near_mean(self):
        """Fitted center should be close to the true mean of the cloud."""
        rng = np.random.default_rng(7)
        true_mean = np.array([100.0, -30.0])
        pts = rng.multivariate_normal(true_mean, [[4.0, 0.0], [0.0, 4.0]], size=3000)
        result = fit_dispersion_ellipse(pts)
        assert np.linalg.norm(result["center"] - true_mean) < 1.0, (
            f"Center {result['center']} is too far from true mean {true_mean}"
        )

    def test_95pct_ellipse_larger_than_50pct(self):
        """95 % ellipse must have larger semi-axes than the 50 % ellipse."""
        pts = self._isotropic_cloud()
        result = fit_dispersion_ellipse(pts)
        e50, e95 = result["ellipses"]
        assert e95["semi_a"] > e50["semi_a"], "95 % major axis not larger than 50 %"
        assert e95["semi_b"] > e50["semi_b"], "95 % minor axis not larger than 50 %"

    def test_circular_cloud_has_equal_semi_axes(self):
        """For an isotropic Gaussian, both semi-axes should be nearly equal."""
        pts = self._isotropic_cloud(n=6000)
        result = fit_dispersion_ellipse(pts)
        e50 = result["ellipses"][0]
        ratio = e50["semi_a"] / e50["semi_b"]
        # For perfectly circular scatter the ratio is 1.0; allow 10 % tolerance.
        assert ratio < 1.10, (
            f"Expected near-circular 50 % ellipse (ratio < 1.10), got {ratio:.3f}"
        )

    def test_elongated_cloud_major_axis_aligns_with_spread(self):
        """Major axis of a cloud elongated along X should point along X."""
        rng = np.random.default_rng(42)
        # Large spread in East (X), small in North (Y)
        pts = np.column_stack([
            rng.normal(0, 20.0, 5000),
            rng.normal(0,  1.0, 5000),
        ])
        result = fit_dispersion_ellipse(pts)
        angle = result["ellipses"][0]["angle_rad"]
        # Major axis near East means |cos(angle)| ≈ 1
        assert abs(np.cos(angle)) > 0.95, (
            f"Major axis angle {np.degrees(angle):.1f}° is not aligned with East"
        )

    def test_semi_axes_scale_with_chi2(self):
        """
        For an isotropic cloud with variance σ², the expected semi-axis is
        √(χ²(p, 2) · σ²) = σ · √χ²(p, 2).
        Verify this holds approximately for a large sample.
        """
        from scipy.stats import chi2 as chi2_dist

        sigma = 5.0
        rng = np.random.default_rng(99)
        pts = rng.multivariate_normal([0.0, 0.0],
                                       [[sigma**2, 0.0], [0.0, sigma**2]],
                                       size=10000)
        result = fit_dispersion_ellipse(pts)
        e95 = result["ellipses"][1]
        expected = sigma * np.sqrt(chi2_dist.ppf(0.95, df=2))
        # Allow 5 % relative tolerance (sampling noise)
        assert abs(e95["semi_a"] - expected) / expected < 0.05, (
            f"95 % semi-axis {e95['semi_a']:.2f} m, expected ≈ {expected:.2f} m"
        )

    def test_ellipse_xy_closes(self):
        """The parametric ellipse boundary must start and end at the same point."""
        x, y = ellipse_xy([10.0, 20.0], semi_a=5.0, semi_b=3.0,
                           angle_rad=0.3, n_points=400)
        assert abs(x[0] - x[-1]) < 1e-10 and abs(y[0] - y[-1]) < 1e-10, \
            "Ellipse boundary did not close"

    def test_empirical_containment_near_nominal(self):
        """
        Empirical fraction of points inside the fitted ellipse should be close
        to the nominal confidence level (50 % and 95 %).
        """
        rng = np.random.default_rng(3)
        pts = rng.multivariate_normal([0.0, 0.0], [[9.0, 2.0], [2.0, 4.0]], size=5000)
        result = fit_dispersion_ellipse(pts)
        cov_inv = np.linalg.inv(result["cov"])
        delta   = pts - result["center"]
        maha    = np.einsum("ni,ij,nj->n", delta, cov_inv, delta)

        for ell in result["ellipses"]:
            frac = (maha <= ell["chi2_scale"]).mean()
            assert abs(frac - ell["confidence"]) < 0.02, (
                f"Empirical containment {frac:.3f} too far from nominal {ell['confidence']}"
            )

    def test_minimum_points_guard(self):
        """fit_dispersion_ellipse should raise on fewer than 3 points."""
        with pytest.raises(AssertionError):
            fit_dispersion_ellipse(np.array([[0.0, 0.0], [1.0, 1.0]]))


# ─── 2. Monte Carlo engine ────────────────────────────────────────────────────

class TestMonteCarlo:
    """Integration tests — use small N and coarse dt for speed."""

    def _small_config(self, n_sims=8, **kwargs) -> MonteCarloConfig:
        return MonteCarloConfig(n_sims=n_sims, seed=42, **kwargs)

    def test_output_shapes(self):
        """Returned arrays must have the correct shape for N runs."""
        n = 8
        result = run_monte_carlo(self._small_config(n), THRUST_CURVE,
                                 dt=0.1, verbose=False)
        assert result["landing_xy"].shape   == (n, 2), "landing_xy wrong shape"
        assert result["apogees"].shape      == (n,),   "apogees wrong shape"
        assert result["flight_times"].shape == (n,),   "flight_times wrong shape"
        assert len(result["draw_params"])   == n,      "draw_params wrong length"

    def test_apogees_are_positive(self):
        """Every valid simulated rocket must reach a positive altitude."""
        result = run_monte_carlo(self._small_config(), THRUST_CURVE,
                                 dt=0.1, verbose=False)
        valid_apo = result["apogees"][np.isfinite(result["apogees"])]
        assert len(valid_apo) > 0, "No valid runs at all"
        assert np.all(valid_apo > 50.0), \
            f"Some valid apogees are too low: {valid_apo}"

    def test_flight_times_positive(self):
        """Total flight times for valid runs must all be positive."""
        result = run_monte_carlo(self._small_config(), THRUST_CURVE,
                                 dt=0.1, verbose=False)
        valid_ft = result["flight_times"][np.isfinite(result["flight_times"])]
        assert len(valid_ft) > 0, "No valid runs at all"
        assert np.all(valid_ft > 1.0)

    def test_eastward_wind_biases_landing_east(self):
        """
        With a strong, narrow-spread East wind the mean landing X should be
        clearly positive (rocket is carried east by weathercocking + drift).
        """
        config = MonteCarloConfig(
            n_sims=20, seed=42,
            wind_speed_mean_ms=8.0, wind_speed_std_ms=0.3,
            wind_dir_mean_deg=90.0, wind_dir_std_deg=3.0,
            cant_angle_mean_deg=2.0, cant_angle_std_deg=0.1,
            thrust_scale_std=0.01,
            chute_delay_mean_s=0.0, chute_delay_std_s=0.05,
        )
        result = run_monte_carlo(config, THRUST_CURVE, dt=0.1, verbose=False)
        valid_mask = np.isfinite(result["landing_xy"]).all(axis=1)
        valid_xy = result["landing_xy"][valid_mask]
        assert len(valid_xy) > 5, f"Too few valid runs: {len(valid_xy)}"
        mean_x = valid_xy[:, 0].mean()
        assert mean_x > 10.0, (
            f"Expected eastward drift with strong East wind, got mean X = {mean_x:.1f} m"
        )

    def test_higher_thrust_std_increases_apogee_spread(self):
        """
        With all other variances suppressed, increasing motor thrust variance
        should widen the spread of apogee altitudes.

        Uses dt=0.05 (the analysis default) because dt=0.1 is too coarse for
        the 6DOF rotational dynamics and causes intermediate RK4 sub-steps to
        overflow for some parameter combinations.
        """
        shared = dict(
            n_sims=15, seed=42,
            wind_speed_std_ms=0.0, wind_dir_std_deg=0.0,
            cant_angle_std_deg=0.0, chute_delay_std_s=0.0,
        )
        low_var  = run_monte_carlo(MonteCarloConfig(**shared, thrust_scale_std=0.01),
                                   THRUST_CURVE, dt=0.05, verbose=False)
        high_var = run_monte_carlo(MonteCarloConfig(**shared, thrust_scale_std=0.15),
                                   THRUST_CURVE, dt=0.05, verbose=False)
        low_apo  = low_var["apogees"][np.isfinite(low_var["apogees"])]
        high_apo = high_var["apogees"][np.isfinite(high_var["apogees"])]
        assert len(low_apo) >= 5 and len(high_apo) >= 5, (
            f"Too few valid runs: low={len(low_apo)}, high={len(high_apo)}"
        )
        assert high_apo.std() > low_apo.std(), (
            "Higher thrust std did not increase apogee spread"
        )

    def test_draw_params_keys_present(self):
        """Each draw_params entry must contain all six random-variable keys."""
        result = run_monte_carlo(self._small_config(n_sims=3), THRUST_CURVE,
                                 dt=0.1, verbose=False)
        expected_keys = {
            "wind_speed_ms", "wind_dir_deg", "cant_angle_deg",
            "cant_azimuth_deg", "thrust_scale", "chute_delay_s",
        }
        for i, d in enumerate(result["draw_params"]):
            assert set(d.keys()) == expected_keys, (
                f"draw_params[{i}] missing keys: {expected_keys - set(d.keys())}"
            )

    def test_chute_delay_does_not_crash(self):
        """A non-zero chute delay should produce some valid simulations."""
        config = MonteCarloConfig(
            n_sims=5, seed=0,
            chute_delay_mean_s=2.0, chute_delay_std_s=0.1,
        )
        result = run_monte_carlo(config, THRUST_CURVE, dt=0.1, verbose=False)
        valid_apo = result["apogees"][np.isfinite(result["apogees"])]
        assert len(valid_apo) > 0, "All runs with chute delay went invalid"
        assert np.all(valid_apo > 0)
