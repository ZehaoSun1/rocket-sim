"""
Phase 3 runner: Monte Carlo dispersion analysis.

Usage:
    python run_phase3.py

Runs 500 independent 6DOF simulations with randomised launch and environmental
conditions, then plots the landing scatter and 50%/95% dispersion ellipses.
"""

import time
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

from src.monte_carlo import MonteCarloConfig, run_monte_carlo
from src.dispersion  import fit_dispersion_ellipse, ellipse_xy

RESULTS_DIR  = Path("results")
THRUST_CURVE = Path("data") / "motor_f50_thrustcurve.csv"
RESULTS_DIR.mkdir(exist_ok=True)


def print_statistics(mc_result: dict, ellipse_result: dict) -> None:
    """Print a human-readable summary of the Monte Carlo run."""
    # Work only on the valid (non-NaN) runs
    valid_mask = np.isfinite(mc_result["landing_xy"]).all(axis=1)
    xy  = mc_result["landing_xy"][valid_mask]
    apo = mc_result["apogees"][valid_mask]
    ft  = mc_result["flight_times"][valid_mask]
    n   = len(xy)

    center = ellipse_result["center"]
    e50, e95 = ellipse_result["ellipses"]

    n_total   = len(mc_result["landing_xy"])
    n_invalid = mc_result.get("n_invalid", 0)

    print("\n-- Monte Carlo Summary -----------------------------------------")
    print(f"  Simulations run       : {n_total}")
    if n_invalid > 0:
        print(f"  Numerically unstable  : {n_invalid}  (excluded from statistics)")
    print(f"  Valid runs analysed   : {n}")
    print(f"  Mean landing (E, N)   : ({center[0]:.1f} m,  {center[1]:.1f} m)")
    print(f"  Lateral drift (mean)  : {np.linalg.norm(xy, axis=1).mean():.1f} m")
    print(f"  Apogee   mean / std   : {apo.mean():.1f} m  /  {apo.std():.1f} m")
    print(f"  Flight   mean / std   : {ft.mean():.1f} s  /  {ft.std():.1f} s")
    print()
    print(f"  50% ellipse semi-axes : {e50['semi_a']:.1f} m  x  {e50['semi_b']:.1f} m")
    print(f"  95% ellipse semi-axes : {e95['semi_a']:.1f} m  x  {e95['semi_b']:.1f} m")

    # Verify empirical containment (should match the nominal 50% / 95%)
    cov_inv = np.linalg.inv(ellipse_result["cov"])
    delta   = xy - center
    maha    = np.einsum("ni,ij,nj->n", delta, cov_inv, delta)

    for ell in ellipse_result["ellipses"]:
        frac = (maha <= ell["chi2_scale"]).mean()
        print(f"  Empirical fraction inside {ell['confidence']:.0%} ellipse: "
              f"{frac:.1%}  (target {ell['confidence']:.0%})")

    print("----------------------------------------------------------------")


def plot_scatter(mc_result: dict, ellipse_result: dict, config: MonteCarloConfig) -> None:
    """Scatter plot of landing points with 50%/95% confidence ellipses."""
    valid_mask = np.isfinite(mc_result["landing_xy"]).all(axis=1)
    xy     = mc_result["landing_xy"][valid_mask]
    center = ellipse_result["center"]
    e50, e95 = ellipse_result["ellipses"]

    fig, ax = plt.subplots(figsize=(9, 8))

    # Landing point scatter
    ax.scatter(
        xy[:, 0], xy[:, 1],
        s=6, alpha=0.35, color="steelblue", zorder=2,
        label=f"Landing points (N={len(xy)})",
    )

    # Dispersion ellipses
    for ell, color, label in [
        (e50, "darkorange", "50% confidence ellipse"),
        (e95, "crimson",    "95% confidence ellipse"),
    ]:
        ex, ey = ellipse_xy(center, ell["semi_a"], ell["semi_b"], ell["angle_rad"])
        ax.plot(ex, ey, color=color, linewidth=2.0, zorder=4, label=label)

    # Mean landing point
    ax.scatter(*center, color="darkorange", marker="D", s=60, zorder=5,
               label=f"Mean landing ({center[0]:.1f} m E, {center[1]:.1f} m N)")

    # Launch pad
    ax.scatter(0, 0, color="black", marker="^", s=120, zorder=6, label="Launch pad")

    ax.set_xlabel("East (m)")
    ax.set_ylabel("North (m)")
    ax.set_title(
        "Phase 3: Monte Carlo Landing Dispersion\n"
        f"N={len(xy)} runs  |  wind {config.wind_speed_mean_ms:.0f}"
        f" +/- {config.wind_speed_std_ms:.0f} m/s  @  {config.wind_dir_mean_deg:.0f} deg"
    )
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left", fontsize=9)

    plt.tight_layout()
    out = RESULTS_DIR / "phase3_dispersion.png"
    plt.savefig(out, dpi=150)
    print(f"\nPlot saved -> {out}")
    plt.close()


def plot_apogee_histogram(mc_result: dict) -> None:
    """Histogram of apogee altitudes across all valid simulations."""
    valid_mask = np.isfinite(mc_result["apogees"])
    apo = mc_result["apogees"][valid_mask]

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(apo, bins=30, color="steelblue", edgecolor="white", linewidth=0.5)
    ax.axvline(apo.mean(), color="darkorange", linewidth=2,
               label=f"Mean {apo.mean():.0f} m")
    ax.axvline(np.percentile(apo, 5),  color="crimson", linewidth=1.5,
               linestyle="--", label=f"5th pct  {np.percentile(apo,  5):.0f} m")
    ax.axvline(np.percentile(apo, 95), color="crimson", linewidth=1.5,
               linestyle=":",  label=f"95th pct {np.percentile(apo, 95):.0f} m")
    ax.set_xlabel("Apogee altitude (m)")
    ax.set_ylabel("Count")
    ax.set_title("Phase 3: Apogee Distribution across Monte Carlo runs")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    out = RESULTS_DIR / "phase3_apogee_hist.png"
    plt.savefig(out, dpi=150)
    print(f"Plot saved -> {out}")
    plt.close()


def main() -> None:
    config = MonteCarloConfig(
        n_sims=500,
        seed=42,
        wind_speed_mean_ms=5.0,
        wind_speed_std_ms=2.0,
        wind_dir_mean_deg=90.0,        # prevailing East wind
        wind_dir_std_deg=15.0,
        cant_angle_mean_deg=2.0,
        cant_angle_std_deg=0.5,
        thrust_scale_std=0.05,
        chute_delay_mean_s=0.0,
        chute_delay_std_s=0.5,
    )

    print(f"\n=== Phase 3: Monte Carlo Dispersion Analysis ===")
    print(f"  {config.n_sims} runs  |  seed={config.seed}  |  dt=0.05 s")
    print(f"  Wind: {config.wind_speed_mean_ms} +/- {config.wind_speed_std_ms} m/s  "
          f"@ {config.wind_dir_mean_deg} deg +/- {config.wind_dir_std_deg} deg")
    print(f"  Cant: {config.cant_angle_mean_deg} +/- {config.cant_angle_std_deg} deg "
          f"(azimuth uniform)")
    print(f"  Thrust variance: +/- {config.thrust_scale_std*100:.0f}%")
    print(f"  Chute delay: {config.chute_delay_mean_s} +/- {config.chute_delay_std_s} s\n")

    t0 = time.perf_counter()
    mc_result = run_monte_carlo(config, thrust_curve_path=THRUST_CURVE, dt=0.05, verbose=True)
    elapsed   = time.perf_counter() - t0

    n_valid = (~np.isnan(mc_result["landing_xy"]).any(axis=1)).sum()
    print(f"\n  Completed in {elapsed:.1f} s  ({elapsed/config.n_sims*1000:.0f} ms/run)")

    ellipse_result = fit_dispersion_ellipse(
        mc_result["landing_xy"][np.isfinite(mc_result["landing_xy"]).all(axis=1)]
    )
    print_statistics(mc_result, ellipse_result)
    plot_scatter(mc_result, ellipse_result, config)
    plot_apogee_histogram(mc_result)


if __name__ == "__main__":
    main()
