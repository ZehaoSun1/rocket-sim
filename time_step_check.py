"""
Time-step check for the Phase 3 Monte Carlo study (Dec 2026).

Flies the same 20 randomised flights at three RK4 time steps. If a step is
small enough, making it smaller should not change the answer.

Run with:  python time_step_check.py     (about 5 minutes)
"""
from pathlib import Path

import numpy as np

from src.monte_carlo import MonteCarloConfig, run_monte_carlo

THRUST_CURVE = Path("data") / "motor_f50_thrustcurve.csv"


def main():
    # Same distributions and seed as run_phase3.py, first 20 flights.
    config = MonteCarloConfig(n_sims=20, seed=42, chute_delay_mean_s=0.0)
    for dt in (0.05, 0.02, 0.01):
        apogee = run_monte_carlo(config, thrust_curve_path=THRUST_CURVE, dt=dt, verbose=False)["apogees"]
        print(f"dt = {dt:.2f} s: mean apogee {np.nanmean(apogee):6.1f} m, lowest {np.nanmin(apogee):6.1f} m")


if __name__ == "__main__":
    main()
