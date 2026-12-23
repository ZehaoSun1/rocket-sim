"""
Monte Carlo dispersion engine for Phase 3.

Each simulation run draws a fresh set of random variables that represent
realistic uncertainty in the launch and flight:

  1. Launch rail cant angle  — how far off vertical the rail is tilted (deg)
  2. Cant azimuth            — which compass direction the rail tilts toward (deg)
  3. Wind speed at 10 m AGL  — sampled around a prevailing mean (m/s)
  4. Wind direction           — sampled around a prevailing direction (deg)
  5. Thrust scale             — multiplicative factor on the motor's thrust curve,
                                modelling motor-to-motor total-impulse variance
  6. Parachute deployment delay — seconds of ballistic free-fall after apogee
                                  before the ejection charge fires

Running N such simulations yields a cloud of landing points whose spread
directly reflects the combined sensitivity of the flight to each source of
uncertainty.
"""

import numpy as np
from dataclasses import dataclass

from src.rocket_params   import make_6dof_rocket
from src.wind            import WindModel
from src.simulation6dof  import run_simulation_6dof


@dataclass
class MonteCarloConfig:
    """
    Defines the probability distributions of every randomised input.

    All *_std fields are 1-sigma standard deviations. Variables that
    cannot be negative (speed, cant angle, delay) are truncated at zero
    after sampling.
    """

    n_sims: int = 500
    seed:   int | None = None   # fix for reproducibility; None = random

    # ── Wind ──────────────────────────────────────────────────────────────────
    # Prevailing wind near the launch site. Speed at WMO reference height 10 m.
    wind_speed_mean_ms: float = 5.0     # m/s  — typical light-breeze day
    wind_speed_std_ms:  float = 2.0     # m/s  — gustiness / forecast uncertainty
    wind_dir_mean_deg:  float = 90.0    # deg CW from North (East = 90°)
    wind_dir_std_deg:   float = 15.0    # deg  — directional variability

    # ── Launch rail ───────────────────────────────────────────────────────────
    # Cant angle: how far the rail is tilted from perfectly vertical.
    # Azimuth:    which direction it's tilted toward (uniform; any direction).
    cant_angle_mean_deg: float = 2.0    # deg  — intended 2° launch angle
    cant_angle_std_deg:  float = 0.5    # deg  — rail-alignment precision

    # ── Motor ─────────────────────────────────────────────────────────────────
    # The thrust curve is scaled by N(1, thrust_scale_std).
    # ~5 % std is consistent with NFPA 1125 certified motor tolerances.
    thrust_scale_std: float = 0.05      # dimensionless

    # ── Parachute ─────────────────────────────────────────────────────────────
    # Delay between apogee and actual chute deployment (seconds).
    # Mean = 0 s means the ejection charge is timed for apogee on average.
    chute_delay_mean_s: float = 0.0     # s
    chute_delay_std_s:  float = 0.5     # s


def run_monte_carlo(
    config: MonteCarloConfig,
    thrust_curve_path=None,
    dt: float = 0.02,
    verbose: bool = True,
) -> dict:
    """
    Run N independent 6DOF simulations with randomly drawn parameters.

    Args:
        config            : MonteCarloConfig describing all distributions
        thrust_curve_path : path to the motor CSV (or None for constant-thrust)
        dt                : integration time step (s). 0.05 is too coarse for the 6DOF
                            rotation: it lowers some apogees by hundreds of metres. 0.02 and
                            0.01 agree to within 1 m.
        verbose           : print progress every 50 simulations

    Returns dict:
        landing_xy    (N, 2)  East / North landing coordinates (m)
        apogees       (N,)    peak altitude of each flight (m)
        flight_times  (N,)    total flight duration (s)
        draw_params   list[dict]  the sampled random values for each run
    """
    rng = np.random.default_rng(config.seed)

    landing_xy   = np.full((config.n_sims, 2), np.nan)
    apogees      = np.full(config.n_sims, np.nan)
    flight_times = np.full(config.n_sims, np.nan)
    draw_params  = []
    n_invalid    = 0

    for i in range(config.n_sims):
        # ── Sample this run's random inputs ───────────────────────────────────

        # Wind speed: normal, truncated at 0 (no negative wind speed)
        wind_speed = max(0.0, rng.normal(config.wind_speed_mean_ms,
                                         config.wind_speed_std_ms))

        # Wind direction: normal around prevailing direction, wrapped to [0, 360)
        wind_dir = rng.normal(config.wind_dir_mean_deg,
                              config.wind_dir_std_deg) % 360.0

        # Launch cant angle: normal, truncated at 0 (magnitude, not signed)
        cant_angle = max(0.0, rng.normal(config.cant_angle_mean_deg,
                                         config.cant_angle_std_deg))

        # Cant azimuth: completely random compass direction (uniform)
        cant_azimuth = rng.uniform(0.0, 360.0)

        # Thrust scale: normal around 1.0; clamped to ±30 % to avoid
        # unphysical values from tail probabilities
        thrust_scale = float(np.clip(
            rng.normal(1.0, config.thrust_scale_std), 0.7, 1.3
        ))

        # Parachute delay: normal, truncated at 0 (can't deploy before apogee)
        chute_delay = max(0.0, rng.normal(config.chute_delay_mean_s,
                                          config.chute_delay_std_s))

        draw_params.append({
            "wind_speed_ms":    wind_speed,
            "wind_dir_deg":     wind_dir,
            "cant_angle_deg":   cant_angle,
            "cant_azimuth_deg": cant_azimuth,
            "thrust_scale":     thrust_scale,
            "chute_delay_s":    chute_delay,
        })

        # ── Build per-run objects ──────────────────────────────────────────────
        rocket = make_6dof_rocket(thrust_curve_path)
        wind   = WindModel(speed_at_10m=wind_speed, direction_deg=wind_dir)

        # ── Integrate ─────────────────────────────────────────────────────────
        result = run_simulation_6dof(
            rocket,
            wind=wind,
            cant_angle_deg=cant_angle,
            cant_azimuth_deg=cant_azimuth,
            thrust_scale=thrust_scale,
            chute_delay_s=chute_delay,
            dt=dt,
        )

        if not result["numerically_valid"]:
            # Quaternion overflow (extreme angular rates in intermediate RK4 step).
            # Leave this run's row as NaN so the caller can filter it out.
            n_invalid += 1
        else:
            pos = result["pos"]
            landing_xy[i]   = pos[-1, :2]      # [East, North] at ground impact
            apogees[i]      = pos[:, 2].max()  # peak altitude
            flight_times[i] = result["time"][-1]

        if verbose and (i + 1) % 50 == 0:
            print(f"  {i + 1}/{config.n_sims} runs complete ...")

    if verbose and n_invalid > 0:
        print(f"  NOTE: {n_invalid}/{config.n_sims} runs excluded "
              f"(quaternion overflow from large post-apogee angular rates).")

    return {
        "landing_xy":   landing_xy,
        "apogees":      apogees,
        "flight_times": flight_times,
        "draw_params":  draw_params,
        "n_invalid":    n_invalid,
    }
