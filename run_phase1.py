"""
Phase 1 runner: simulate the default test rocket and generate plots.

Usage:
    python run_phase1.py
"""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

from src.rocket_params import DEFAULT_ROCKET
from src.simulation import run_simulation
from src.physics import G_ACCEL

RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)


def print_flight_summary(rocket, result: dict) -> None:
    time     = result["time"]
    altitude = result["altitude"]
    velocity = result["velocity"]

    apogee      = altitude.max()
    t_apogee    = time[np.argmax(altitude)]
    max_velocity = velocity.max()
    t_max_vel   = time[np.argmax(velocity)]
    flight_time = time[-1]

    twr = rocket.avg_thrust / (rocket.mass_wet * G_ACCEL)

    print("\n======================================")
    print("  Phase 1 - Flight Summary")
    print("======================================")
    print(f"  Motor T/W at liftoff : {twr:.1f}")
    print(f"  Burn time            : {rocket.burn_time:.1f} s")
    print(f"  Peak velocity        : {max_velocity:.1f} m/s  (at t = {t_max_vel:.2f} s)")
    print(f"  Apogee               : {apogee:.1f} m  (at t = {t_apogee:.2f} s)")
    print(f"  Total flight time    : {flight_time:.1f} s")
    print("======================================\n")


def plot_trajectory(rocket, result: dict, out_path: Path) -> None:
    time     = result["time"]
    altitude = result["altitude"]
    velocity = result["velocity"]

    apogee   = altitude.max()
    t_apogee = time[np.argmax(altitude)]

    fig, (ax_alt, ax_vel) = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
    fig.suptitle(
        "Phase 1: 3DOF Vertical Simulation\n"
        f"Default Rocket  |  Cd={rocket.drag_coeff}  |  "
        f"F={rocket.avg_thrust:.0f} N  |  t_burn={rocket.burn_time:.1f} s",
        fontsize=11,
    )

    # ── Altitude ────────────────────────────────────────────────────────
    ax_alt.plot(time, altitude, color="steelblue", linewidth=1.8, label="Altitude")
    ax_alt.axvline(
        rocket.burn_time, color="red", linestyle="--", alpha=0.7,
        label=f"Burnout  (t = {rocket.burn_time:.1f} s)",
    )
    ax_alt.axvline(
        t_apogee, color="darkorange", linestyle="--", alpha=0.7,
        label=f"Apogee  ({apogee:.0f} m  at  t = {t_apogee:.1f} s)",
    )
    ax_alt.set_ylabel("Altitude (m)")
    ax_alt.legend(fontsize=9)
    ax_alt.grid(True, alpha=0.3)
    ax_alt.set_ylim(bottom=0)

    # ── Velocity ─────────────────────────────────────────────────────────
    ax_vel.plot(time, velocity, color="darkorange", linewidth=1.8, label="Velocity")
    ax_vel.axhline(0, color="black", linewidth=0.8)
    ax_vel.axvline(
        rocket.burn_time, color="red", linestyle="--", alpha=0.7,
        label=f"Burnout  (t = {rocket.burn_time:.1f} s)",
    )
    ax_vel.set_xlabel("Time (s)")
    ax_vel.set_ylabel("Vertical Velocity (m/s)")
    ax_vel.legend(fontsize=9)
    ax_vel.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"Plot saved -> {out_path}")
    plt.show()


def main() -> None:
    print("Simulating default rocket...")
    result = run_simulation(DEFAULT_ROCKET, dt=0.01)

    print_flight_summary(DEFAULT_ROCKET, result)

    out_path = RESULTS_DIR / "phase1_trajectory.png"
    plot_trajectory(DEFAULT_ROCKET, result, out_path)


if __name__ == "__main__":
    main()
