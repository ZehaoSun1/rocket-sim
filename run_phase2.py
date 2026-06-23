"""
Phase 2 runner: 6DOF simulation with atmosphere, thrust curve, and wind.

Usage:
    python run_phase2.py
"""

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D   # noqa: F401 (registers 3D projection)
from pathlib import Path

from src.rocket_params  import make_6dof_rocket
from src.wind           import WindModel, NO_WIND
from src.simulation6dof import run_simulation_6dof

RESULTS_DIR   = Path("results")
THRUST_CURVE  = Path("data") / "motor_f50_thrustcurve.csv"
RESULTS_DIR.mkdir(exist_ok=True)


def tilt_angle_deg(nose_world: np.ndarray) -> np.ndarray:
    """Angle (degrees) between the nose vector and the world-Z (vertical) axis."""
    cos_theta = np.clip(nose_world[:, 2], -1.0, 1.0)
    return np.degrees(np.arccos(cos_theta))


def run_and_label(rocket, wind, label, cant_angle=2.0, cant_az=90.0, dt=0.02):
    print(f"  Simulating: {label} ...")
    result = run_simulation_6dof(
        rocket, wind=wind,
        cant_angle_deg=cant_angle,
        cant_azimuth_deg=cant_az,
        dt=dt,
    )
    t    = result["time"]
    pos  = result["pos"]
    vel  = result["vel"]
    nose = result["nose_world"]

    apogee    = pos[:, 2].max()
    t_apogee  = t[np.argmax(pos[:, 2])]
    landing   = pos[-1, :2]
    drift     = np.linalg.norm(landing)
    max_speed = np.linalg.norm(vel, axis=1).max()

    print(f"    Apogee:      {apogee:.1f} m  at t = {t_apogee:.1f} s")
    print(f"    Max speed:   {max_speed:.1f} m/s")
    print(f"    Landing:     x={landing[0]:.1f} m, y={landing[1]:.1f} m  (drift {drift:.1f} m)")
    print(f"    Chute at:    {result['chute_time']:.1f} s" if result["chute_time"] else "    Chute:    not deployed")
    return result


def main():
    rocket_calm = make_6dof_rocket(THRUST_CURVE)
    rocket_wind = make_6dof_rocket(THRUST_CURVE)

    east_wind = WindModel(speed_at_10m=5.0, direction_deg=90.0)

    print("\n=== Phase 2: 6DOF Simulation ===\n")
    calm = run_and_label(rocket_calm, NO_WIND,   "No wind   (cant 2 deg East)", cant_angle=2.0)
    wind = run_and_label(rocket_wind, east_wind, "East wind (cant 2 deg East)", cant_angle=2.0)

    # ── Figure 1: 3D Trajectories ────────────────────────────────────────────
    fig = plt.figure(figsize=(10, 7))
    ax  = fig.add_subplot(111, projection="3d")

    for result, label, color in [
        (calm, "No wind",   "steelblue"),
        (wind, "East wind 5 m/s", "darkorange"),
    ]:
        pos = result["pos"]
        ax.plot(pos[:, 0], pos[:, 1], pos[:, 2], color=color, linewidth=1.5, label=label)
        ax.scatter(pos[-1, 0], pos[-1, 1], 0, color=color, marker="x", s=80, zorder=5)

    ax.set_xlabel("East (m)")
    ax.set_ylabel("North (m)")
    ax.set_zlabel("Altitude (m)")
    ax.set_title("Phase 2: 3D Trajectory — 6DOF with Atmosphere & Wind")
    ax.legend()
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "phase2_3d_trajectory.png", dpi=150)
    print("\nPlot saved -> results/phase2_3d_trajectory.png")
    plt.close()

    # ── Figure 2: Altitude, Speed, Tilt angle ────────────────────────────────
    fig, axes = plt.subplots(3, 1, figsize=(10, 9), sharex=True)
    fig.suptitle("Phase 2: 6DOF Flight Data", fontsize=12)

    for result, label, color in [
        (calm, "No wind",   "steelblue"),
        (wind, "East wind 5 m/s", "darkorange"),
    ]:
        t    = result["time"]
        pos  = result["pos"]
        vel  = result["vel"]
        nose = result["nose_world"]
        ct   = result["chute_time"]

        speed = np.linalg.norm(vel, axis=1)
        tilt  = tilt_angle_deg(nose)

        axes[0].plot(t, pos[:, 2], color=color, label=label, linewidth=1.5)
        axes[1].plot(t, speed,     color=color, label=label, linewidth=1.5)
        axes[2].plot(t, tilt,      color=color, label=label, linewidth=1.5)

        if ct is not None:
            for ax in axes:
                ax.axvline(ct, color=color, linestyle=":", alpha=0.5)

    axes[0].set_ylabel("Altitude (m)")
    axes[0].legend(fontsize=9)
    axes[0].grid(True, alpha=0.3)

    axes[1].set_ylabel("Speed (m/s)")
    axes[1].legend(fontsize=9)
    axes[1].grid(True, alpha=0.3)

    axes[2].set_ylabel("Tilt from Vertical (deg)")
    axes[2].set_xlabel("Time (s)")
    axes[2].legend(fontsize=9)
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "phase2_flight_data.png", dpi=150)
    print("Plot saved -> results/phase2_flight_data.png")
    plt.close()

    # ── Figure 3: Lateral drift (top-down view) ──────────────────────────────
    fig, ax = plt.subplots(figsize=(7, 7))
    for result, label, color in [
        (calm, "No wind",   "steelblue"),
        (wind, "East wind 5 m/s", "darkorange"),
    ]:
        pos = result["pos"]
        ax.plot(pos[:, 0], pos[:, 1], color=color, linewidth=1.5, label=label)
        ax.scatter(pos[-1, 0], pos[-1, 1], color=color, marker="x", s=100, zorder=5)

    ax.scatter(0, 0, color="black", marker="^", s=120, zorder=6, label="Launch pad")
    ax.set_xlabel("East (m)")
    ax.set_ylabel("North (m)")
    ax.set_title("Top-Down View: Lateral Drift")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_aspect("equal")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "phase2_lateral_drift.png", dpi=150)
    print("Plot saved -> results/phase2_lateral_drift.png")
    plt.close()


if __name__ == "__main__":
    main()
