"""
Measured-mass rerun (Dec 2026).

The Phase 4 certified-motor run (Sim B) used an estimated 435 g liftoff mass.
I weighed the real aluminum-tube rocket with its F50 motor installed: 748 g.
This script reruns Sim B with that measured mass and repeats the closed-form
coast check, so the apogee reported for the real rocket uses the real mass.

Everything except mass is unchanged from Sim B (same certified F50T curve,
Cd, diameter and 6DOF parameters), so the result is still a model estimate,
not a flight measurement.

  mass_wet = 0.748 kg  (measured, motor installed)
  mass_dry = 0.748 - 0.038 = 0.710 kg  (38 g certified F50T propellant)

Run with:  python run_measured_mass.py
"""
from run_phase4 import (make_real_motor_rocket, get_metrics, get_burnout_state,
                        analytical_coast_apogee, run_simulation_6dof, NO_WIND)

MEASURED_WET_KG = 0.748
PROPELLANT_KG = 0.038


def main() -> None:
    estimate = make_real_motor_rocket()            # Sim B, 435 g estimate
    measured = make_real_motor_rocket()
    measured.mass_wet = MEASURED_WET_KG
    measured.mass_dry = MEASURED_WET_KG - PROPELLANT_KG

    for label, rocket in [("Sim B, 435 g estimate", estimate),
                          ("Measured 748 g", measured)]:
        res = run_simulation_6dof(rocket, wind=NO_WIND, cant_angle_deg=0.0, dt=0.01)
        m = get_metrics(res, label)
        h_bo, v_bo = get_burnout_state(res, rocket.burn_time)
        analytic = analytical_coast_apogee(h_bo, v_bo, mass_dry_kg=rocket.mass_dry)
        err = (m["apogee_m"] - analytic) / analytic * 100
        print(f"{label:24s}  wet {rocket.mass_wet*1000:5.0f} g  "
              f"apogee {m['apogee_m']:6.1f} m  closed-form {analytic:6.1f} m  "
              f"diff {err:+.2f}%  max speed {m.get('max_speed_ms', float('nan')):.1f} m/s")


if __name__ == "__main__":
    main()
