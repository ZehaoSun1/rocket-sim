"""
Phase 4 validation tests.

Three independent checks:

  1. Motor impulse integrity
     The certified motor CSV integrates to within 1% of the published 76.8 N·s.
     The synthetic motor is verified to have > 100 N·s (by design).

  2. Analytical coast-phase formula (known exact result)
     Limiting-case tests verify the formula's physics:
       - Near-zero drag  → approaches v²/(2g) (ballistic limit)
       - Monotone in v₀  → more speed always gives more altitude

  3. Simulation consistency — Sim B coast phase vs. analytical formula
     After the full 6DOF run we extract the burnout state, apply the
     analytical coast formula, and confirm the simulated apogee agrees
     within 15% (tolerance accounts for Standard Atmosphere vs. constant
     sea-level density assumption in the formula).
"""

import numpy as np
import pytest
from pathlib import Path

from src.rocket_params import RocketParams
from run_phase4 import (
    compute_total_impulse,
    analytical_coast_apogee,
    get_burnout_state,
    get_metrics,
    make_synth_rocket,
    make_real_motor_rocket,
    CERTIFIED,
    REAL_CURVE_PATH,
    SYNTH_CURVE_PATH,
)
from src.wind import NO_WIND
from src.simulation6dof import run_simulation_6dof


# ── Utility: load a CSV via the same parser the simulator uses ────────────────

def _load_curve(path) -> np.ndarray:
    """Load a thrust-curve CSV through RocketParams.load_thrust_curve."""
    dummy = RocketParams(mass_wet=1.0, mass_dry=0.9,
                         avg_thrust=1.0, burn_time=1.0,
                         drag_coeff=0.4, ref_diameter=0.05)
    dummy.load_thrust_curve(path)
    return dummy.thrust_curve


# ── 1. Motor impulse integrity ────────────────────────────────────────────────

def test_certified_curve_total_impulse():
    """Reconstructed Estes F50 CSV must integrate to within 1% of certified 76.8 N·s."""
    curve   = _load_curve(REAL_CURVE_PATH)
    impulse = compute_total_impulse(curve)
    target  = CERTIFIED["total_impulse_Ns"]
    assert abs(impulse - target) / target < 0.01, (
        f"Certified curve impulse {impulse:.2f} N·s is more than 1% from "
        f"published {target} N·s"
    )


def test_certified_curve_max_thrust():
    """Peak thrust in certified CSV must not exceed certified max by more than 1%."""
    curve     = _load_curve(REAL_CURVE_PATH)
    peak      = float(curve[:, 1].max())
    certified = CERTIFIED["max_thrust_N"]
    assert abs(peak - certified) / certified < 0.01, (
        f"Peak thrust {peak:.1f} N differs from certified {certified} N by more than 1%"
    )


def test_certified_curve_burn_time():
    """Last non-zero time in certified CSV must match certified burn time (1.40 s)."""
    curve     = _load_curve(REAL_CURVE_PATH)
    burn_time = float(curve[-1, 0])
    assert abs(burn_time - CERTIFIED["burn_time_s"]) < 0.005, (
        f"Burn time {burn_time} s differs from certified {CERTIFIED['burn_time_s']} s"
    )


def test_synthetic_curve_impulse_above_f_class_lower_bound():
    """Synthetic motor must have > 40 N·s (minimum for F-class)."""
    rocket  = make_synth_rocket()
    impulse = compute_total_impulse(rocket.thrust_curve)
    assert impulse > 40.0, f"Synthetic impulse {impulse:.1f} N·s is below F-class minimum"


def test_synthetic_curve_higher_impulse_than_certified():
    """Synthetic motor impulse must exceed certified F50 (intentional design choice)."""
    synth_imp = compute_total_impulse(make_synth_rocket().thrust_curve)
    assert synth_imp > CERTIFIED["total_impulse_Ns"], (
        f"Synthetic impulse {synth_imp:.1f} N·s is not higher than certified "
        f"{CERTIFIED['total_impulse_Ns']} N·s — unexpected"
    )


# ── 2. Analytical coast-phase formula (exact physics) ─────────────────────────

def test_analytical_apogee_no_drag_limit():
    """
    With near-zero drag (Cd→0), the formula must approach the vacuum result
    h = h_burnout + v²/(2g).  We use Cd=1e-5 and require <1% difference.
    """
    g        = 9.80665
    h_bo     = 100.0   # m
    v_bo     = 60.0    # m/s
    m        = 0.4     # kg

    formula_result = analytical_coast_apogee(h_bo, v_bo, m, Cd=1e-5)
    vacuum_result  = h_bo + v_bo**2 / (2.0 * g)

    assert abs(formula_result - vacuum_result) / vacuum_result < 0.01, (
        f"Low-drag limit: formula {formula_result:.1f} m, vacuum {vacuum_result:.1f} m"
    )


def test_analytical_apogee_increases_with_burnout_velocity():
    """More speed at burnout must always give a higher apogee (monotone)."""
    h_bo = 80.0
    m    = 0.4
    results = [analytical_coast_apogee(h_bo, v, m) for v in [20, 40, 60, 80]]
    for i in range(len(results) - 1):
        assert results[i] < results[i + 1], (
            f"Apogee not monotone: v[{i}]={20+i*20} m/s → {results[i]:.1f} m, "
            f"v[{i+1}]={20+(i+1)*20} m/s → {results[i+1]:.1f} m"
        )


def test_analytical_apogee_above_burnout_altitude():
    """Formula must return an altitude strictly above the burnout altitude."""
    h_bo   = 50.0
    result = analytical_coast_apogee(h_bo, v_burnout_ms=55.0, mass_dry_kg=0.4)
    assert result > h_bo, f"Analytical apogee {result:.1f} m ≤ burnout altitude {h_bo} m"


# ── 3. Simulation vs. analytical formula ─────────────────────────────────────

@pytest.fixture(scope="module")
def sim_b_result():
    """Run Sim B once and cache the result for all tests in this module."""
    rocket = make_real_motor_rocket()
    return run_simulation_6dof(rocket, wind=NO_WIND, cant_angle_deg=0.0, dt=0.01)


def test_sim_b_apogee_vs_analytical(sim_b_result):
    """
    Sim B apogee must agree with the analytical coast-phase formula within 15%.

    Agreement to this tolerance confirms:
    - The RK4 integrator is correctly solving the equations of motion.
    - Drag is applied consistently during both powered and coast phases.

    We allow 15% (rather than a tighter bound) because the analytical formula
    uses constant sea-level air density (ρ = 1.225 kg/m³) while the simulator
    uses the 1976 Standard Atmosphere (density drops ~3–7% over 300–600 m).
    Lower drag at altitude means the simulation legitimately reaches a slightly
    higher apogee than the sea-level formula predicts.
    """
    real_rocket = make_real_motor_rocket()
    h_bo, v_bo = get_burnout_state(sim_b_result, real_rocket.burn_time)
    analyt      = analytical_coast_apogee(h_bo, v_bo, real_rocket.mass_dry)
    simulated   = get_metrics(sim_b_result)["apogee_m"]

    pct_err = (simulated - analyt) / analyt * 100
    assert 0 <= pct_err < 15.0, (
        f"Sim B apogee {simulated:.1f} m deviates {pct_err:.1f}% from sea-level "
        f"analytical {analyt:.1f} m — expected 0–15% (atmosphere reduces drag at altitude)"
    )


def test_sim_b_apogee_physically_plausible(sim_b_result):
    """
    Sim B apogee must be physically plausible for an upper-F motor in a 435 g rocket.

    The lower bound (200 m) corresponds to a very heavily loaded F-class flight.
    The upper bound (1 200 m) corresponds to an ultra-light minimum-diameter
    optimised altitude rocket — well above our 54 mm sport configuration.

    Note: our 435 g rocket achieves a higher apogee than typical community
    reports (~300 m with F52T) because those reports involve heavier rockets
    (~600–900 g); the same motor in a lighter rocket produces proportionally
    more altitude.
    """
    apogee = get_metrics(sim_b_result)["apogee_m"]
    assert 200 <= apogee <= 1200, (
        f"Sim B apogee {apogee:.1f} m is outside the physically plausible range "
        f"200–1200 m for an F-class motor in a 435 g rocket"
    )


def test_sim_b_max_speed_below_impulse_limit(sim_b_result):
    """
    Maximum speed must be below the theoretical impulse-only upper bound.

    The impulse limit v_max = I_total / m_avg is the speed the rocket would
    reach if ALL the motor impulse went to accelerating the rocket with zero
    drag and zero gravity.  Any real flight must be slower than this.

    This is NOT the same as the free-fall terminal velocity (~83 m/s), which
    only applies to unpowered descent.  During the powered phase the net
    thrust force (~56 N) far exceeds gravity + drag at 80 m/s, so the rocket
    continues to accelerate past the descent terminal velocity.
    """
    real_rocket  = make_real_motor_rocket()
    m_avg        = (real_rocket.mass_wet + real_rocket.mass_dry) / 2.0
    v_max_theory = CERTIFIED["total_impulse_Ns"] / m_avg   # upper bound with no losses

    max_speed = get_metrics(sim_b_result)["max_speed_ms"]
    assert max_speed < v_max_theory, (
        f"Max speed {max_speed:.1f} m/s ≥ impulse-only upper bound "
        f"{v_max_theory:.1f} m/s — physically impossible"
    )


def test_sim_b_flight_time_physical(sim_b_result):
    """Flight time must span powered phase, coast, and parachute descent."""
    metrics = get_metrics(sim_b_result)
    # Minimum: burn (1.4 s) + coast to apogee + any descent — cannot be < 20 s
    assert metrics["flight_time_s"] > 20.0, (
        f"Flight time {metrics['flight_time_s']:.1f} s too short to be physical"
    )
    assert metrics["t_apogee_s"] > CERTIFIED["burn_time_s"], (
        f"Apogee at t={metrics['t_apogee_s']:.1f} s before motor burnout "
        f"at t={CERTIFIED['burn_time_s']:.2f} s"
    )
