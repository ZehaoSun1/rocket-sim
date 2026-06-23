"""
Phase 1 validation: compare RK4 output against the closed-form analytical
solution, plus physical sanity checks on the realistic rocket.

ANALYTICAL SOLUTION (used in TestRK4AgainstAnalytical)
-------------------------------------------------------
Conditions: constant mass m, constant thrust T, zero drag.

During burn  (0 ≤ t ≤ t_burn):
    a     = T/m − g                     (constant net acceleration)
    v(t)  = a · t
    z(t)  = ½ · a · t²

At burnout:
    v_b   = a · t_burn
    z_b   = ½ · a · t_burn²

After burnout (coast under gravity only):
    v(t)  = v_b − g · (t − t_burn)
    z(t)  = z_b + v_b·(t − t_burn) − ½·g·(t − t_burn)²

Apogee (v = 0):
    t_ap  = t_burn + v_b / g
    z_max = z_b + v_b² / (2g)
"""

import numpy as np
import pytest

from src.rocket_params import RocketParams, DEFAULT_ROCKET
from src.simulation import run_simulation
from src.physics import G_ACCEL


# ── Analytical helper ─────────────────────────────────────────────────────────

def analytical_apogee(thrust: float, mass: float, burn_time: float) -> float:
    """Closed-form maximum altitude for constant-mass, zero-drag flight."""
    a     = thrust / mass - G_ACCEL        # constant acceleration during burn
    v_b   = a * burn_time                  # velocity at burnout
    z_b   = 0.5 * a * burn_time ** 2      # altitude at burnout
    z_max = z_b + v_b ** 2 / (2 * G_ACCEL)  # additional height during coast
    return z_max


def analytical_velocity(thrust: float, mass: float, burn_time: float, t: float) -> float:
    """Closed-form velocity at time t (constant mass, zero drag)."""
    a = thrust / mass - G_ACCEL
    if t <= burn_time:
        return a * t
    else:
        v_b = a * burn_time
        return v_b - G_ACCEL * (t - burn_time)


# ── Test class 1: RK4 vs analytical ──────────────────────────────────────────

class TestRK4AgainstAnalytical:
    """
    Validate the RK4 integrator against the closed-form solution.
    Test conditions: constant mass, zero drag, constant thrust.
    Both are achieved by:
      • setting mass_wet == mass_dry  → zero propellant → mass never changes
      • passing air_density=0.0      → drag force = 0
    """

    MASS      = 1.0    # kg
    THRUST    = 50.0   # N
    BURN_TIME = 3.0    # s

    def setup_method(self):
        self.rocket = RocketParams(
            mass_wet=self.MASS,
            mass_dry=self.MASS,        # no propellant → constant mass
            avg_thrust=self.THRUST,
            burn_time=self.BURN_TIME,
            drag_coeff=0.0,            # redundant with air_density=0, but explicit
            ref_diameter=0.054,
        )
        self.expected_apogee = analytical_apogee(self.THRUST, self.MASS, self.BURN_TIME)
        # Use a fine time step and zero air density for the clean analytical comparison
        self.result = run_simulation(self.rocket, dt=0.005, air_density=0.0)

    def test_apogee_matches_analytical(self):
        """RK4 apogee must agree with the analytical solution to within 0.1%."""
        sim_apogee = self.result["altitude"].max()
        rel_error  = abs(sim_apogee - self.expected_apogee) / self.expected_apogee
        assert rel_error < 0.001, (
            f"Apogee mismatch — simulated: {sim_apogee:.2f} m, "
            f"analytical: {self.expected_apogee:.2f} m, "
            f"relative error: {rel_error:.4%}"
        )

    def test_velocity_linear_during_burn(self):
        """
        Under constant mass and no drag, v(t) = (T/m − g)·t during burn.
        Check several points inside the burn window.
        """
        times = self.result["time"]
        vels  = self.result["velocity"]

        for t_check in [0.5, 1.0, 1.5, 2.0, 2.5]:
            idx      = np.argmin(np.abs(times - t_check))
            expected = analytical_velocity(self.THRUST, self.MASS, self.BURN_TIME, t_check)
            assert abs(vels[idx] - expected) < 0.5, (
                f"At t={t_check}s: simulated v={vels[idx]:.3f} m/s, "
                f"expected v={expected:.3f} m/s"
            )

    def test_velocity_near_zero_at_apogee(self):
        """At the moment of peak altitude, vertical velocity must be nearly zero."""
        alt        = self.result["altitude"]
        vel        = self.result["velocity"]
        idx_apogee = np.argmax(alt)
        assert abs(vel[idx_apogee]) < 1.0, (
            f"Velocity at apogee = {vel[idx_apogee]:.3f} m/s (expected ~0)"
        )

    def test_rocket_returns_to_ground(self):
        """Final altitude must be at or below ground level."""
        final_alt = self.result["altitude"][-1]
        assert final_alt <= 0.1, f"Rocket never landed — final altitude: {final_alt:.2f} m"


# ── Test class 2: physical sanity on the realistic rocket ─────────────────────

class TestPhysicalSanity:
    """
    Sanity checks on the DEFAULT_ROCKET (with drag and mass loss).
    These verify physical realism rather than numerical precision.
    """

    def setup_method(self):
        self.rocket = DEFAULT_ROCKET
        self.result = run_simulation(self.rocket, dt=0.01)

    def test_apogee_is_positive(self):
        """Rocket must actually go up."""
        assert self.result["altitude"].max() > 0

    def test_apogee_in_plausible_range(self):
        """
        A 0.5 kg rocket on a 50 N / 2 s motor should reach roughly 100–1000 m.
        High T/W (~10) and low dry mass mean it coasts farther than intuition
        suggests; the exact number is validated against OpenRocket in Phase 4.
        """
        apogee = self.result["altitude"].max()
        assert 100 < apogee < 1000, (
            f"Apogee {apogee:.1f} m is outside the expected 100–1000 m range"
        )

    def test_rocket_lands(self):
        """Rocket must return to ground within t_max."""
        assert self.result["altitude"][-1] <= 0.1

    def test_thrust_to_weight_exceeds_one(self):
        """
        The motor must produce more thrust than the rocket's initial weight,
        otherwise the rocket won't lift off.
        """
        twr = self.rocket.avg_thrust / (self.rocket.mass_wet * G_ACCEL)
        assert twr > 1.0, f"T/W = {twr:.2f} — rocket won't lift off"

    def test_peak_velocity_near_burnout(self):
        """
        With drag present, peak velocity occurs at or shortly after burnout
        (thrust cuts off, drag and gravity decelerate the rocket). It should
        NOT occur late in the flight.
        """
        times    = self.result["time"]
        vels     = self.result["velocity"]
        t_max_v  = times[np.argmax(vels)]
        burn_end = self.rocket.burn_time

        # Allow a small window past burnout (drag briefly extends the peak)
        assert t_max_v <= burn_end + 0.5, (
            f"Peak velocity at t={t_max_v:.2f}s, expected near burnout at {burn_end}s"
        )

    def test_velocity_negative_during_descent(self):
        """After apogee, velocity must be negative (downward)."""
        alt  = self.result["altitude"]
        vel  = self.result["velocity"]
        idx_apogee = np.argmax(alt)

        # Check a point well past apogee
        idx_descent = idx_apogee + len(alt) // 4
        if idx_descent < len(vel):
            assert vel[idx_descent] < 0, (
                f"Expected negative velocity during descent, got {vel[idx_descent]:.2f} m/s"
            )
