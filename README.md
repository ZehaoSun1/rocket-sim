# 6DOF Hobby Rocket Flight Simulator

A Python six-degree-of-freedom (6DOF) rocket flight dynamics simulator with
Monte Carlo landing-zone dispersion analysis. Built from scratch over five
incremental phases as a college application portfolio project.

| Phase 2 — 6DOF trajectory | Phase 3 — Monte Carlo dispersion |
|:-:|:-:|
| ![6DOF trajectory](figures/phase2_3d_trajectory.png) | ![Dispersion ellipses](figures/phase3_dispersion.svg) |

---

## Contents

- [Problem Statement](#problem-statement)
- [Simulation Architecture](#simulation-architecture)
- [Physics and Key Equations](#physics-and-key-equations)
- [Validation](#validation)
- [Results at a Glance](#results-at-a-glance)
- [Limitations](#limitations)
- [How to Run](#how-to-run)
- [Project Structure](#project-structure)

---

## Problem Statement

A hobby rocket launched from a field is subject to a range of uncertainties:
wind that varies with altitude, small errors in the launch rail alignment,
motor-to-motor thrust variability, and delayed parachute deployment. The goal
of this project is to build a physics-based simulator that can:

1. Accurately predict the nominal flight trajectory (apogee, max speed, drift).
2. Propagate those uncertainties through 500 independent simulations to produce
   a statistical *landing zone* — the region where a rocket is likely to come
   down — expressed as 50% and 95% confidence ellipses.

This is a real engineering problem: every range-safety officer at a rocket
launch needs a dispersion estimate before they can approve a flight.

---

## Simulation Architecture

The project was built in five sequential phases, each validated before the next
was started.

| Phase | What was built | Validated by |
|---|---|---|
| 1 | 3DOF point-mass, RK4 integrator | Analytical vacuum-flight solution |
| 2 | 6DOF rigid body, atmosphere, wind, thrust curve | Weathercocking and 3D trajectory checks |
| 3 | Monte Carlo engine, dispersion ellipses | Empirical coverage near the 50% / 95% targets |
| 4 | Validation against published motor data | Analytical coast-phase formula (+1.18% error) |
| 5 | Polish, README (this document) | — |

---

## Physics and Key Equations

### Phase 1 — 3DOF Point-Mass

The simplest useful model treats the rocket as a point mass moving along the
vertical axis. Three forces act on it:

**Newton's second law (vertical):**

$$m(t)\,\ddot{z} = T(t) - F_d - m(t)\,g$$

**Drag force** (using $v|v|$ to handle direction automatically):

$$F_d = \tfrac{1}{2}\,\rho\,v|v|\,C_d\,A_{\text{ref}}$$

**Mass as fuel burns** (linear burn model):

$$m(t) = m_{\text{wet}} - \frac{m_{\text{prop}}}{t_{\text{burn}}}\,t \quad (0 \le t \le t_{\text{burn}})$$

**Why RK4 and not Euler's method?**
Euler's method uses only the slope at the current point; its local truncation
error is $O(\Delta t^2)$. The 4th-order Runge–Kutta (RK4) method evaluates the
slope at four points within each interval and takes a weighted average:

$$y_{n+1} = y_n + \frac{\Delta t}{6}(k_1 + 2k_2 + 2k_3 + k_4)$$

Its local error is $O(\Delta t^5)$: halving the step reduces error by 32×
instead of 4×. For the same accuracy, RK4 needs far fewer steps.

### Phase 2 — 6DOF Rigid Body

The rocket is extended to a rigid body with full 3D translational and
rotational motion. The state vector has 13 elements:

$$\mathbf{y} = [\underbrace{x,y,z}_{\text{position}},\ \underbrace{v_x,v_y,v_z}_{\text{velocity}},\ \underbrace{q_w,q_x,q_y,q_z}_{\text{quaternion}},\ \underbrace{\omega_x,\omega_y,\omega_z}_{\text{angular vel.}}]$$

**Translational dynamics** (Newton's 2nd Law in 3D):

$$m\,\dot{\mathbf{v}} = \mathbf{F}_{\text{thrust}} + \mathbf{F}_{\text{drag}} + \mathbf{F}_{\text{normal}} + \mathbf{F}_{\text{gravity}}$$

**Rotational dynamics** (Euler's rigid-body equation in body frame):

$$\mathbf{I}\,\dot{\boldsymbol{\omega}} = \mathbf{M}_{\text{aero}} - \boldsymbol{\omega} \times (\mathbf{I}\,\boldsymbol{\omega})$$

The $\boldsymbol{\omega} \times (\mathbf{I}\boldsymbol{\omega})$ term is the
**gyroscopic effect**: it couples pitch and yaw and is the reason a spinning
body resists changes in orientation.

**Quaternion kinematics** (propagates orientation without gimbal lock):

$$\dot{\mathbf{q}} = \tfrac{1}{2}\,\mathbf{q} \otimes [0,\,\boldsymbol{\omega}]$$

**Aerodynamic restoring moment** (weathercocking):

The normal aerodynamic force $N = C_{N\alpha}\,\alpha\,q_{\text{dyn}}\,A_{\text{ref}}$
acts at the center of pressure (CP). Because CP is aft of the center of gravity
(CG) for a *stable* rocket, this force creates a torque that rotates the nose
back toward the relative wind — this is **weathercocking**. The stability margin
(distance CP–CG divided by body diameter) must be > 1 caliber.

**Pitch damping moment:**

$$M_{\text{damp}} = C_{mq}\,\frac{\omega_T L}{2V}\,q_{\text{dyn}}\,A_{\text{ref}}\,L$$

$C_{mq}$ is negative, so this moment opposes transverse angular rate and
prevents the rocket from tumbling.

### Atmosphere Model

The simulator uses the **U.S. Standard Atmosphere 1976**. In the troposphere
($h \le 11\,000$ m):

$$T(h) = T_0 - L\,h \qquad P(h) = P_0\left(\frac{T}{T_0}\right)^{g_0/(R_{\text{air}}\,L)}$$

$$\rho(h) = \frac{P(h)}{R_{\text{air}}\,T(h)}$$

where $T_0 = 288.15$ K, $L = 0.0065$ K/m (lapse rate), $P_0 = 101\,325$ Pa.
At 500 m altitude, density is about 6% lower than sea level — meaningfully
reducing drag and increasing apogee.

### Wind Shear Model

Wind speed increases with altitude following a power-law profile:

$$V(h) = V_{10}\left(\frac{h}{10}\right)^{\alpha}$$

where $V_{10}$ is the measured speed at 10 m reference height and $\alpha = 1/7$
is the typical surface-layer exponent.

### Phase 3 — Monte Carlo Dispersion Analysis

Six independent random variables are sampled for each of 500 simulations:

| Variable | Distribution | Typical value |
|---|---|---|
| Launch rail cant angle | Half-normal, mean 2°, σ 0.5° | 1–3° |
| Cant azimuth | Uniform 0–360° | — |
| Wind speed | Normal, mean 5 m/s, σ 2 m/s | 3–9 m/s |
| Wind direction | Normal, mean 90°, σ 15° | mostly easterly |
| Thrust scale | Normal, mean 1.0, σ 0.05 | ±5% motor variance |
| Chute delay | Normal, mean 0 s, σ 0.5 s | 0–1 s |

**Dispersion ellipses** are fitted to the 2D landing-point scatter using the
sample covariance matrix $\Sigma$. A point $(x, y)$ lies inside the $p$%
ellipse if its Mahalanobis distance satisfies:

$$(\mathbf{x} - \boldsymbol{\mu})^T \Sigma^{-1} (\mathbf{x} - \boldsymbol{\mu}) \le \chi^2_{2,\,p}$$

where $\chi^2_{2,\,p}$ is the chi-squared quantile with 2 degrees of freedom
(2.30 for 50%, 5.99 for 95%). This is standard range-safety practice.

---

## Validation

The simulator is validated against the **Estes F50 / AeroTech F50T** (29 mm,
NAR-certified), the closest real commercial motor to the synthetic one used
throughout Phases 1–3.

**Source:** ThrustCurve.org — thrustcurve.org/motors/Estes/F50/

### Motor Comparison

| Parameter | Synthetic F50 (sim) | Estes F50 (certified) |
|---|--:|--:|
| Total impulse | 108.2 N·s | **76.8 N·s** |
| Average thrust | ~54 N | 53.7 N |
| Peak thrust | 80.0 N | 79.6 N |
| Burn time | 2.00 s | 1.40 s |
| Propellant mass | 100 g | 38 g |

The thrust *profile* (shape, peak, average) matches the certified motor
closely. The synthetic motor has 41% more total impulse because it burns longer
with a larger assumed propellant mass.

![Motor thrust curve comparison](figures/phase4_motor_comparison.png)

### Integrator Accuracy — Analytical Cross-Check

The **exact closed-form solution** for the coast phase (unpowered ascent with
quadratic drag at constant density) is:

$$\Delta h_{\text{coast}} = \frac{v_t^2}{2g}\,\ln\!\left(1 + \frac{v_0^2}{v_t^2}\right)$$

where $v_t = \sqrt{mg/k}$ is the terminal velocity and $k = \tfrac{1}{2}\rho C_d A$.
This is exact (no approximations) under constant sea-level density and vertical
flight — the same physics our simulator models during the coast phase.

Running the simulator with the certified F50 motor and extracting the burnout
state, then comparing the simulated apogee against this formula:

| | Sim B (certified motor) | Analytical formula |
|---|--:|--:|
| Apogee | **648.7 m** | 641.1 m |
| Difference | +1.18% | — |

**+1.18% agreement** confirms the RK4 integrator is correctly solving the
equations of motion. The small residual is expected: the simulator uses the
Standard Atmosphere (density decreases with altitude), while the formula
assumes constant sea-level density. Lower drag at altitude means the simulator
legitimately reaches slightly higher.

![Validation metric summary](figures/phase4_metric_summary.png)

### Measured-mass rerun

Sim B used an estimated 435 g liftoff mass. I weighed the real aluminum-tube rocket with its F50 motor installed: 748 g. `run_measured_mass.py` reruns Sim B at that mass (710 g after the 38 g of propellant burns), with everything else unchanged:

| | Sim B, 435 g estimate | Measured 748 g |
|---|--:|--:|
| Apogee (simulator) | 648.7 m | 377.6 m |
| Apogee (closed-form coast) | 641.1 m | 376.5 m |
| Difference | +1.18% | +0.29% |
| Max speed | 154.2 m/s | 88.8 m/s |

Both apogees are model results, not flight measurements.

---

## Results at a Glance

All runs use the synthetic F50 motor (108 N·s), 500 g wet mass, 54 mm diameter,
$C_d = 0.4$, vertical launch (cant 2°) into a 5 m/s easterly wind.

### Phase 1 — 3DOF Baseline

![Phase 1 trajectory](figures/phase1_trajectory.png)

| Metric | Value |
|---|--:|
| Apogee | 780 m |
| Max velocity | 175 m/s |
| Drag validates against analytical vacuum solution | < 0.1% error |

### Phase 2 — 6DOF with Wind

| Scenario | Apogee | Drift |
|---|--:|--:|
| No wind, 2° cant | 850 m | 55 m |
| 5 m/s east wind, 2° cant east | 830 m | 1,307 m |

Weathercocking (the rocket tilting into the wind) is clearly visible in the
3D trajectory plot. Most of the drift comes after that: with the chute open at
apogee the rocket spends about three minutes coming down, and the wind carries
it the whole way. A real flight would open the main chute much lower.

### Phase 3 — Monte Carlo (500 runs)

![Monte Carlo dispersion](figures/phase3_dispersion.svg)

| Metric | Value |
|---|--:|
| Mean apogee | 817 m ± 48 m (1σ) |
| Mean landing point | 1,146 m east, 15 m north |
| 50% ellipse semi-axes | 559 m × 396 m |
| 95% ellipse semi-axes | 1,162 m × 822 m |
| Landings inside the 50% ellipse | 57% |
| Landings inside the 95% ellipse | 93% |

**Time-step correction (December 2026).** This study first ran at dt = 0.05 s,
which does not resolve the 6DOF rotation and pulled some apogees down by hundreds
of metres. On the same 20 flights the mean apogee is 704 m at 0.05 s, 812 m at
0.02 s and 812 m at 0.01 s (`python time_step_check.py`), so the study now runs at
0.02 s and the numbers above replace the earlier ones.

---

## Limitations

These simplifications are deliberate — they keep the model tractable and well-
understood — but each is a candidate for future improvement.

| Limitation | Effect | Fix direction |
|---|---|---|
| Constant $C_d$ | Drag underestimated near transonic; overestimated at high AoA | Mach-dependent $C_d(M, \alpha)$ table |
| Linear aerodynamics ($C_{N\alpha}$, $C_{mq}$) | Valid only for AoA < ~15°; clamped at 20° in code | Nonlinear aero database |
| Constant $C_{N\alpha}$ / $C_{mq}$ | Real coefficients vary with Mach and Reynolds number | Interpolation tables from CFD or Barrowman |
| Rigid body only | No propellant slosh, no structural flex | Multi-body dynamics |
| Instantaneous chute deployment | Real ejection charges fire 0–2 s after apogee detection | Already parameterised as `chute_delay_s` in Monte Carlo |
| No spin stabilization | Roll rate not driven by fin cant | Add roll moment to EOM |
| Standard Atmosphere only | Real launch-day density deviates 1–3% | Load actual sounding balloon data |
| Single-stage | No staging, no jettisoning of motor casing | Multi-stage state machine |

---

## How to Run

```bash
# Clone and set up
git clone <repo-url>
cd rocket-sim
pip install -r requirements.txt   # numpy>=2.0, matplotlib, scipy, pytest

# Run each phase in order
python run_phase1.py   # 3DOF baseline — saves results/phase1_trajectory.png
python run_phase2.py   # 6DOF with atmosphere and wind — saves 3 plots
python run_phase3.py   # Monte Carlo 500 runs (15-30 min at dt = 0.02 s) — saves dispersion plot
python run_phase4.py   # Validation vs. certified motor data — saves 3 plots

# Run all tests
pytest tests/ -v
```

All plots are saved to `results/`. The five showcase figures are committed to
`figures/` for display in this README.

---

## Project Structure

```
rocket-sim/
├── src/
│   ├── physics.py          # 3DOF equations of motion (Phase 1)
│   ├── physics6dof.py      # 6DOF equations of motion (Phase 2)
│   ├── integrator.py       # RK4 stepper (shared by all phases)
│   ├── atmosphere.py       # U.S. Standard Atmosphere 1976
│   ├── wind.py             # Power-law wind shear model
│   ├── rocket_params.py    # RocketParams dataclass + thrust curve loader
│   ├── quaternion_utils.py # Quaternion multiply, rotate, inverse
│   ├── simulation.py       # 3DOF simulation runner (Phase 1)
│   ├── simulation6dof.py   # 6DOF simulation runner (Phase 2+)
│   ├── monte_carlo.py      # Monte Carlo sampling + batch runner
│   └── dispersion.py       # Covariance fit + chi-square ellipse scaling
├── tests/
│   ├── test_phase1.py      # 3DOF integrator and physics tests
│   ├── test_phase2.py      # 6DOF stability and atmosphere tests
│   ├── test_phase3.py      # Monte Carlo statistics tests
│   └── test_phase4.py      # Motor integrity + analytical cross-check
├── data/
│   ├── motor_f50_thrustcurve.csv       # Synthetic F50-class motor
│   └── motor_estes_f50_certified.csv   # Reconstructed Estes F50 (NAR-certified)
├── figures/                # Committed showcase plots (referenced in README)
├── results/                # Generated plots (gitignored, recreated by runners)
├── run_phase1.py           # Phase 1 entry point
├── run_phase2.py           # Phase 2 entry point
├── run_phase3.py           # Phase 3 entry point
├── run_phase4.py           # Phase 4 entry point
└── requirements.txt
```

---

## Dependencies

| Package | Purpose |
|---|---|
| `numpy >= 2.0` | Array math, ODE state vectors, statistics |
| `matplotlib >= 3.7` | All plots (trajectory, dispersion, validation) |
| `scipy >= 1.10` | Chi-squared quantiles for dispersion ellipses |
| `pytest >= 7.4` | Test suite (64 tests across 4 phases) |
