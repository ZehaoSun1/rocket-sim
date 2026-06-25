# Rocket Flight Dynamics Simulator with Monte Carlo Dispersion Analysis

## Project Goal
Build a Python-based 6-degree-of-freedom (6DOF) rocket flight simulator for a
hypothetical mid-power hobby rocket, culminating in a Monte Carlo dispersion
analysis that predicts the landing zone of the rocket given realistic
uncertainty in wind, motor performance, and launch conditions. This is for a
college application portfolio project, so code quality, documentation, and a
clear technical write-up matter as much as the working simulation.

## Important working style requirements
- Build this INCREMENTALLY, in the phases listed below. Do not jump ahead to
  later phases until earlier ones are working and validated.
- After implementing each phase, STOP and explain in plain language: what
  physics/math concept was just implemented, why it matters, and what to
  check in the output to confirm it's correct.
- Write tests or sanity checks for each phase (e.g., comparing against a known
  analytical solution or expected physical behavior) before moving on.
- Use clear variable names and comment the physics, not just the code logic
  (e.g., note which equation a block of code implements).
- Set up a clean project structure (src/, tests/, notebooks/ or results/,
  README.md) early, with a virtual environment and a requirements.txt.

## Phase 1: 3DOF point-mass prototype
- Implement equations of motion for a point-mass rocket moving vertically:
  thrust, drag (proportional to velocity squared), gravity, and changing mass
  as propellant burns.
- Use RK4 (4th-order Runge-Kutta) integration, not Euler — explain why.
- Validate against a simplified analytical case (e.g., constant thrust, no
  drag) to confirm the integrator is correct.
- Output: altitude-vs-time and velocity-vs-time plots for a simple test rocket.

## Phase 2: 6DOF + atmosphere + realistic thrust curve
- Extend to 6 degrees of freedom: rotational dynamics (pitch/yaw), moment of
  inertia, center of pressure vs. center of gravity (static stability margin).
- Add the U.S. Standard Atmosphere model for air density/pressure/temperature
  vs. altitude.
- Replace constant thrust with a realistic thrust curve (load from a simple
  data file mimicking a real motor's thrust-time profile).
- Add wind as a function of altitude (basic wind shear model).
- Output: 3D trajectory plot, and a check showing the rocket "weathercocks"
  (tilts into wind) realistically.

## Phase 3: Monte Carlo dispersion engine
- Identify and implement realistic random variables: launch angle/rail cant
  error, wind speed and direction distributions, motor thrust variance
  (~5-10%), parachute deployment delay.
- Run N simulations (start at 500, scale up once performant) sampling from
  these distributions.
- Compute and plot the landing-point scatter and fit a 50%/95% confidence
  dispersion ellipse (standard range-safety practice — explain the method
  used, e.g., covariance matrix + chi-square scaling).
- Output: scatter plot with dispersion ellipses, clearly labeled.

## Phase 4: Validation against published commercial motor data
- Identify the closest real commercial motor to the synthetic one used in the
  simulator: the Estes F50 / AeroTech F50T (29mm, NAR-certified; data from
  ThrustCurve.org). Quantify the parameter differences between the synthetic
  and certified motor (total impulse, burn time, propellant mass).
- Run the simulator in two configurations:
    1. Synthetic motor ("loosely modelled" F50-class) with original 0.5 kg rocket.
    2. Certified Estes F50T thrust curve with mass-adjusted rocket (same airframe,
       real motor masses: 38 g propellant + 47 g casing = 85 g total).
- Provide an independent analytical cross-check using the exact coast-phase
  apogee formula (quadratic drag, constant density) to verify the integrator
  is correct independent of the motor model.
- Build a comparison table: apogee, max velocity, time-to-apogee, total flight
  time for both simulation runs plus the analytical estimate.
- Cite certified motor specs and published community flight data as range bounds.
- Document where the simulator agrees with expectations and where/why it
  diverges, with analysis of sensitivity to motor total impulse.

## Phase 5: Polish and documentation
- Clean up code, finalize plots (clear labels, units, legends).
- Write a README.md structured like a short technical report: problem
  statement, methods, key equations, validation results, limitations, and
  how to run the code.
- Ensure the repo is in a clean, presentable state for a GitHub portfolio link.

## Deliverables I want at the end
1. A working, tested 6DOF rocket simulator (src/ directory, clean modules)
2. A Monte Carlo dispersion analysis with clear visualizations
3. A validation section comparing to OpenRocket
4. A polished README that reads like a technical report
5. Along the way, clear explanations of each physics/math concept so I can
   understand and explain my own project
