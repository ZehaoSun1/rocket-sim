"""
RK4 (4th-order Runge-Kutta) numerical integrator.

Why RK4 instead of Euler?
  Euler's method approximates the next state using only the slope at the
  current point:  y_{n+1} = y_n + dt * f(t_n, y_n).
  Its local error is O(dt^2), so halving the step size halves the error —
  not great for the accuracy we need.

  RK4 estimates the slope at four points within each interval (start,
  two midpoints using successive estimates, and the end) and takes a
  weighted average:
      dy ≈ (dt/6) * (k1 + 2*k2 + 2*k3 + k4)
  Its local error is O(dt^5), meaning halving dt reduces error by 32×.
  For the same accuracy, RK4 needs far fewer steps than Euler — and for
  rocket simulation the extra cost per step is negligible.
"""

import numpy as np


def rk4_step(f, t: float, y: np.ndarray, dt: float) -> np.ndarray:
    """
    Advance the ODE state by one RK4 step.

    Args:
        f  : callable(t, y) -> dy/dt   (the ODE right-hand side)
        t  : current time (s)
        y  : current state vector (numpy array)
        dt : time step size (s)

    Returns:
        y_next : estimated state at time t + dt

    RK4 formula:
        k1 = f(t,        y)
        k2 = f(t + dt/2, y + dt/2 * k1)   ← refines midpoint using k1
        k3 = f(t + dt/2, y + dt/2 * k2)   ← refines midpoint using k2
        k4 = f(t + dt,   y + dt   * k3)   ← endpoint estimate
        y_next = y + (dt/6) * (k1 + 2*k2 + 2*k3 + k4)
    """
    k1 = f(t,          y)
    k2 = f(t + dt / 2, y + (dt / 2) * k1)
    k3 = f(t + dt / 2, y + (dt / 2) * k2)
    k4 = f(t + dt,     y + dt        * k3)

    return y + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
