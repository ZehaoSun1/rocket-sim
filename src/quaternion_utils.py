"""
Quaternion utilities for 6DOF attitude representation.

Convention throughout: q = [w, x, y, z]  (scalar-first / Hamilton convention).

A unit quaternion encodes a rotation: rotating a vector v from the BODY frame
into the WORLD frame is done via the sandwich product  q ⊗ [0,v] ⊗ q*.

Key identities used in the 6DOF integrator:
  - dq/dt = 0.5 * q ⊗ [0, ω_body]   (quaternion kinematics equation)
  - q_body_in_world * q_inv = identity when q represents body→world rotation

All functions operate on numpy arrays of shape (4,) for a single quaternion
or vectors of shape (3,).
"""

import numpy as np


def multiply(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """
    Hamilton product q1 ⊗ q2.

    For [w,x,y,z] convention:
        w = w1*w2 - x1*x2 - y1*y2 - z1*z2
        x = w1*x2 + x1*w2 + y1*z2 - z1*y2
        y = w1*y2 - x1*z2 + y1*w2 + z1*x2
        z = w1*z2 + x1*y2 - y1*x2 + z1*w2
    """
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array([
        w1*w2 - x1*x2 - y1*y2 - z1*z2,
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2,
    ])


def conjugate(q: np.ndarray) -> np.ndarray:
    """
    Quaternion conjugate [w, -x, -y, -z].
    For a unit quaternion this equals the inverse.
    """
    return np.array([q[0], -q[1], -q[2], -q[3]])


def normalize(q: np.ndarray) -> np.ndarray:
    """Return unit quaternion in the same direction as q."""
    return q / np.linalg.norm(q)


def rotate_vector(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """
    Rotate vector v from BODY to WORLD frame using unit quaternion q.

    Implements the Rodrigues rotation formula (equivalent to q⊗[0,v]⊗q*
    but avoids two full quaternion multiplications):
        t = 2 * (axis × v)
        v' = v + w*t + (axis × t)
    where q = [w, axis[0], axis[1], axis[2]].
    """
    w    = q[0]
    axis = q[1:4]
    t    = 2.0 * np.cross(axis, v)
    return v + w * t + np.cross(axis, t)


def rotate_vector_inv(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """
    Rotate vector v from WORLD to BODY frame (inverse rotation).
    Equivalent to rotate_vector(conjugate(q), v).
    """
    return rotate_vector(conjugate(q), v)
