"""
Dispersion ellipse fitting for Monte Carlo landing-point analysis.

THEORY
------
Given N landing points in 2D (East, North), we want to draw ellipses that
enclose a specified fraction of the true landing probability.

Step 1 — Sample covariance.
    Σ = cov(landing_xy)   shape (2, 2)

    Σ captures how much the landing points spread in each direction and how
    correlated the East and North offsets are.

Step 2 — Eigendecomposition.
    Σ = V · diag(λ₁, λ₂) · Vᵀ

    The eigenvectors V give the principal axes of the scatter cloud (the
    directions of maximum and minimum spread). The eigenvalues λ₁ ≥ λ₂
    are the variances along those axes, so √λ gives the standard deviation.

Step 3 — Chi-square scaling.
    The Mahalanobis distance (x - μ)ᵀ Σ⁻¹ (x - μ) follows a chi-squared
    distribution with df = 2 (two spatial dimensions) when the scatter is
    roughly Gaussian.

    To enclose fraction p of the distribution:
        c(p) = χ²(p, df=2)       (the p-th quantile)

    Values used here:
        χ²(0.50, 2) ≈ 1.386   →  50 % confidence ellipse
        χ²(0.95, 2) ≈ 5.991   →  95 % confidence ellipse

Step 4 — Semi-axis lengths.
    semi_a = √(c · λ₁)   (major axis, along eigvec[:,0])
    semi_b = √(c · λ₂)   (minor axis, along eigvec[:,1])

This is the standard method used in range-safety analysis (e.g., FAA
launch-site safety assessment guidance).
"""

import numpy as np
from scipy.stats import chi2


def fit_dispersion_ellipse(landing_xy: np.ndarray) -> dict:
    """
    Fit 50 % and 95 % confidence ellipses to a cloud of 2D landing points.

    Args:
        landing_xy : (N, 2) array of [East, North] positions (m)

    Returns dict:
        center   (2,)     mean landing point [East, North] (m)
        cov      (2, 2)   sample covariance matrix
        ellipses list[dict]  one entry per confidence level:
            confidence  float   0.50 or 0.95
            semi_a      float   major semi-axis length (m)
            semi_b      float   minor semi-axis length (m)
            angle_rad   float   CCW angle of major axis from East (+X)
            chi2_scale  float   the chi-square quantile used
    """
    assert len(landing_xy) >= 3, "Need at least 3 landing points."

    center = landing_xy.mean(axis=0)

    # Unbiased (ddof=1) covariance of [East, North] columns
    cov = np.cov(landing_xy.T, ddof=1)

    # Eigendecompose the symmetric covariance matrix.
    # np.linalg.eigh guarantees real eigenvalues for symmetric matrices.
    eigenvalues, eigvecs = np.linalg.eigh(cov)

    # Sort so eigenvalues[0] is the LARGEST (major axis first)
    order       = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[order]
    eigvecs     = eigvecs[:, order]

    # Clamp tiny negative eigenvalues (numerical noise) to zero
    eigenvalues = np.maximum(eigenvalues, 0.0)

    # Rotation angle: angle of major-axis eigenvector measured CCW from East
    major_vec = eigvecs[:, 0]
    angle_rad = np.arctan2(major_vec[1], major_vec[0])

    ellipses = []
    for p in (0.50, 0.95):
        c = chi2.ppf(p, df=2)   # chi-square quantile for 2D
        ellipses.append({
            "confidence": p,
            "semi_a":     np.sqrt(c * eigenvalues[0]),
            "semi_b":     np.sqrt(c * eigenvalues[1]),
            "angle_rad":  angle_rad,
            "chi2_scale": c,
        })

    return {"center": center, "cov": cov, "ellipses": ellipses}


def ellipse_xy(center, semi_a, semi_b, angle_rad, n_points: int = 360):
    """
    Parametric (x, y) arrays for one ellipse boundary, ready to plot.

    Parametric form in principal-axis frame:
        x' = a·cos(θ),  y' = b·sin(θ),  θ ∈ [0, 2π]

    Rotated by angle_rad and translated to center:
        x = cx + x'·cos(φ) − y'·sin(φ)
        y = cy + x'·sin(φ) + y'·cos(φ)
    """
    theta   = np.linspace(0.0, 2.0 * np.pi, n_points)
    xp      = semi_a * np.cos(theta)
    yp      = semi_b * np.sin(theta)
    cos_phi = np.cos(angle_rad)
    sin_phi = np.sin(angle_rad)
    x = center[0] + xp * cos_phi - yp * sin_phi
    y = center[1] + xp * sin_phi + yp * cos_phi
    return x, y
