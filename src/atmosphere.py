"""
U.S. Standard Atmosphere 1976.

The atmosphere is divided into layers with different temperature profiles:

  Troposphere   (0 – 11 000 m): temperature decreases linearly with altitude
                                  at the lapse rate L = 6.5 K/km.
  Lower strat.  (11 000 – 20 000 m): isothermal at 216.65 K.

For hobby rockets reaching < 2 000 m we only ever need the troposphere, but
the stratosphere layer is included for completeness.

Key equations (ISA):
  Troposphere:    T(h) = T0 - L*h
                  P(h) = P0 * (T/T0)^(g0/(R*L))
  Stratosphere:   T = const = 216.65 K
                  P(h) = P(11 km) * exp(-g0*(h-11000) / (R*T))
  In both layers: rho = P / (R_air * T)     [ideal gas law]
"""

import numpy as np

# ISA sea-level constants
_T0  = 288.15   # K   (15 °C)
_P0  = 101325.0 # Pa
_L   = 0.0065   # K/m (lapse rate in troposphere)

# Physical constants
_G0    = 9.80665  # m/s²  (standard gravity)
_R_air = 287.058  # J/(kg·K)  (specific gas constant for dry air)

# Tropopause (boundary between troposphere and stratosphere)
_H_TROP = 11_000.0   # m
_T_TROP = _T0 - _L * _H_TROP          # = 216.65 K
_P_TROP = _P0 * (_T_TROP / _T0) ** (_G0 / (_R_air * _L))  # ≈ 22 632 Pa


def properties_at(altitude_m: float) -> tuple[float, float, float]:
    """
    Return (rho, T, P) at the given geometric altitude above mean sea level.

    Args:
        altitude_m : altitude (m); clamped to 0 if negative.

    Returns:
        rho : air density   (kg/m³)
        T   : temperature   (K)
        P   : pressure      (Pa)
    """
    h = max(0.0, altitude_m)

    if h <= _H_TROP:
        # Troposphere: linear temperature decrease
        T = _T0 - _L * h
        P = _P0 * (T / _T0) ** (_G0 / (_R_air * _L))
    elif h <= 20_000.0:
        # Lower stratosphere: isothermal
        T = _T_TROP
        P = _P_TROP * np.exp(-_G0 * (h - _H_TROP) / (_R_air * T))
    else:
        # Above 20 km: use stratopause values (negligible for any hobby flight)
        T = _T_TROP
        P = _P_TROP * np.exp(-_G0 * (20_000.0 - _H_TROP) / (_R_air * T))

    rho = P / (_R_air * T)
    return rho, T, P


def density_at(altitude_m: float) -> float:
    """Convenience wrapper — returns just air density (kg/m³)."""
    return properties_at(altitude_m)[0]
