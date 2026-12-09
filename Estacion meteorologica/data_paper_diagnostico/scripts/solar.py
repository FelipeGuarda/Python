"""Geometría solar mínima para WS-01: ecuación del tiempo y elevación del sol.

Aproximación de Fourier de Spencer (1971), la misma que usa NOAA en sus hojas de
cálculo. Precisión de ~1 min en la ecuación del tiempo y ~0,5° en la elevación,
suficiente para separar día/noche y para detectar desfases de reloj de ≥ 5 min.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _fractional_year(t: pd.DatetimeIndex) -> np.ndarray:
    return 2 * np.pi / 365 * (t.dayofyear.to_numpy() - 1 + (t.hour.to_numpy() - 12) / 24)


def equation_of_time_min(t: pd.DatetimeIndex) -> np.ndarray:
    g = _fractional_year(t)
    return 229.18 * (0.000075 + 0.001868 * np.cos(g) - 0.032077 * np.sin(g)
                     - 0.014615 * np.cos(2 * g) - 0.040849 * np.sin(2 * g))


def solar_noon_clock_hours(t: pd.DatetimeIndex, lon: float, utc_offset_h: float) -> np.ndarray:
    """Hora de reloj (con offset fijo) del mediodía solar verdadero."""
    return 12 - lon / 15 - equation_of_time_min(t) / 60 + utc_offset_h


def elevation_deg(t_utc: pd.DatetimeIndex, lat: float, lon: float) -> np.ndarray:
    """Elevación solar en el instante `t_utc` (índice tz-aware o naive en UTC)."""
    g = _fractional_year(t_utc)
    decl = (0.006918 - 0.399912 * np.cos(g) + 0.070257 * np.sin(g) - 0.006758 * np.cos(2 * g)
            + 0.000907 * np.sin(2 * g) - 0.002697 * np.cos(3 * g) + 0.00148 * np.sin(3 * g))
    minutes = t_utc.hour.to_numpy() * 60 + t_utc.minute.to_numpy()
    true_solar_min = minutes + equation_of_time_min(t_utc) + 4 * lon
    hour_angle = np.radians(true_solar_min / 4 - 180)
    phi = np.radians(lat)
    cos_zen = np.sin(phi) * np.sin(decl) + np.cos(phi) * np.cos(decl) * np.cos(hour_angle)
    return 90 - np.degrees(np.arccos(np.clip(cos_zen, -1, 1)))
