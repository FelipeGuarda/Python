"""QC preliminar de WS-01: qué significa cada bandera y cómo se calcula.

Dueño de una sola decisión: la semántica de las banderas. Los umbrales viven en
config/qc.yaml; aquí solo está la lógica. Nada se borra: apply_qc devuelve un
DataFrame de bitmasks, una columna <var>_qc por variable, alineado al registro.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import solar

STEP_H = 0.25  # 15 min


def _run_length(s: pd.Series) -> pd.Series:
    """Largo (en filas) del tramo de valores idénticos al que pertenece cada fila."""
    run_id = (s != s.shift()).cumsum()
    return s.groupby(run_id).transform("size").where(s.notna(), 0)


def _set(flags: pd.DataFrame, var: str, mask, bit: int) -> None:
    mask = pd.Series(mask, index=flags.index).fillna(False).astype(bool)
    flags.loc[mask, f"{var}_qc"] |= bit


def apply_qc(df: pd.DataFrame, cfg: dict, lat: float, lon: float) -> pd.DataFrame:
    """Banderas por variable. `df` indexado por estampa de reloj (UTC−3 fijo, fin de intervalo)."""
    B, V = cfg["bits"], cfg["variables"]
    flags = pd.DataFrame(0, index=df.index, columns=[f"{v}_qc" for v in V], dtype="int32")

    for var, c in V.items():
        x = df[var]
        if "range" in c:
            lo, hi = c["range"]
            _set(flags, var, (x < lo) | (x > hi), B["range"])
        if "step" in c:
            _set(flags, var, x.diff().abs() > c["step"], B["step"])
        if "persistence_hours" in c:
            long_run = _run_length(x) * STEP_H >= c["persistence_hours"]
            if "persistence_exempt_value" in c:
                long_run &= x != c["persistence_exempt_value"]
            if "persistence_min_speed" in c:
                long_run &= df["wind_speed_ms"] > c["persistence_min_speed"]
            _set(flags, var, long_run, B["persistence"])
        if "min_max" in c:
            lo_col, hi_col = c["min_max"]
            _set(flags, var, (df[lo_col] > x + 1e-9) | (x > df[hi_col] + 1e-9), B["consistency"])
        if "saturation_value" in c:
            _set(flags, var, x >= c["saturation_value"], B["saturation"])
        if c.get("out_of_service_when_null"):
            _set(flags, var, x.isna(), B["out_of_service"])

    # viento: calma prolongada y cazoletas detenidas con veleta moviéndose
    w = V["wind_speed_ms"]
    ws = df["wind_speed_ms"]
    _set(flags, "wind_speed_ms", (ws == 0) & (_run_length(ws) * STEP_H >= w["zero_run_hours"]), B["persistence"])
    _set(flags, "wind_speed_ms", (df["wind_speed_ms_max"] == 0) & (df["wind_direction_deg_std"] > w["stalled_cups_dir_std_min"]),
         B["consistency"])
    _set(flags, "wind_direction_deg", ws <= V["wind_direction_deg"]["calm_speed"], B["consistency"])

    # onda corta de noche (elevación al centro del intervalo)
    s = V["solar_radiation_wm2"]
    mid_utc = (df.index - pd.Timedelta(minutes=7.5)) - pd.Timedelta(hours=cfg["record"]["utc_offset_hours"])
    night = solar.elevation_deg(mid_utc, lat, lon) < s["night_elevation_deg"]
    _set(flags, "solar_radiation_wm2", night & (df["solar_radiation_wm2"].abs() > s["night_tolerance_wm2"]), B["consistency"])

    # punto de rocío ≤ temperatura del aire
    _set(flags, "dew_point_c",
         df["dew_point_c"] > df["temperature_air_c"] + V["dew_point_c"]["dew_le_air_tolerance_c"], B["consistency"])

    # precipitación: posible sólida o fusión diferida (solo marca)
    p, t = V["precipitation_mm"], df["temperature_air_c"]
    wet = df["precipitation_mm"] > 0
    cold_before = t.rolling(f"{p['delayed_lookback_hours']}h").min() <= p["delayed_freeze_c"]
    _set(flags, "precipitation_mm", wet & (t <= p["snow_temp_c"]), B["snow_suspect"])
    _set(flags, "precipitation_mm", wet & (t > p["snow_temp_c"]) & cold_before, B["snow_suspect"])

    # energía del logger: afecta a todas las variables
    pw = cfg["power"]
    lo, hi = pw["panel_temp_c"]
    bad_power = (df["battery_voltage_v_min"] < pw["battery_min_v"]) | ~df["logger_panel_temperature_c"].between(lo, hi)
    # reloj: decisiones del productor (clock_corrected) y del 2026-12-09 (tramo sin RECORD)
    for col in flags.columns:
        flags.loc[bad_power.to_numpy(), col] |= B["power"]
        flags.loc[df["record"].isna().to_numpy(), col] |= B["clock_unverified"]
        flags.loc[df["clock_corrected"].to_numpy(), col] |= B["clock_corrected"]
    return flags


def hard_mask(flags: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """True donde el valor NO es usable (alguna bandera dura)."""
    hard = sum(cfg["bits"][b] for b in cfg["hard_bits"])
    return (flags & hard) != 0


def summarize(flags: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Filas marcadas por variable y por bandera (una fila puede tener varias)."""
    rows = []
    for col in flags.columns:
        for name, bit in cfg["bits"].items():
            n = int(((flags[col] & bit) != 0).sum())
            if n:
                rows.append({"variable": col[:-3], "bandera": name, "bit": bit, "n": n,
                             "pct": round(100 * n / len(flags), 3)})
    return pd.DataFrame(rows)
