"""Diagnóstico de WS-01 para el data paper: inventario, completitud, reloj, QC y figuras.

Consume el registro consolidado que publica GeoMountains/build_registry.py (CSV +
registry_report.json) y no lo rehace. Lo único que se lee de los .dat crudos es la
cabecera TOA5 y el solape entre volcados, que el productor no publica.

Uso (desde cualquier directorio):
    conda run -n data-paper-met python data_paper_diagnostico/scripts/diagnostico.py

Escribe en data_paper_diagnostico/out/ y data_paper_diagnostico/figs/. Todas las
cifras que citan los informes están en out/cifras.json.
"""

from __future__ import annotations

import csv
import json
import platform
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

import qc
import solar

BASE = Path(__file__).resolve().parent.parent
OUT, FIGS = BASE / "out", BASE / "figs"

# Paleta categórica de referencia, en orden fijo (validada: dataviz validate_palette, modo claro).
FLAG_COLORS = {"range": "#2a78d6", "step": "#eb6834", "persistence": "#1baf7a", "consistency": "#eda100",
               "power": "#e87ba4", "saturation": "#008300", "snow_suspect": "#e34948"}
FLAG_ES = {"range": "rango", "step": "salto", "persistence": "persistencia", "consistency": "consistencia",
           "power": "energía", "saturation": "saturación HR", "snow_suspect": "sospecha nieve"}
INK, MUTED, SURFACE = "#0b0b0b", "#52514e", "#fcfcfb"
SHADE_UNVERIFIED, SHADE_CORRECTED = "#6250d6", "#52514e"
LABELS = {"temperature_air_c": "Temperatura del aire (°C)", "relative_humidity_pct": "Humedad relativa (%)",
          "wind_speed_ms": "Velocidad del viento (m/s)", "wind_direction_deg": "Dirección del viento (°)",
          "precipitation_mm": "Precipitación diaria (mm)", "soil_temperature_10cm_c": "T suelo 10 cm (°C)",
          "soil_temperature_50cm_c": "T suelo 50 cm (°C)", "solar_radiation_wm2": "Onda corta incidente (W/m²)",
          "dew_point_c": "Punto de rocío, derivado (°C)", "surface_distance_m": "Distancia sónica SR50 (m)"}


# ---------------------------------------------------------------- carga y validación
def load_inputs() -> tuple[dict, dict, pd.DataFrame, dict]:
    cfg = yaml.safe_load((BASE / "config" / "qc.yaml").read_text(encoding="utf-8"))
    rec = cfg["record"]
    stations = yaml.safe_load((BASE / rec["stations_yaml"]).read_text(encoding="utf-8"))
    site = next(s for s in stations["weather"] if s["id"] == rec["station_id"])
    report = json.loads((BASE / rec["report"]).read_text(encoding="utf-8"))

    df = pd.read_csv(BASE / rec["csv"], low_memory=False)
    expected = report["csv"]["rows"], report["coverage"]["first"], report["coverage"]["last"]
    got = len(df), df["datetime"].iloc[0], df["datetime"].iloc[-1]
    if got != expected:
        raise SystemExit(f"El CSV no coincide con registry_report.json: {got} != {expected}. "
                         "Regenerar con GeoMountains/build_registry.py.")
    if report["time_reference"] != f"UTC-0{-rec['utc_offset_hours']}:00":
        raise SystemExit(f"Referencia horaria del productor cambió: {report['time_reference']}")
    df.index = pd.DatetimeIndex(pd.to_datetime(df["datetime"].str.slice(0, 19)), name="t")
    return cfg, site, df, report


# ---------------------------------------------------------------- fase 1: cabeceras y solape
def toa5_inventory(toa5_dir: Path) -> tuple[pd.DataFrame, dict]:
    files, frames = [], []
    for path in sorted(toa5_dir.glob("*.dat")):
        with path.open(encoding="utf-8", newline="") as fh:
            head = [next(csv.reader([fh.readline()])) for _ in range(4)]
        frame = pd.read_csv(path, skiprows=[0, 2, 3], na_values=["NAN"], low_memory=False)
        env = head[0]
        files.append({"archivo": path.name, "formato": env[0], "nombre_estacion": env[1], "logger": env[2],
                      "serie": env[3], "os": env[4], "programa": env[5], "firma": env[6], "tabla": env[7],
                      "primer_registro": frame["TIMESTAMP"].iloc[0], "ultimo_registro": frame["TIMESTAMP"].iloc[-1],
                      "record_min": int(frame["RECORD"].min()), "record_max": int(frame["RECORD"].max()),
                      "filas": len(frame), "columnas_datos": len(head[1]) - 2})
        frames.append(frame)
    raw = pd.concat(frames, ignore_index=True)
    data_cols = [c for c in raw.columns if c not in ("TIMESTAMP", "RECORD")]
    dup = raw[raw.duplicated("RECORD", keep=False)]
    conflicting = int((dup.groupby("RECORD")[data_cols].nunique(dropna=False) > 1).any(axis=1).sum())
    units = dict(zip(head[1], head[2]))
    processing = dict(zip(head[1], head[3]))
    overlap = {"filas_crudas": len(raw), "records_unicos": int(raw["RECORD"].nunique()),
               "filas_duplicadas": int(len(raw) - raw["RECORD"].nunique()),
               "records_duplicados_con_valores_distintos": conflicting,
               "unidades_en_blanco": sorted(k for k, v in units.items() if v == "" and k not in ("TIMESTAMP", "RECORD")),
               "procesamiento_por_columna": {k: v for k, v in processing.items() if v}}
    return pd.DataFrame(files), overlap


# ---------------------------------------------------------------- fase 2: completitud
def completeness(df: pd.DataFrame, flags: pd.DataFrame, cfg: dict, variables: list[str]):
    grid = pd.date_range(df.index.min(), df.index.max(), freq="15min")
    full = df.reindex(grid)
    bad = qc.hard_mask(flags, cfg).reindex(grid, fill_value=True)
    present = full[variables].notna()
    usable = present & ~bad[[f"{v}_qc" for v in variables]].to_numpy()
    month = grid.to_period("M")
    expected = pd.Series(1, index=grid).groupby(month).size()
    pres_m = present.groupby(month).sum().div(expected, axis=0) * 100
    use_m = usable.groupby(month).sum().div(expected, axis=0) * 100
    use_y = usable.groupby(grid.year).sum().div(pd.Series(1, index=grid).groupby(grid.year).size(), axis=0) * 100

    gaps = []
    for v in variables:
        for kind, ok in (("ausente", present[v]), ("no_usable", usable[v])):
            run = (ok != ok.shift()).cumsum()
            for _, seg in ok[~ok].groupby(run[~ok]):
                gaps.append({"variable": v, "tipo": kind, "inicio": seg.index[0], "fin": seg.index[-1],
                             "slots": len(seg), "horas": len(seg) * 0.25})
    gaps = pd.DataFrame(gaps).sort_values("slots", ascending=False)
    glob = {v: {"presente_pct": round(100 * present[v].mean(), 3), "usable_pct": round(100 * usable[v].mean(), 3)}
            for v in variables}
    return pres_m, use_m, use_y, gaps, glob, len(grid)


# ---------------------------------------------------------------- fase 2: referencia horaria
def clock_check(df: pd.DataFrame, cfg: dict, lon: float):
    c = cfg["clock_check"]
    sw = df["solar_radiation_wm2"].clip(lower=0)
    hours = (df.index.hour * 60 + df.index.minute) / 60 - 0.125   # fin de intervalo → centro
    ang = 2 * np.pi * hours / 24
    d = pd.DataFrame({"w": sw, "c": np.cos(ang) * sw, "s": np.sin(ang) * sw}).groupby(df.index.normalize()).sum()
    d = d[d["w"] > 0]
    noon = (np.degrees(np.arctan2(d["s"], d["c"])) % 360) / 15     # centroide circular: inmune a saltos de ~12 h
    theory = solar.solar_noon_clock_hours(pd.DatetimeIndex(d.index), lon, cfg["record"]["utc_offset_hours"])
    daily = pd.DataFrame({"mediodia_obs_h": noon, "mediodia_teo_h": theory,
                          "residuo_min": (noon - theory) * 60, "energia": d["w"]})
    month = daily.index.to_period("M")
    daily["dia_claro"] = daily["energia"] >= daily.groupby(month)["energia"].transform("quantile", c["clearer_days_quantile"])
    daily["fuente"] = np.where(df["record"].isna().groupby(df.index.normalize()).all().reindex(daily.index), "pipeline", "logger")
    clear = daily[daily["dia_claro"]]
    monthly = clear.groupby(clear.index.to_period("M"))["residuo_min"].agg(["median", "size"])
    base = clear[clear.index < c["baseline_end"]]
    clim = base.groupby(base.index.month)["residuo_min"].median()
    monthly["anomalia_min"] = monthly["median"] - clim.reindex(monthly.index.month).to_numpy()
    monthly["mes_valido_metodo"] = monthly.index.month.isin(c["months"])
    monthly["alerta"] = monthly["mes_valido_metodo"] & (monthly["anomalia_min"].abs() > c["anomaly_alert_min"])
    summer = monthly[monthly["mes_valido_metodo"]]
    summary = {
        "residuo_mediano_global_min": round(float(clear["residuo_min"].median()), 1),
        "residuo_iqr_min": [round(float(clear["residuo_min"].quantile(q)), 1) for q in (0.25, 0.75)],
        "residuo_mediano_por_fuente_meses_validos": {
            k: round(float(g["residuo_min"].median()), 1)
            for k, g in clear[clear.index.month.isin(c["months"])].groupby("fuente")},
        "ventana_2023_corregida_residuo_min": round(float(clear.loc["2023-07-13":"2023-10-04", "residuo_min"].median()), 1),
        "anomalia_std_meses_validos_linea_base_min": round(float(summer.loc[summer.index < pd.Period(c["baseline_end"], "M"), "anomalia_min"].std()), 1),
        "meses_en_alerta": {str(k): round(float(v), 1) for k, v in monthly.loc[monthly["alerta"], "anomalia_min"].items()},
        "hipotesis": {f"UTC{h:+d}": round(float((clear["mediodia_obs_h"] - solar.solar_noon_clock_hours(
            pd.DatetimeIndex(clear.index), lon, h)).median() * 60), 1) for h in (-3, -4, 0)},
    }
    raw_steps = df.index.to_series().diff().value_counts().head(5)
    summary["pasos_entre_estampas"] = {str(k): int(v) for k, v in raw_steps.items()}
    return daily, monthly, summary


# ---------------------------------------------------------------- figuras
def _style(ax):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color(MUTED); ax.spines["bottom"].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(axis="y", color="#e4e3df", linewidth=0.6)


def _shade_clock(ax, df):
    tail = df.index[df["record"].isna()]
    if len(tail):
        ax.axvspan(tail.min(), tail.max(), color=SHADE_UNVERIFIED, alpha=0.10, lw=0, label="Reloj no verificado")
    corr = df.index[df["clock_corrected"]]
    ax.axvspan(corr.min(), corr.max(), color=SHADE_CORRECTED, alpha=0.12, lw=0, label="Reloj corregido 2023")


def fig_heatmap(use_m: pd.DataFrame, path: Path):
    fig, ax = plt.subplots(figsize=(13, 4.2), facecolor=SURFACE)
    im = ax.imshow(use_m.T.to_numpy(), aspect="auto", cmap="Blues", vmin=0, vmax=100, interpolation="nearest")
    ax.set_yticks(range(use_m.shape[1]), [LABELS.get(v, v).split(" (")[0] for v in use_m.columns], fontsize=8)
    jan = [i for i, p in enumerate(use_m.index) if p.month == 1]
    ax.set_xticks(jan, [str(use_m.index[i].year) for i in jan], fontsize=8)
    ax.tick_params(colors=MUTED)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.02, pad=0.01)
    cb.set_label("% de slots de 15 min con valor usable", fontsize=8, color=MUTED)
    ax.set_title("WS-01 — completitud usable por variable y mes (sin banderas duras)", fontsize=10, color=INK, loc="left")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def fig_series(df: pd.DataFrame, flags: pd.DataFrame, cfg: dict, var: str, path: Path):
    B = cfg["bits"]
    fig, ax = plt.subplots(figsize=(13, 3.4), facecolor=SURFACE)
    _style(ax); _shade_clock(ax, df)
    is_sum = var == "precipitation_mm"
    daily = df[var].resample("D").sum(min_count=1) if is_sum else df[var].resample("D").mean()
    ax.plot(daily.index, daily, color=MUTED, lw=0.6, label="Media diaria" if not is_sum else "Total diario")
    f = flags[f"{var}_qc"]
    for name, color in FLAG_COLORS.items():
        hit = (f & B[name]) != 0
        if not hit.any():
            continue
        if is_sum:
            days = hit.astype(int).resample("D").sum() > 0
            y = daily[days[days].index]
        else:
            y = df.loc[hit, var]
        ax.scatter(y.index, y, s=8, color=color, edgecolors=SURFACE, linewidths=0.3, zorder=3,
                   label=f"{FLAG_ES[name]} ({int(hit.sum()):,} reg.)".replace(",", "."))
    ax.set_title(f"WS-01 — {LABELS.get(var, var)}", fontsize=10, color=INK, loc="left")
    ax.legend(fontsize=7, ncol=4, frameon=False, loc="upper left", bbox_to_anchor=(0, -0.12))
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def fig_clock(daily: pd.DataFrame, monthly: pd.DataFrame, df: pd.DataFrame, path: Path):
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(13, 6.4), facecolor=SURFACE, sharex=True)
    for ax in (a1, a2):
        _style(ax); _shade_clock(ax, df)
    clear = daily[daily["dia_claro"]]
    a1.scatter(clear.index, clear["residuo_min"], s=3, color="#86b6ef", lw=0, label="Día (claro)")
    mid = monthly.index.to_timestamp() + pd.Timedelta(days=14)
    a1.plot(mid, monthly["median"], color="#2a78d6", lw=2, label="Mediana mensual")
    a1.axhline(0, color=INK, lw=0.8)
    a1.set_ylim(-60, 60); a1.set_ylabel("obs − teórico UTC−3 (min)", fontsize=8, color=MUTED)
    a1.set_title("WS-01 — mediodía solar observado vs. teórico (centroide de onda corta)", fontsize=10, color=INK, loc="left")
    a1.legend(fontsize=7, frameon=False, ncol=4, loc="lower left")
    ok = monthly["mes_valido_metodo"]
    a2.bar(mid[ok], monthly.loc[ok, "anomalia_min"], width=20, color=np.where(monthly.loc[ok, "alerta"], "#e34948", "#2a78d6"))
    a2.axhline(0, color=INK, lw=0.8)
    a2.set_ylabel("anomalía vs. mismo mes\n2018–2024 (min)", fontsize=8, color=MUTED)
    a2.set_title("Anomalía mensual, meses oct–abr (rojo: |anomalía| > umbral)", fontsize=9, color=INK, loc="left")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


# ---------------------------------------------------------------- orquestación
def _versions() -> str:
    pkgs = ["pandas", "numpy", "pyarrow", "matplotlib", "pyyaml"]
    lines = [f"python {platform.python_version()}"] + [f"{p} {version(p)}" for p in pkgs]
    try:
        lines += ["", "# conda list", subprocess.run(["conda", "list", "--explicit"], capture_output=True, text=True).stdout]
    except FileNotFoundError:
        pass
    return "\n".join(lines) + "\n"


def main() -> None:
    OUT.mkdir(exist_ok=True); FIGS.mkdir(exist_ok=True)
    cfg, site, df, report = load_inputs()
    lat, lon = float(site["lat"]), float(site["lon"])
    variables = list(cfg["variables"])

    files, overlap = toa5_inventory(BASE / cfg["record"]["toa5_dir"])
    flags = qc.apply_qc(df, cfg, lat, lon)
    pres_m, use_m, use_y, gaps, glob, n_grid = completeness(df, flags, cfg, variables)
    daily, monthly, clock = clock_check(df, cfg, lon)
    summary = qc.summarize(flags, cfg)

    # descriptivos mínimos sobre valores usables
    bad = qc.hard_mask(flags, cfg)
    desc = {}
    for v in variables:
        x = df[v].where(~bad[f"{v}_qc"]).dropna()
        desc[v] = {k: round(float(fn(x)), 3) for k, fn in
                   {"n": len, "min": np.min, "p01": lambda s: s.quantile(.01), "mediana": np.median,
                    "p99": lambda s: s.quantile(.99), "max": np.max}.items()} if len(x) else {}

    # precipitación: cuánto cae bajo sospecha de nieve
    P = df["precipitation_mm"]
    snow = (flags["precipitation_mm_qc"] & cfg["bits"]["snow_suspect"]) != 0
    sr50_window = df.index <= "2021-09-30 23:45"
    cover = df["surface_distance_m"] < (report["sr50_reference"]["reference_by_year"]["2018"]["winter_equivalent_m"] - 0.10)
    precip = {"total_mm": round(float(P.sum()), 1), "sospecha_nieve_mm": round(float(P[snow].sum()), 1),
              "sospecha_nieve_pct_del_total": round(100 * float(P[snow].sum() / P.sum()), 1),
              "sospecha_en_ventana_sr50_mm": round(float(P[snow & sr50_window].sum()), 1),
              "de_ella_con_nieve_en_suelo_sr50_mm": round(float(P[snow & sr50_window & cover].sum()), 1),
              "criterio_nieve_en_suelo": "DT_Avg < referencia nov-2018 (invierno 2019) − 0,10 m (registry_report.json → sr50_reference)"}

    power = {"bateria_min_v": float(df["battery_voltage_v_min"].min()),
             "bateria_p01_v": round(float(df["battery_voltage_v_min"].quantile(.01)), 2),
             "panel_t_min_c": float(df["logger_panel_temperature_c"].min()),
             "panel_t_max_c": float(df["logger_panel_temperature_c"].max()),
             "registros_con_bandera_power": int(((flags.iloc[:, 0] & cfg["bits"]["power"]) != 0).sum())}

    # SR50 se excluye: su ventana de servicio terminó en 2021 y dominaría la cifra
    any_hard_all = bad.drop(columns=["surface_distance_m_qc"]).any(axis=1)
    cifras = {
        "generado": pd.Timestamp.now(tz="America/Santiago").strftime("%Y-%m-%d %H:%M %z"),
        "estacion": {"id": site["id"], "lat": lat, "lon": lon, "logger": f"{files['logger'].iloc[0]} s/n {files['serie'].iloc[0]}",
                     "altitud_m": "1223 (provisional, API Open-Meteo; ficha §1.4)"},
        "productor": {"csv_filas": report["csv"]["rows"], "cobertura": report["coverage"],
                      "reloj": report["clock"], "defectos_conocidos": report["known_defects"],
                      "tramo_pipeline_registros": report["sources"]["pipeline_parquet_records"]},
        "toa5": {"archivos": files.to_dict(orient="records"), **overlap},
        "grilla_slots": n_grid,
        "completitud_global": glob,
        "completitud_anual_usable": {v: {int(y): round(float(p), 2) for y, p in use_y[v].items()} for v in variables},
        "registros_sin_bandera_dura_excl_sr50_pct": round(100 * float((~any_hard_all).mean()), 3),
        "vacios_top": gaps.head(25).astype({"inicio": str, "fin": str}).to_dict(orient="records"),
        "reloj": clock,
        "banderas": summary.to_dict(orient="records"),
        "precipitacion": precip,
        "energia": power,
        "descriptivos_usables": desc,
    }

    files.to_csv(OUT / "toa5_cabeceras.csv", index=False)
    pres_m.to_csv(OUT / "completitud_presente_mensual.csv")
    use_m.to_csv(OUT / "completitud_usable_mensual.csv")
    gaps.to_csv(OUT / "vacios.csv", index=False)
    daily.to_csv(OUT / "reloj_diario.csv"); monthly.to_csv(OUT / "reloj_mensual.csv")
    summary.to_csv(OUT / "banderas_resumen.csv", index=False)
    pd.concat([df.drop(columns=["datetime"]), flags], axis=1).to_parquet(OUT / "ws01_con_banderas.parquet")
    (OUT / "cifras.json").write_text(json.dumps(cifras, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    (OUT / "versions.txt").write_text(_versions(), encoding="utf-8")

    fig_heatmap(use_m, FIGS / "completitud_heatmap.png")
    for v in variables:
        fig_series(df, flags, cfg, v, FIGS / f"serie_{v}.png")
    fig_clock(daily, monthly, df, FIGS / "reloj_mediodia_solar.png")

    print(f"grilla {n_grid:,} slots · sin bandera dura {cifras['registros_sin_bandera_dura_excl_sr50_pct']} %")
    print("reloj:", json.dumps(clock, ensure_ascii=False))
    print(summary.to_string(index=False))


if __name__ == "__main__":
    sys.exit(main())
