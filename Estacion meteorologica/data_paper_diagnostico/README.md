# data_paper_diagnostico — WS-01 Bosque Pehuén

Diagnóstico de la base de datos de la estación meteorológica para evaluar un data paper.

| Archivo | Qué es |
|---|---|
| `propuesta_data_paper.md` | Para la dirección: factibilidad, revista, esquema del artículo, pendientes |
| `diagnostico_tecnico.md` | Interno: inventario, completitud, referencia horaria, QC, figuras |
| `config/qc.yaml` | Único lugar de los umbrales de QC, con justificación y `[REF POR VERIFICAR]` |
| `scripts/diagnostico.py` | Corre todo de punta a punta; escribe `out/` y `figs/` |
| `scripts/qc.py`, `scripts/solar.py` | Semántica de las banderas · geometría solar |
| `out/cifras.json` | Toda cifra citada en los dos `.md` |
| `out/ws01_con_banderas.parquet` | Registro + una columna `<var>_qc` (bitmask) por variable |

## Regenerar

```
python ../GeoMountains/build_registry.py          # solo si cambian las fuentes (nueva descarga de Table1)
conda run -n data-paper-met python scripts/diagnostico.py
pandoc propuesta_data_paper.md -o propuesta_data_paper.docx   # para circular
```

Este diagnóstico **consume** el registro que publica `GeoMountains/build_registry.py`
(CSV + `registry_report.json`) y no lo rehace; si el CSV no coincide con el JSON, falla.
Los crudos (`../Linea de tiempo/*.dat`) se leen solo para inventariar cabeceras y duplicados.

## Estado

- **Última actualización:** 2026-12-09
- **Qué cambió:** primera versión. QC con banderas (10 bits, nada se borra), completitud
  presente vs. usable por variable, y prueba de reloj por mediodía solar que detecta un
  desfase de ≈ +11 min (mediana) en el tramo 2025-07-23 → 2026-04-13, solo presente en la copia del pipeline.
- **Estado de integración:** `Pending [descarga de Table1 en terreno; referencias para umbrales de QC]`
- **Bloqueos / notas:** el tramo 2025–26 lleva la bandera `clock_unverified` hasta la
  descarga. Las banderas viven aquí por ahora; una vez revisados los umbrales, la intención
  es llevarlas a `build_registry.py` (productor) para que la ficha GEO Mountains también las tenga.
