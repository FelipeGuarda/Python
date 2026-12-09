---
title: "WS-01 Bosque Pehuén — diagnóstico técnico para un data paper"
date: 2026-12-09
---

# WS-01 — diagnóstico técnico (fases 1 y 2)

Documento interno. Toda cifra sale de `out/cifras.json`, generado por
`scripts/diagnostico.py`. Si una cifra de este texto no coincide con ese archivo, manda el archivo.

**Cómo se regenera:**

```
python "GeoMountains/build_registry.py"                    # productor: registro consolidado (solo si cambian las fuentes)
conda run -n data-paper-met python data_paper_diagnostico/scripts/diagnostico.py
```

**Qué se reutiliza y qué es nuevo.** La consolidación (de-duplicación por `RECORD`,
corrección del reloj 2023, empalme con la copia del pipeline, estado de cada canal) **no se
rehízo**. Es `GeoMountains/build_registry.py`, que el 2026-12-09 se volvió a correr en un
directorio temporal y reprodujo **bit a bit** el CSV y la ficha publicados. Este diagnóstico
lee ese CSV y valida filas y cobertura contra `registry_report.json` antes de seguir. Son
nuevos: el inventario de cabeceras, el QC con banderas, la completitud por variable, la
verificación de la referencia horaria del tramo 2025–26 y las figuras.

Entorno: conda `data-paper-met` (python 3.12, pandas 3.1, numpy 2.5, pyarrow 26,
matplotlib 3.11, pyyaml 6). Versiones exactas en `out/versions.txt`.

---

## 1. Inventario (fase 1)

### 1.1 Archivos y tablas

Hay 7 archivos TOA5 (`.dat`, LoggerNet) en `Linea de tiempo/`, **todos de una sola tabla:
`Table1`, de 15 minutos**. No hay tabla diaria ni horaria.

Cada archivo es una descarga completa de la memoria circular del CR800 (47.600 registros =
495,8 días), así que los archivos **se solapan**. Por eso no se pueden leer como períodos
consecutivos.

| Archivo | Nombre de estación en la cabecera | Primer registro | Último registro | RECORD |
|---|---|---|---|---|
| `CR800Series_Table 21092018_30012020.dat` | `CR800Series` | 2018-09-21 16:45 | 2020-01-30 12:30 | 11138–58737 |
| `CR800Series_Table1_13092019_21012021.dat` | `CR800Series_2` | 2019-09-13 23:30 | 2021-01-21 19:15 | 45437–93036 |
| `CR800Series_Table 01122020_11042022.dat` | `CR800Series_2` | 2020-12-01 18:00 | 2022-04-11 13:45 | 88135–135734 |
| `CR800Series_Table 03082021_12122022.dat` | `CR800Series` | 2021-08-03 21:15 | 2022-12-12 17:00 | 111668–159267 |
| `CR800Series_Table 08112022_18032024.dat` | `CR800Series_2` | 2022-11-08 21:00 | 2024-03-18 16:45 | 156019–203618 |
| `CR800Series_Table 14012023_24052024.dat` | `CR800Series BP` | 2023-01-14 18:15 | 2024-05-24 14:00 | 162440–210039 |
| `CR800Series_Table 14032024_23072025.dat` | `CR800Series BP` | 2024-03-14 17:00 | 2025-07-23 12:45 | 203235–250834 |

**Duplicados.** Hay 333.200 filas crudas y 239.697 RECORD únicos, así que **93.503 filas
están duplicadas**. Ninguna es un conflicto: de los RECORD repetidos, **0 tienen valores
distintos** entre archivos. La de-duplicación por RECORD no pierde información. Los
duplicados se cuentan aquí y no se borran de las fuentes.

El tramo **2025-07-23 → 2026-04-13** (25.341 registros) no está en ningún `.dat`. Existe
solo en la copia del pipeline (`data-pipeline/data/recovery/weather_station/*.parquet`), sin
`RECORD`.

### 1.2 Metadatos del logger y su línea de tiempo

La primera línea de las 7 cabeceras es idéntica salvo por el nombre de estación:

| Campo | Valor | ¿Cambia? |
|---|---|---|
| Formato | TOA5 | no |
| Logger | CR800 | no |
| N.º de serie | 42107 | no |
| OS | `CR800.Std.31.03` | no |
| Programa | `CPU:estacion_tres_hermanas.CR8` | no |
| Firma del programa | 10101 | no |
| Tabla | `Table1` | no |
| Nombre de estación | `CR800Series` → `CR800Series_2` → `CR800Series BP` | **sí** |

**Lectura:**

- No hubo cambio de programa ni de sistema operativo entre 2018 y 2025: la firma no cambia.
  Esto depende de que el `.CR8` no se haya recompilado con la misma firma, lo que es
  improbable pero no está verificado.
- El nombre de estación alterna, y los nombres no siguen un orden cronológico (el archivo
  de 2021-08 vuelve a `CR800Series`). Lo más probable es que sea el nombre configurado en
  el PC de LoggerNet que hizo cada descarga, no un cambio en el logger. Es una **inferencia**.
  Para el paper es un evento de metadata a declarar, no un cambio de configuración del
  instrumento.
- `GRWS100` no aparece en ningún archivo. Se trata como el nombre probable del paquete de
  estación: **[FALTA confirmar]**.

### 1.3 Variables, unidades y procesamiento

La cabecera declara 38 columnas de datos, cada una con agregación Max, Avg, Min, Std o Tot
sobre 15 minutos. El inventario completo, con el estado de cada canal, está en la ficha
`GeoMountains/FICHA-TECNICA-WS01.md` §1.3 y en `registry_report.json → channel_inventory`;
no se repite aquí.

Lo relevante para el paper:

- **12 columnas tienen la unidad en blanco** en la cabecera: todo el bloque de radiación
  (`incomingSW/LW`, `outgoingSW/LW`, `albedo`) y el SR50 (`DT`, `Q`, `TCDT`). Su unidad es
  inferida, no declarada por el instrumento.
- **Canales que no se publican**, porque no son mediciones:
  - `BP_mbar_Avg`: σ 0,18 mbar en 7 años; nunca funcionó.
  - `outgoingLW_Avg`: idénticamente 0.
  - `incomingLW_Avg`: sigue a la onda corta.
  - `outgoingSW_Avg`: signo invertido.
  - `albedo_Avg`.
- **Interrumpido:** SR50, operativo hasta 2021-09-30.
- **Derivados a bordo:** punto de rocío y albedo.

### 1.4 Período e intervalo

| | |
|---|---|
| Primer registro | 2018-09-21 16:45 (UTC−3) |
| Último registro | 2026-04-13 13:00 (UTC−3) |
| Intervalo nominal | 15 min; estampa al fin del intervalo |
| Intervalo real | 265.036 pasos de 15 min y **1 paso de 1 h 15 min** (2025-09-07: faltan 00:00–00:45) |
| Slots en el período | 265.042 |
| Registros | 265.038 (**99,9985 %**) |

El reloj tuvo un salto de +11:45 entre RECORD 179607 y 187672 (2023-07-13 → 2023-10-04). En
el registro consolidado ya está corregido, y las filas llevan `clock_corrected = true`.

El período por variable es el mismo de la estación para todas, salvo el SR50 (hasta
2021-09-30).

---

## 2. Diagnóstico de calidad (fase 2)

### 2.1 Completitud

Hay dos medidas distintas, y el paper tiene que reportar las dos:

- **Presente:** el slot tiene valor no nulo.
- **Usable:** presente y sin ninguna bandera dura (rango, salto, persistencia, consistencia,
  energía, fuera de servicio).

| Variable | Presente | Usable |
|---|---|---|
| Temperatura del aire | 99,998 % | 99,998 % |
| Humedad relativa | 99,998 % | **98,583 %** |
| Velocidad del viento | 99,998 % | **97,924 %** |
| Dirección del viento | 99,998 % | **97,863 %** |
| Precipitación | 99,998 % | 99,998 % (*la sospecha de nieve es una bandera blanda*) |
| T suelo 10 cm | 99,998 % | 99,997 % |
| T suelo 50 cm | 99,998 % | 99,998 % |
| Onda corta incidente | 99,998 % | **99,208 %** |
| Punto de rocío (derivado) | 99,998 % | 99,998 % |
| Distancia SR50 | 33,326 % | 33,326 % |

**El 95,91 % de los registros no tiene ninguna bandera dura en ninguna variable** (sin
contar el SR50). La completitud anual usable está en `cifras.json → completitud_anual_usable`.
La de humedad relativa cae año a año: 100 % (2018) → 97,6 % (2023) → 96,1 % (2025) →
92,7 % (2026, enero–abril). Ver §2.4.

![Completitud usable](figs/completitud_heatmap.png)

**Vacíos** (`out/vacios.csv`, ordenado por duración):

- **Ausentes:** fuera del SR50 hay **un solo vacío** en todo el registro: 2025-09-07
  00:00–00:45 (4 slots), igual en todas las variables. Su causa es la ingesta del pipeline,
  no el instrumento (ficha §1.5). Se recupera descargando `Table1`.
- **SR50:** 2021-09-05 → 2026-04-13 (fin de servicio) y 2021-05-19 → 2021-06-08 (481 h,
  degradación).
- **No usables:** los tramos más largos son viento, con calmas continuas de 32 h
  (2022-07-06/07), 24 h y 23 h en invierno, y humedad relativa, con mesetas de 99,9 % de
  28–29 h en 2024–2026.

### 2.2 Referencia horaria

**Método.** Para cada día se toma el centroide circular de la onda corta: la hora media
ponderada por la radiación, calculada sobre la circunferencia de 24 h. Así un salto de
~12 h no confunde la estimación, que es justo el error que tuvo la auditoría de septiembre.
El resultado se corrige −7,5 min por la estampa al fin de intervalo y se compara con el
mediodía solar teórico en lon −71,733092. La ecuación del tiempo viene de la aproximación
de Spencer [REF POR VERIFICAR: Spencer 1971, *Search* 2(5)]. Solo se usan los días con
energía diaria ≥ la mediana de su mes, como aproximación a días despejados.

| Hipótesis | Residuo mediano (obs − teórico) |
|---|---|
| **UTC−3 fijo** | **−0,2 min** (IQR −9,9 a +4,0) |
| UTC−4 | +59,8 min |
| UTC | −180,2 min |

**Resultados:**

- **El logger registra en UTC−3 fijo, sin horario de verano**, en todo el tramo con RECORD.
  El residuo mediano entre octubre y abril es +0,2 min.
- **La ventana 2023 corregida (−11:45) cierra:** su residuo es −3,7 min.
- **El tramo sin RECORD (2025-07-23 → 2026-04-13) está desplazado.** La comparación es
  contra el mismo mes de 2018–2024, en meses de octubre a abril, cuya anomalía tiene una
  dispersión de 2,1 min en la línea base. Seis de los siete meses de ese tramo superan el
  umbral de 8 min:

  | Mes | 2025-10 | 2025-11 | 2025-12 | 2026-01 | 2026-02 | 2026-03 | 2026-04 |
  |---|---|---|---|---|---|---|---|
  | Anomalía (min) | +17,5 | +13,5 | +14,2 | +4,4 | +14,1 | +9,6 | +19,1 |

  La mediana del tramo es **+11,0 min**. Es entre 5 y 9 veces la dispersión de la línea
  base. Tiene el orden de **un intervalo (15 min)**, pero no es exactamente uno.
- **Causa: desconocida.** El fetcher (`data-pipeline/src/fetchers/cr800.py`) pasa la estampa
  ingenua sin desplazarla, así que no hay una causa evidente en el software. El inicio
  coincide con la última descarga manual (2025-07-23): una hipótesis es un ajuste de reloj
  en esa visita. **No está verificada.**
- **Tratamiento:** bandera blanda `clock_unverified` (bit 32) en las 25.341 filas del tramo,
  según la decisión del 2026-12-09. Se resuelve descargando `Table1` (trae RECORD y, si hubo
  un salto, el paso de estampa) y leyendo el reloj del logger contra una hora de referencia.
- **Límite del método:** en invierno (jul–sep) el residuo mensual cae a −20/−30 min algunos
  años y otros no. Probablemente sea relieve o nieve sobre el sensor; es una **inferencia**.
  Por eso la prueba de reloj usa solo octubre–abril.

![Referencia horaria](figs/reloj_mediodia_solar.png)

### 2.3 QC preliminar: banderas

Umbrales y justificación en `config/qc.yaml`, uno por variable. Las banderas son una bitmask
`<var>_qc` por variable en `out/ws01_con_banderas.parquet`. **No se borró ni se modificó
ningún valor.**

| Bit | Bandera | Tipo | Significado |
|---|---|---|---|
| 1 | range | dura | fuera del rango físico |
| 2 | step | dura | salto entre promedios consecutivos |
| 4 | persistence | dura | valor idéntico demasiado tiempo |
| 8 | consistency | dura | Min ≤ Avg ≤ Max; HR ≤ 100; onda corta nocturna ≈ 0; Td ≤ T; coherencia velocidad/dirección |
| 16 | power | dura | batería < 11,5 V o temperatura de panel fuera de −25/50 °C |
| 32 | clock_unverified | blanda | tramo sin RECORD (§2.2) |
| 64 | clock_corrected | blanda | ventana 2023, corregida por el productor |
| 128 | snow_suspect | blanda | precipitación posiblemente sólida o fusión diferida |
| 256 | out_of_service | dura | SR50 fuera de su ventana de servicio |
| 512 | saturation | blanda | HR en meseta de 100 % |

Registros marcados (`out/banderas_resumen.csv`), sin contar las banderas de reloj:

| Variable | Bandera | n | % |
|---|---|---|---|
| Humedad relativa | saturation (=100 %) | 40.707 | 15,36 |
| Humedad relativa | persistence (99,9 % ≥ 6 h) | 3.749 | 1,42 |
| Humedad relativa | step | 2 | 0,001 |
| Velocidad del viento | consistency (cazoletas en 0 con la veleta moviéndose) | 5.396 | 2,04 |
| Velocidad del viento | persistence (calma ≥ 12 h) | 1.810 | 0,68 |
| Dirección del viento | consistency (dirección con velocidad media 0) | 5.661 | 2,14 |
| Onda corta | range (< −10 W/m²) | 2.096 | 0,79 |
| Onda corta | consistency (\|SW\| > 10 de noche) | 9 | 0,003 |
| Precipitación | snow_suspect | 17.779 | 6,71 |
| T aire / T suelo 10 cm | step | 1 / 3 | — |
| SR50 | out_of_service | 176.711 | 66,67 |
| Todas | power | **0** | 0 |

Lo que dicen las banderas:

- **Viento: engelamiento probable.** Las cazoletas detenidas con la veleta moviéndose se
  concentran en mayo–septiembre (5.112 de 5.396 entre may y sep), con una temperatura del
  aire mediana de −0,2 °C. Las calmas de ≥ 12 h ocurren solo de mayo a octubre, con mediana
  de −1,3 °C. Es el patrón de cazoletas trabadas por hielo o nieve; es una **inferencia**,
  sin confirmación de terreno.
- **Humedad relativa: posible deriva hacia saturación.** La fracción de registros ≥ 99,9 %
  sube de 13–16 % (2018–2021) a 21,5 / 24,4 / 24,8 % (2023 / 2024 / 2025). Las mesetas
  exactas en 99,9 % de ≥ 6 h casi no existían antes de 2023 (≤ 76 registros por año) y
  después pasan a 846 / 679 / 1.371 / 718 (2023 / 2024 / 2025 / 2026 hasta abril).
  **No es concluyente:** 2023 fue el año más lluvioso (2.861 mm). El percentil 5 de HR no
  cambia (≈ 26–29 %), así que el sensor sigue respondiendo en seco. Los sensores capacitivos
  que envejecen sin calibración suelen comportarse así, pero ninguna calibración se ha hecho
  en la vida de la estación. Esto se reporta como **riesgo**, no como hallazgo.
- **Onda corta: los valores muy negativos no son nocturnos.** Las 2.096 filas bajo
  −10 W/m² se concentran entre las 9 y las 11 h, no de noche (de noche solo hay 9 filas
  fuera de tolerancia). El mínimo es −328,5 W/m². La causa no está determinada; posibles
  causas son escarcha o rocío en la cúpula o un problema de cableado del radiómetro. El
  sensor está sin calibrar: se publica como magnitud relativa.
- **Energía:** sin problemas. La batería nunca bajó de 12,52 V (p01 12,64 V) y la
  temperatura de panel va de −10,3 a 37,1 °C.
- **Dirección del viento: el sector norte no aparece nunca.** Los promedios de 15 min van
  de 13,5° a 330,8°: ni un promedio cae en el sector 331°–13° en 7,5 años. Los máximos
  instantáneos sí llegan a ~355°. Puede ser un efecto del emplazamiento (un claro rodeado de
  bosque, con relieve) o de la orientación de la veleta. **No se puede distinguir sin
  terreno**: hay que verificar la orientación con brújula.

Series completas con banderas superpuestas: `figs/serie_<variable>.png`, una por variable.

![Temperatura del aire](figs/serie_temperature_air_c.png)
![Humedad relativa](figs/serie_relative_humidity_pct.png)
![Velocidad del viento](figs/serie_wind_speed_ms.png)
![Dirección del viento](figs/serie_wind_direction_deg.png)
![Precipitación](figs/serie_precipitation_mm.png)
![Onda corta](figs/serie_solar_radiation_wm2.png)
![T suelo 10 cm](figs/serie_soil_temperature_10cm_c.png)
![T suelo 50 cm](figs/serie_soil_temperature_50cm_c.png)
![SR50](figs/serie_surface_distance_m.png)

### 2.4 Precipitación y nieve

El pluviómetro **presumiblemente no es calefaccionado**; está sin confirmar. Se marcan dos
situaciones, sin concluir nada:

| Situación | mm marcados |
|---|---|
| Precipitación con T aire ≤ 2 °C (posible sólida, con subcaptación) | 3.172,1 |
| Precipitación con T > 2 °C y T ≤ 0 °C en las 48 h previas (posible fusión diferida) | 3.675,0 |
| **Total bajo sospecha** | **6.847,1 de 15.805,9 mm (43,3 %)** |

El 43 % es un techo, no una estimación de error. El criterio de fusión diferida es amplio a
propósito: marca toda lluvia de las 48 h siguientes a una helada.

Contraste con el SR50 en su ventana de servicio (2018-09 → 2021-09): de 2.777,3 mm marcados,
1.474,0 mm cayeron con nieve en el suelo según el SR50 (distancia < referencia − 0,10 m). La
referencia es la estimación de la ficha §1.6, no una medición.

Los umbrales (2 °C, 48 h) son operativos [REF POR VERIFICAR]. Hay que reemplazarlos por
criterios citables antes de publicar.

### 2.5 Estadísticos descriptivos (valores usables)

Mínimos necesarios para caracterizar el dataset; no es una climatología.

| Variable | n | mín | p01 | mediana | p99 | máx |
|---|---|---|---|---|---|---|
| T aire (°C) | 265.037 | −11,57 | −3,16 | 6,55 | 24,61 | 33,33 |
| HR (%) | 261.287 | 3,7 | 16,8 | 78,2 | 100 | 100 |
| Viento (m/s) | 259.540 | 0 | 0,11 | 1,64 | 5,56 | 9,31 |
| Precipitación (mm/15 min) | 265.038 | 0 | 0 | 0 | 1,1 | 16,4 |
| T suelo 10 cm (°C) | 265.035 | 0,02 | 0,05 | 9,15 | 21,9 | 24,94 |
| T suelo 50 cm (°C) | 265.038 | 0,06 | 0,17 | 8,51 | 15,88 | 16,87 |
| Onda corta (W/m²) | 262.942 | −10 | −4,4 | 0,3 | 948,6 | 1.308 |

---

## 3. Qué falta para pasar de diagnóstico a dataset publicable

1. **Descargar `Table1`** del logger. Recupera el RECORD del tramo 2025–26, aclara el
   desplazamiento de reloj y devuelve los 4 registros del 2025-09-07. Además, si el logger
   siguió registrando, recupera todo lo posterior al 2026-04-13. La memoria guarda 495,8
   días: al 2026-12-09, la fila más antigua retenida ya es ≈ 2025-08-01, y el tramo se pierde
   a razón de un día por día.
2. **Revisar los umbrales de `qc.yaml` contra fuentes citables** y reemplazar los
   [REF POR VERIFICAR].
3. **Llevar las banderas al productor** (`build_registry.py`), para que la entrega a GEO
   Mountains también las tenga. Esto cerraría los elementos WIGOS 8-03 y 8-04.
4. **Hacer en terreno las verificaciones de la ficha §3.1.** Las que más pesan para la
   revisión por pares son:
   - alturas de sensores;
   - modelos y números de serie;
   - orientación de la veleta;
   - si el pluviómetro tiene calefacción;
   - el `.CR8`;
   - la geometría del claro;
   - la altitud GNSS.
