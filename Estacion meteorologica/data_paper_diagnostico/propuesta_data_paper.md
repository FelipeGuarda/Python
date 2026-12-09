---
title: "Propuesta: data paper de la estación meteorológica de Bosque Pehuén"
date: 2026-12-09
---

# Propuesta: publicar la base de datos de la estación meteorológica de Bosque Pehuén

*Fundación Mar Adentro · 9 de diciembre de 2026*

## 1. Resumen ejecutivo

**Qué es.** Bosque Pehuén tiene una estación meteorológica automática Campbell Scientific
(datalogger CR800) que registra cada 15 minutos desde septiembre de 2018. El registro
consolidado va del 21-09-2018 al 13-04-2026: 7 años y medio y 265.038 registros. Mide:

- temperatura y humedad del aire;
- viento;
- lluvia;
- temperatura del suelo a 10 y 50 cm;
- radiación solar.

Hasta 2021 midió también la profundidad de nieve.

Un *data paper* es un artículo revisado por pares que describe una base de datos para que
otros la usen y la citen. No interpreta resultados.

**Qué tan completo está.** Muy completo en el tiempo:

- Falta **una sola hora** en siete años y medio: el registro tiene el **99,998 %** de los
  intervalos de 15 minutos.
- Tras un control de calidad preliminar, el **95,9 %** de los registros no tiene ninguna
  marca de problema en ninguna variable.
- Las variables más afectadas por marcas de problema son el viento (≈ 2 % de los registros,
  probablemente por hielo en invierno) y la humedad (≈ 1,4 %).
- Cinco canales del equipo nunca midieron bien (presión y parte de la radiación) y no se
  publicarían.

**¿Es publicable? Sí, con condiciones.** Los datos están en mejor estado que la mayoría de
las estaciones privadas de montaña. Lo débil es la **documentación del equipo**, que es
justo lo que un revisor de un data paper examina primero:

- no se sabe el modelo ni la altura de los sensores;
- nunca se ha calibrado un sensor;
- no hay bitácora de mantenciones;
- la altitud del sitio es provisional.

**Qué falta, en concreto:**

1. **Una visita a terreno**, la más urgente:
   - descargar los datos del datalogger (desde abril de 2026 no transmite);
   - fotografiar y anotar cada sensor;
   - medir alturas;
   - leer el reloj del equipo.

   Hay un plazo: la memoria del equipo ya está sobrescribiendo los datos de agosto de 2025,
   un día por día.
2. Resolver un posible desfase de reloj de ~10–20 minutos en los últimos 9 meses. La
   descarga lo resuelve.
3. Que las reglas del control de calidad se apoyen en referencias publicadas.
4. Tres decisiones institucionales: el nombre oficial de la estación, la licencia de los
   datos y el repositorio.

**Recomendación:** preparar el artículo para **Geoscience Data Journal**, después de la visita
a terreno. Si la documentación de los sensores no se puede completar, la alternativa es
**Data in Brief**, que exige y acepta una sección explícita de limitaciones.

---

## 2. Revista recomendada y alternativas

Los datos de revistas y costos (APC = cargo por publicación en acceso abierto) son el
contexto reunido el 09-12-2026, en parte de fuentes secundarias. **Hay que confirmarlos en
los sitios oficiales** antes de decidir.

| Revista | Lo relevante para nosotros | APC (por confirmar) | Encaje con nuestro dataset |
|---|---|---|---|
| **Geoscience Data Journal** (RMetS / Wiley) | Data papers cortos; su alcance incluye tiempo y clima | ~€1.600–1.680 (fuentes secundarias) | **Bueno.** Es la revista de la sociedad meteorológica: la audiencia correcta para una estación. Una serie de 7,5 años, casi sin vacíos, en un ecosistema andino poco instrumentado es un aporte legítimo. Esperarán metadatos de sensores completos. |
| **Data in Brief** (Elsevier) | Acepta data articles sin un artículo de investigación asociado; exige depósito público y una sección de limitaciones | ~USD 1.010 (estimado) | **Bueno, más permisivo.** La sección de limitaciones obligatoria encaja con lo que sabemos que falta (sin calibración, viento en un claro). Es la opción más barata y con menos riesgo de rechazo, con menos visibilidad en la comunidad meteorológica. |
| **ESSD** (Copernicus) | APC €1.400; evalúa unicidad, utilidad y completitud; revisión en discusión pública; exige reproducibilidad completa | €1.400 | **Débil como estación sola.** Los precedentes de montaña en ESSD suelen ser redes de varias estaciones, y una sola estación con sensores sin documentar difícilmente pasa el criterio de completitud. **Sí es una opción seria como artículo conjunto** con las otras estaciones de la red regional (ver abajo). |

**Opción conjunta (ESSD).** El proyecto GEO Mountains reúne tres sitios andinos: Bosque
Pehuén, PN Villarrica y la Reserva Nasampulli. Nasampulli tiene instrumentos de monitoreo:
un fluviómetro y nodos de bosque y abierto. Sobre las estaciones de PN Villarrica no tenemos
información: **[FALTA]**.

Un artículo de red, en coautoría con la UACh y el LNAS, sería más fuerte científicamente y
apuntaría más alto, pero depende de terceros y de que sus datos estén en un estado
comparable. **Propuesta:** publicar primero Bosque Pehuén solo, y plantear la red como un
segundo artículo dentro de GEO Mountains.

---

## 3. Esquema del artículo

Estado: **disponible** · **parcial** · **falta**.

| Sección | Contenido propuesto | Estado | De dónde sale |
|---|---|---|---|
| **Título tentativo** | *"Seven and a half years of 15-minute meteorological and soil-temperature observations from a forest clearing in the Andes of La Araucanía, Bosque Pehuén, Chile (2018–2026)"* | Disponible (a discutir) | Nombrar el tipo de bosque requiere confirmar el código `NP-AA` de la capa de vegetación |
| **Resumen** | Qué se mide, dónde, período, completitud, control de calidad, dónde está el dato | Parcial: falta el DOI | Este diagnóstico |
| **Introducción y justificación** | Escasez de estaciones de alta frecuencia en los Andes de la Araucanía; utilidad para riesgo de incendio, ecología (cámaras trampa × clima), hidrología y validación de modelos | Parcial: falta revisión bibliográfica | Debe citar redes existentes (DMC, DGA, otras) [REF POR VERIFICAR] |
| **Descripción del sitio** | Ubicación, área protegida (868,87 ha), vegetación (claro de pasto dentro de bosque semidenso), relieve (≈ 346 m de desnivel en 1 km), clima general | Parcial: altitud provisional (1.223 m); geometría del claro estimada (~80 m de diámetro, borde a ~40 m) sin medir; zona climática sin fuente | Ficha técnica GEO Mountains §1.4; capas de FMA |
| **Instrumentación y configuración** | Logger, sensores, alturas, intervalo de 15 min, agregaciones, programa | **Falta**: modelos, series y alturas de sensores; programa `.CR8` | Cabeceras de los archivos (solo el logger); visita a terreno |
| **Procesamiento y control de calidad** | Consolidación de las descargas (de-duplicación por contador), corrección del reloj 2023, referencia horaria UTC−3 fija, banderas de QC | Parcial: método y código listos; umbrales sin referencias citables; tramo 2025–26 con reloj sin verificar | `GeoMountains/build_registry.py`, `data_paper_diagnostico/` |
| **Estructura del dataset** | Archivos, variables, unidades, columnas de banderas, convención de estampa, valores faltantes | Disponible en borrador | Ficha §1.3 + `qc.yaml` |
| **Validación técnica** | Ver opciones abajo | Falta | — |
| **Notas de uso y limitaciones** | Viento no comparable con sitios abiertos; radiación sin calibrar (relativa); posible subcaptación de nieve; humedad con posible deriva; canales retirados; SR50 solo 2018–2021 | Disponible: las limitaciones ya están identificadas y medidas | Este diagnóstico |
| **Disponibilidad de código y datos** | Repositorio con DOI, licencia, versión del código | Falta: decisión institucional | Sección 7 |

**Validación técnica: opciones**, para elegir, **sin ejecutar todavía**:

- **A. Comparación con ERA5-Land** (reanálisis europeo, gratuito). Valida temperatura,
  humedad y precipitación, sobre todo la estacionalidad y el orden de magnitud.
  - Limitaciones: la celda de ~9 km no resuelve un claro de montaña. El viento **no** se
    puede comparar: el mástil está en un claro rodeado de bosque.
- **B. Comparación con estaciones cercanas** (DMC, DGA, INIA u otras de la zona; hay que
  buscarlas). Una comparación local es más directa.
  - Limitaciones: diferencias de altitud y de emplazamiento.
- **C. Coherencia interna**, que ya está hecha en parte: humedad ≤ 100 %, radiación
  nocturna ≈ 0, mínimo ≤ media ≤ máximo, mediodía solar, temperatura del suelo vs. del aire.

**Por verificar en cada revista:** si aceptan o exigen comparaciones con reanálisis o con
otras estaciones dentro de un data paper. Algunas revistas de datos piden explícitamente no
incluir análisis interpretativos.

---

## 4. Tabla tentativa de instrumentación

Solo el datalogger está documentado por el propio equipo. Los modelos "probables" se
deducen de los nombres de los canales: **no** están verificados y no se pueden publicar así.

| Variable | Sensor | Altura / profundidad | N.º de serie | Calibración | Estado en el registro |
|---|---|---|---|---|---|
| Datalogger | Campbell Scientific **CR800**, s/n **42107**, OS `CR800.Std.31.03`, programa `estacion_tres_hermanas.CR8` (firma 10101) | — | 42107 | — | Operativo 2018–2026 |
| Paquete de estación | GRWS100 **[FALTA confirmar]** | — | — | — | — |
| Temperatura y humedad del aire | [FALTA] (probable: sonda Campbell tipo HMP60 o HC2S3) | [FALTA] | [FALTA] | Nunca | Opera; humedad con posible deriva desde 2023 |
| Velocidad y dirección del viento | [FALTA] (probable: 03002 Wind Sentry) | [FALTA] | [FALTA] | Nunca | Opera; ≈ 2 % con probable hielo en invierno |
| Precipitación | [FALTA] (probable: pluviómetro de balancín tipo TE525, sin calefacción) | [FALTA] | [FALTA] | Nunca | Opera; posible subcaptación de nieve |
| Temperatura del suelo | [FALTA] (probable: termistores Campbell 107) | 10 y 50 cm nominales, [FALTA] reales | [FALTA] | Nunca | Opera |
| Radiación de onda corta incidente | [FALTA] (probable: radiómetro neto de 4 componentes tipo CNR4) | [FALTA] | [FALTA] | Nunca | Opera, sin calibrar (valor relativo) |
| Radiación de onda larga y reflejada, albedo | mismo radiómetro | [FALTA] | [FALTA] | Nunca | **No se publica**: nunca funcionó bien |
| Presión atmosférica | [FALTA] (probable: tipo CS106) | — | [FALTA] | Nunca | **No se publica**: nunca funcionó |
| Distancia a la superficie (nieve) | [FALTA] (probable: SR50 / SR50A) | [FALTA] | [FALTA] | Nunca | Opera 2018-09 → 2021-09; luego falla |
| Fecha de instalación | ≈ 2018-05-28, estimada desde el contador interno | — | — | — | [FALTA] fecha documentada |
| Altitud | 1.223 m, provisional (modelo de elevación vía Open-Meteo) | — | — | — | [FALTA] medición GNSS |

---

## 5. Información pendiente para el equipo de terreno

**En la próxima visita, que es urgente:**

1. **Descargar la tabla `Table1` completa** del datalogger y guardar el archivo sin editar.
2. **Anotar la hora que marca el reloj del datalogger** y, al mismo tiempo, la hora de un
   reloj de referencia (por ejemplo, la del celular con hora automática). Hay que anotar las
   dos lecturas, no la diferencia. Si es necesario ajustar el reloj, anotarlo antes y después.
3. **Copiar el programa del datalogger** (`estacion_tres_hermanas.CR8`).
4. **Fotografiar cada sensor**, incluida la placa con marca, modelo y número de serie.
5. **Medir con huincha la altura** sobre el suelo de cada sensor: termohigrómetro,
   anemómetro, veleta, pluviómetro, radiómetro y sensor de nieve. Medir también la
   profundidad real de las sondas de suelo, si es posible sin desenterrarlas, o anotar si no
   se puede.
6. **Verificar con brújula hacia dónde apunta la veleta** cuando marca norte. Desde 2018 no
   se ha registrado ningún promedio con viento del norte, y hay que descartar un error de
   orientación.
7. **Anotar si el pluviómetro tiene calefacción.**
8. **Cuatro fotos desde el mástil**, una hacia cada punto cardinal. Medir la distancia al
   borde del bosque en esas cuatro direcciones y estimar la altura de los árboles.
9. **Revisar el estado del termohigrómetro**: suciedad, nidos, telas de araña, filtro.
10. **Medir la altitud** con un GPS de precisión. La UACh o el LNAS podrían prestar un
    equipo.

**En oficina / administración:**

11. Buscar la **orden de compra original de 2018**: traería la fecha de instalación y la
    lista de sensores con sus números de serie.
12. Reunir cualquier registro de **mantenciones o visitas** desde 2018, aunque sea por
    correo o en fotos.
13. Confirmar si **GRWS100** es el nombre comercial del equipo que se compró.

---

## 6. Riesgos para la revisión por pares y cómo mitigarlos

| Riesgo | Por qué le importa a un revisor | Mitigación |
|---|---|---|
| **Sensores sin modelo, serie ni altura documentados** | Sin esto la serie no es reutilizable con confianza; es lo primero que se revisa | Visita a terreno (sección 5). Si algún dato no se puede recuperar, declararlo explícitamente. |
| **Nunca se ha calibrado un sensor** | La exactitud no está garantizada; la humedad muestra una posible deriva desde 2023 | Declararlo sin rodeos en limitaciones. Tras la visita, comparar con un sensor de referencia temporal o calibrar. Publicar la radiación solo como magnitud relativa. |
| **Referencia horaria** | Errores de hora contaminan cualquier análisis diario | Ya resuelto para 2018–jul 2025 (UTC−3 fijo, verificado con el sol; salto de 2023 corregido y marcado). El tramo ago 2025–abr 2026 queda marcado como "reloj no verificado" hasta la descarga. |
| **Emplazamiento fuera de las guías OMM** (mástil en un claro rodeado de bosque) | El viento y, en parte, la lluvia no representan terreno abierto | Decirlo explícitamente: el dataset es representativo **del claro**, no de la región. Publicar la geometría medida del claro. [REF POR VERIFICAR: WMO-No. 8, Anexo 1.B, clasificación de emplazamientos] |
| **Vacíos largos** | — | **Riesgo bajo.** Solo hay una hora faltante. Los vacíos "largos" son de calidad (viento congelado, humedad saturada) y van marcados, no borrados. |
| **Cambios de sensor no documentados** | Un cambio silencioso rompe la homogeneidad de la serie | El programa del logger no cambió en 2018–2025 (firma constante). No hay evidencia de cambios de sensor, pero tampoco registro. Mitigar con la bitácora (sección 5, punto 12). |
| **Canales defectuosos** | Publicar valores imposibles daña la credibilidad | Ya resuelto: los cinco canales defectuosos no se publican y se explica por qué. |
| **Subcaptación de nieve en la lluvia** | La lluvia invernal puede estar subestimada | Marcar sin corregir (ya hecho; ≈ 43 % de la lluvia total queda bajo sospecha como techo). Confirmar si hay calefacción. |
| **Reglas de control de calidad sin referencias** | — | Reemplazar los umbrales propios por criterios citables antes de enviar. |

---

## 7. Repositorio, formatos y licencia

- **Repositorio: Zenodo.** Es gratuito, entrega un DOI y versiona los datos, lo que permite
  publicar una versión 1.0 y luego una 1.1 con los datos recuperados en terreno sin perder
  la cita. Alternativa: el repositorio institucional de la UACh, si GEO Mountains lo
  prefiere [por verificar].
- **Formatos:**
  - **CSV** (UTF-8, una fila cada 15 minutos, hora con su desfase explícito `-03:00`) para
    cualquier usuario;
  - **NetCDF compatible con la convención CF** para usuarios de modelación
    [REF POR VERIFICAR: CF Conventions, versión vigente];
  - un archivo de metadatos (la ficha técnica) y el código de procesamiento con su propio
    DOI.
- **Licencia: CC BY 4.0** (uso libre con atribución). Es lo que suelen esperar las revistas
  de datos y los repositorios. **Es una decisión institucional pendiente.** Ojo: la
  plataforma de riesgo de incendio de FMA usa CC BY-NC 4.0; eso cubre esa plataforma, no
  estos datos, y una cláusula "no comercial" puede no ser aceptada por algunas revistas
  [por verificar en cada revista].

---

## 8. Próximos pasos

| # | Paso | Responsable | Depende de |
|---|---|---|---|
| 1 | Visita a terreno con la lista de la sección 5 | Equipo de terreno | — (**urgente**: la memoria del equipo se sobrescribe) |
| 2 | Decidir nombre oficial de la estación, licencia y repositorio | Dirección | — |
| 3 | Integrar la descarga, verificar el reloj 2025–26 y regenerar el registro y las banderas | Felipe | 1 |
| 4 | Sustituir los umbrales de calidad por referencias publicadas | Felipe | — |
| 5 | Confirmar en los sitios oficiales los requisitos y costos de las tres revistas, y su política sobre comparaciones | Felipe | — |
| 6 | Elegir la validación técnica (ERA5-Land y/o estaciones cercanas) y ejecutarla | Felipe | 5 |
| 7 | Redactar el manuscrito (en inglés) y depositar los datos en Zenodo | Felipe + coautores | 2, 3, 6 |
| 8 | Conversar con UACh / LNAS la opción de un artículo de red en ESSD | Dirección | — |

*Detalle técnico completo: `diagnostico_tecnico.md`. Toda cifra de este documento sale de
`out/cifras.json`, generado por un script reproducible.*
