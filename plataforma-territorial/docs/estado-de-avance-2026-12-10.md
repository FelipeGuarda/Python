---
title: "Plataforma Territorial Bosque Pehuén — Estado de avance"
subtitle: "Fundación Mar Adentro"
date: "10 de diciembre de 2026"
lang: es-CL
---

# En una frase

La plataforma ya muestra datos reales de clima, riesgo de incendio y cámaras trampa del Bosque Pehuén sobre un mapa del parque. Los próximos tres meses son para ponerla al día, sumar análisis y dejarla lista para publicarse como sitio web.

La publicación en internet (hosting, dominio, acceso) no forma parte de este plan. Este plan cubre solo las funcionalidades.

# Qué hay hoy

La plataforma tiene cuatro secciones.

| Sección | Qué muestra | Estado |
|---|---|---|
| **Observatorio** | Mapa satelital del parque con su límite, las 27 estaciones de cámaras trampa (especies registradas y fotos de cada una) y una capa de vegetación activable | Funciona con datos reales |
| **Dashboard → Meteorología** | Historia de la estación meteorológica desde 2018, selector de variables, rosa de vientos y comparación de dos períodos | Funciona con datos reales |
| **Dashboard → Riesgo de incendio** | Índice diario de riesgo, cómo contribuye cada factor, dirección del viento y tres semanas de historia y pronóstico | Funciona con datos reales y pronóstico actualizado a diario |
| **Dashboard → Cámaras y Fauna** | Especies más detectadas, horario de actividad, ocupación por estación y alertas de especies prioritarias o invasoras | Funciona con datos reales de las tres campañas (oct-2024 a may-2026) |
| **Asistente** | Chat para hacer preguntas a los datos | Demostración, todavía sin conexión real |
| **Reportes** | Generador de borradores de boletín | Demostración; ya se puede imprimir a PDF, falta exportar a Word |

**Escala de los datos:** cerca de 265 mil registros meteorológicos, unos 36 mil registros de cámaras trampa (2.522 detecciones de animales), 30 especies y tres campañas de terreno.

# Revisión del estado técnico

En general la plataforma funciona: todas las consultas de datos responden correctamente y la aplicación se construye sin errores. La revisión encontró algunas cosas que hay que corregir antes de mostrarla:

1. **La versión visible está atrasada respecto del código.** Hay correcciones de agosto, por ejemplo cómo se calcula la ocupación por estación, que todavía no aparecen en pantalla. Se corrige reconstruyendo la aplicación.
2. **El mapa todavía dibuja el límite antiguo del parque.** El límite definitivo, más detallado, ya está aprobado y solo falta incorporarlo.
3. **La estación meteorológica no transmite desde el 13 de abril de 2026** por una falla de antena. Esto es un problema de terreno, no de la plataforma, pero hoy la pantalla muestra el dato de abril como si fuera actual. Hay que avisarlo con claridad. El riesgo de incendio no se ve afectado, porque usa pronósticos externos que se actualizan a diario.
4. **Los datos de cámaras trampa están detenidos en la última carga (noviembre).** El proyecto de cámaras trampa avanzó a un formato de datos nuevo, más completo (por ejemplo, ahora registra si había personas o vehículos junto al animal), y la plataforma todavía no lo lee.
5. **Un indicador está mal rotulado.** «Días muestreados» cuenta en realidad los días con al menos una detección. El esfuerzo de muestreo real es de 13.598 días-cámara. Hay que corregir el rótulo o el cálculo.
6. **Detalles menores de calidad de código**, sin efecto visible para el usuario.

# Computador de la oficina como centro de operaciones

La idea es que el computador de la oficina (Windows) aloje la plataforma completa: la base de datos, la descarga automática de datos y el sitio.

**Dónde estamos:** el computador de la oficina hoy procesa las cámaras trampa y el análisis de interacciones entre especies. La plataforma y la base de datos nunca han corrido ahí de forma permanente. No es una migración a medio camino: es una primera instalación.

**Lo que ya está a favor:** el código casi no depende del sistema operativo y la aplicación visible no necesita compilarse en la oficina.

**Lo que falta:**

- Configurar los programas para que se inicien solos y corran como servicios de Windows.
- Ajustar la codificación de texto, porque algunos mensajes con caracteres especiales hacen fallar los programas en Windows.
- Conectar la oficina a la red privada (Tailscale) por la que llegan los datos de la estación.
- Reconstruir la base de datos en la oficina.
- Programar las tareas automáticas: el agente de literatura y el de agenda.

# Datos disponibles que aún no están en la plataforma

| Dato | Dónde está | Qué falta |
|---|---|---|
| Voltaje de batería de la estación, radiación de onda larga, máximos, mínimos y variabilidad | Ya está en la base de datos | Mostrarlos. Es rápido |
| Hidrografía, caminos, curvas de nivel y zona alta del parque | Archivos de mapa listos | Agregarlos como capas al mapa |
| Información nueva de cámaras trampa: presencia humana o de vehículos, episodios | Publicada por el proyecto de cámaras | Actualizar la lectura de datos |
| Serie meteorológica con control de calidad: marcas de datos dudosos y correcciones de reloj | Generada para el data paper | Incorporarla a Meteorología |
| Resultados de la investigación de interacciones: solapamiento horario entre especies, ocupación por altitud, actividad estacional | Resultados del análisis | Presentarlos con sus márgenes de incertidumbre |
| Notas de terreno y fechas de visita | Registros de terreno | Opcional, como contexto |
| Monitoreo acústico, calidad de agua, sitios socios (Nasampulli, PN Villarrica) | Planificado; todavía no hay datos | Esperar los datos |

# Próximos pasos, ordenados por dificultad

**Inmediatos (horas):**

1. Actualizar la aplicación visible e incorporar el límite definitivo del parque.
2. Avisar en Meteorología que la estación no transmite desde abril.
3. Corregir el indicador de días muestreados.
4. Mostrar el voltaje de batería y la radiación de onda larga.
5. Limpieza menor del código y de la documentación.

**Cortos (1 a 3 días):**

6. Capas de hidrografía, caminos y curvas de nivel en el mapa.
7. Máximos y mínimos en los gráficos de clima.
8. Optimizar la velocidad de carga del sitio.

**Medianos (1 a 2 semanas cada uno):**

9. Leer el formato nuevo de cámaras trampa (desbloquea los datos nuevos y la instalación en la oficina).
10. Ampliar la sección Cámaras: mapa de calor especie × estación, curva de acumulación de especies, tendencias mensuales y galería de imágenes.
11. Reportes con exportación real a Word y PDF.
12. Serie meteorológica con control de calidad.
13. Instalar la plataforma completa en el computador de la oficina.

**Grandes (3 semanas o más):**

14. Asistente real: responde preguntas consultando la base de datos y cita siempre de dónde sale cada número y cómo se calculó. Al principio es solo de uso interno.
15. Página de «Hallazgos» con los resultados de la investigación de interacciones entre especies, con sus márgenes de incertidumbre y tamaños de muestra.
16. Varios sitios (GEO Mountains, áreas socias), según los estándares de datos acordados con los socios.

**Dependen de terceros:** la reparación de la antena de la estación meteorológica y la llegada de datos acústicos, de agua y de sitios socios.

# Cronograma

| Horizonte | Objetivo | Contenido |
|---|---|---|
| **Mes 1** (hasta el 10 de enero) | Plataforma al día y honesta con sus datos | Pasos 1 a 8, lectura del formato nuevo de cámaras (9) e inicio de la instalación en la oficina (13) |
| **Mes 2** (hasta el 10 de febrero) | Más análisis visibles y oficina operando | Sección Cámaras ampliada (10), Reportes con exportación (11), instalación en la oficina terminada (13) y serie con control de calidad (12) |
| **Mes 3** (hasta el 10 de marzo) | Funcionalidades cerradas y listas para publicar | Asistente en versión interna (14), página de Hallazgos (15), revisión completa de textos en español y pruebas automáticas de los gráficos |
| **Mes 6** (hasta el 10 de junio) | Más allá de los tres meses | Publicación como sitio web (plan aparte), integración de datos acústicos y de socios a medida que lleguen, varios sitios (16), clasificador automático de especies para campañas nuevas y Asistente público solo después de asegurarlo |

# Riesgos y decisiones

- **Antena de la estación:** mientras no se repare, la plataforma no puede mostrar clima en tiempo real del parque. Es el principal riesgo para la presentación del producto.
- **Resultados de investigación en la plataforma:** se asume que sí se publican, hasta nuevo aviso.
- **Asistente público:** abrirlo al público requiere controles de uso y de costo. Mientras tanto se mantiene interno.
- **Decisión tomada:** el límite de 164 vértices es el definitivo del parque.
