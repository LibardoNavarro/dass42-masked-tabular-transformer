# Guion de exposición — Parte 5: Evaluación final en prueba, atención e interpretación

Guion definitivo de la parte 5 tras completar las Partes 1, 2, 3 y 4 y ejecutar la evaluación única final en `test` ($n = 5\,178$). Acompaña a `docs/presentacion/integrante5_diapositivas.md`, en el mismo orden. La versión corta está en `integrante5_guion_corto.md`.

## Cómo usar este guion

- Duración estimada: unos 7 minutos a ritmo normal en 7 diapositivas principales.
- Las 3 diapositivas de respaldo están al final y solo se abren si surgen preguntas.

---

## Diapositiva 1. Presentación de la parte (45 s)

**Título en pantalla:** «Evaluación final en prueba, atención e interpretación»

**Texto para decir:**

> Mi parte es la quinta y cierra el proyecto: el evaluador unificado, las pruebas estadísticas definitivas sobre el conjunto de prueba, el análisis de atención y las conclusiones finales.
>
> Una vez congelados en validación los doce modelos de las cuatro partes anteriores —los dos prorrateos, los seis clásicos de Manuela, el MLP con máscara y el Transformer ajustado en Fase 2 de Manuel, y el Transformer Fase 1 de Jonatan— abrimos una única vez el conjunto de prueba de 5 178 personas para emitir el veredicto definitivo sin fuga de datos.

**Señalar:** la pregunta y la línea del recorrido.

---

## Diapositiva 2. Curva de tolerancia al umbral de 2 puntos (65 s)

**Título en pantalla:** «El salto multivariado suma ~4 ítems; Fase 2 tolera hasta 22,7 en MCAR y 19,5 en abandono»

**Texto para decir:**

> Esta figura responde en prueba la primera mitad de nuestra pregunta de investigación usando la rejilla densa de 4 a 36 preguntas faltantes frente al umbral rojo de dos puntos de MAE.
>
> En omisión aleatoria arriba, el prorrateo por subescala cruza los dos puntos a las 18,3 preguntas en promedio —y en Ansiedad cae antes, a las 16,5—. Pasar a modelos multivariados produce el gran salto: LightGBM aguanta 22,4 preguntas, el MLP con máscara 22,6 y el Transformer Fase 2 alcanza 22,7 preguntas faltantes, más de la mitad del cuestionario y 4,4 preguntas extra sobre el prorrateo.
>
> En abandono temprano real por `Q#I`, abajo, prorrateo cruza en 16,4 preguntas, LightGBM en 19,0, el MLP en 19,3 y el Transformer Fase 2 en 19,5 preguntas —más de tres ítems adicionales sobre prorrateo y medio ítem por encima de LightGBM—.

**Señalar:** la línea roja en 2,0 y los recuadros de cruce en MCAR y abandono.

---

## Diapositiva 3. Bootstrap pareado y Holm-Bonferroni (65 s)

**Título en pantalla:** «Fase 2 gana a Prorrateo (12/12), LightGBM (12/12) y rompe el empate frente al MLP (9/12)»

**Texto para decir:**

> Con bootstrap pareado de mil réplicas y corrección de Holm-Bonferroni comparamos nuestro mejor modelo congelado, el Transformer Fase 2, contra las tres referencias clave en escalas honestas.
>
> Panel A: frente al prorrateo clínico ahorra 1,05 puntos en promedio global y más de 5 puntos en bloques completos, significativo en los 12 escenarios.
>
> Panel B: frente a MICE más LightGBM gana en los 12 escenarios con −0,073 puntos globales; en MCAR leve casi empatan (−0,016 a −0,018), pero la ventaja crece fuerte en abandono extremo (−0,169) y sin la subescala de Depresión (−0,474 puntos).
>
> Panel C: frente al MLP con máscara de cinco semillas el resultado es muy revelador. En Fase 1 el Transformer y el MLP empataban estadísticamente (2,384 vs 2,387), y es el ajuste fino de Fase 2 (2,371) el que rompe el empate con −0,017 puntos globales, ganando en los 9 escenarios de omisión parcial y empatando en los 3 bloques completos.

**Señalar:** los tres paneles de izquierda a derecha, destacando `block_dep_100` (−0,474) en B y los 9 escenarios significativos en C.

---

## Diapositiva 4. Métricas clínicas co-primarias (50 s)

**Título en pantalla:** «Menor cambio de categoría clínica y mayor discriminación en los 10 modelos competitivos»

**Texto para decir:**

> En las métricas clínicas co-primarias sobre prueba, el porcentaje de participantes que cambia de categoría baja de 33,6 % con prorrateo a 27,1 % con LightGBM, 26,6 % con el MLP y Fase 1, y 26,5 % con el Transformer Fase 2 —una reducción pareada de 7,14 puntos porcentuales frente a prorrateo—. El Macro-F1 de las cinco categorías sube de 0,587 a 0,680 y el PR-AUC de riesgo alto alcanza 0,967.

**Señalar:** las barras de Prorrateo arriba frente a LightGBM, MLP y Transformer Fase 2 abajo.

---

## Diapositiva 5. Subgrupos demográficos y sesgo por severidad (55 s)

**Título en pantalla:** «Equidad uniforme por subgrupos; Fase 2 mitiga parcialmente la compresión extrema»

**Texto para decir:**

> A la izquierda comprobamos que en prueba la mejora frente al prorrateo y frente a LightGBM se mantiene consistente en todos los países, géneros y edades.
>
> A la derecha respondemos una duda clave que teníamos tras la Fase 1: el ajuste fino de Fase 2 con pérdida Huber alineada a los 2 puntos sí logra reducir la compresión hacia el centro frente a LightGBM y Fase 1 —por ejemplo, en subescala completa pasa de +3,7 a +2,5 en Normal y de −4,4 a −3,9 en *Extremely Severe*—. Sin embargo, el sesgo negativo en casos extremos persiste como límite estructural y confirma que el modelo no debe usarse como sustituto diagnóstico autónomo.

**Señalar:** el panel B comparando las barras naranjas de LightGBM contra las rojas de Fase 2 en *Normal* y *Extremely Severe*.

---

## Diapositiva 6. Análisis responsable de mapas de atención (55 s)

**Título en pantalla:** «La atención en Capa 1 agrupa las subescalas y consulta ítems observados»

**Texto para decir:**

> En prueba se replica exactamente el patrón de validación en los mapas de atención promedio de cinco semillas en `mcar_40`. En la Capa 1 emergen con claridad los tres bloques diagonales de Depresión, Ansiedad y Estrés sin etiquetas previas: los ítems ocultos dedican 62,4 % de su atención a ítems observados y ponderan entre 2,8 y 4,9 veces más a su propia subescala. En la Capa 3 la atención se distribuye de forma global.
>
> Reiteramos siempre la advertencia obligatoria: mayor peso de atención muestra qué variables pesaron más en el cómputo de la red, pero no prueba causalidad clínica.

**Señalar:** los tres bloques diagonales en Capa 1 y la caída de barras en el panel C.

---

## Diapositiva 7. Conclusiones definitivas y límites (50 s)

**Título en pantalla:** «Conclusiones definitivas y límites honestos del proyecto»

**Texto para decir:**

> Cerramos con cuatro conclusiones claras y verificadas en prueba. Primero, en cuestionarios DASS-42 incompletos pueden faltar hasta 22,7 preguntas en MCAR y 19,5 en abandono real antes de superar 2 puntos de MAE, frente a 18,3 y 16,4 del prorrateo. Segundo, el grueso de la mejora (−0,97 puntos) viene de pasar a imputación multivariada como LightGBM; un MLP bien diseñado con máscara empata al Transformer Fase 1, y el Transformer Fase 2 logra el mejor desempeño global (2,371), con su mayor valor en abandono severo y bloques completos.
>
> Tercero, los puntajes de validación (2,370) y prueba (2,371) coinciden al milésimo, confirmando generalización sin fuga ni sobreajuste. Y cuarto, dejamos claros los límites: la compresión en casos extremadamente severos, el sesgo muestral del dataset y la ablación sin preentrenamiento como trabajo futuro inmediato.

**Señalar:** las cuatro viñetas en orden.
