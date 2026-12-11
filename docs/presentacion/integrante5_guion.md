# Guion de exposición — Parte 5: Evaluación estadística, atención e interpretación

Guion completo de la parte 5. Acompaña a `docs/presentacion/integrante5_diapositivas.md`, en el mismo orden. La versión corta (5 diapositivas, unos 4 minutos) está en `integrante5_guion_corto.md`. Todas las cifras provienen de `notebooks/05_integrante5_evaluacion_e_interpretacion.ipynb` y `runs/eval/val_summary.json`, medidas en `val` ($n = 5\,183$) integrando Partes 1, 2 y 3. El conjunto `test` permanece bloqueado hasta integrar la Parte 4.

## Cómo usar este guion

- Cada diapositiva tiene un bloque **Texto para decir** listo para leerse o decirse en voz alta.
- Duración estimada: unos 7 minutos a ritmo normal en 7 diapositivas principales.
- Las 3 diapositivas de respaldo están al final y solo se abren si surgen preguntas.

---

## Diapositiva 1. Presentación de la parte (45 s)

**Título en pantalla:** «Evaluación estadística, atención e interpretación»

**Texto para decir:**

> Mi parte es la quinta: el evaluador unificado del equipo, las pruebas estadísticas para distinguir mejoras reales de ruido, el análisis de atención y el cierre metodológico.
>
> La pregunta central que responde esta parte es cuántas preguntas faltantes tolera cada familia de modelos antes de cruzar dos puntos de MAE, si las diferencias entre los baselines clásicos y el Transformer son estadísticamente reales, y qué patrones muestran las capas de atención.
>
> El evaluador ya unifica en validación los diez modelos disponibles de las Partes 2 y 3 bajo exactamente las mismas 30 combinaciones activas: los dos prorrateos, los seis modelos clásicos de Manuela —incluyendo MICE, Ridge y LightGBM— y el comité de cinco semillas del Transformer Fase 1 de Jonatan. El conjunto de prueba sigue bloqueado hasta que se integre la Parte 4.

**Señalar:** la pregunta y la línea del recorrido.

---

## Diapositiva 2. Curva de tolerancia al umbral de 2 puntos (65 s)

**Título en pantalla:** «El salto a modelos multivariados suma ~4 ítems; el Transformer lidera en abandono»

**Texto para decir:**

> Esta figura responde la primera mitad de nuestra pregunta de investigación usando la rejilla densa de 4 a 36 preguntas ocultas en validación, frente al umbral rojo de dos puntos de MAE.
>
> Lo primero y más honesto que muestra la gráfica es dónde ocurre el gran salto: en omisión aleatoria arriba, el prorrateo por subescala cruza los dos puntos a las 18,2 preguntas faltantes en promedio —y en Ansiedad cae antes, a las 16,4—. Al pasar a imputación multivariada, MICE ya sube a 21,7, Ridge a 22,1 y LightGBM a 22,3 preguntas: más de cuatro ítems extra sobre el prorrateo. Encima de eso, el comité Transformer añade un margen fino hasta 22,6 preguntas.
>
> En abandono temprano real por orden `Q#I`, abajo, la separación entre modelos multivariados se nota un poco más: prorrateo cruza en 16,4, LightGBM en 18,8 y el comité Transformer en 19,3 preguntas —casi tres ítems más que el prorrateo y medio ítem por encima de LightGBM—.

**Señalar:** la línea roja en 2,0, la brecha grande entre la curva naranja punteada y el grupo multivariado, y los recuadros de cruce en abandono.

---

## Diapositiva 3. Bootstrap pareado y Holm-Bonferroni (65 s)

**Título en pantalla:** «Mejora contundente frente a prorrateo y ganancia fina real sobre LightGBM»

**Texto para decir:**

> Para separar señal real de ruido aplicamos bootstrap pareado con mil réplicas sobre los mismos 5 183 participantes de validación y ajustamos los doce escenarios con Holm-Bonferroni.
>
> Ponemos a propósito dos escalas distintas lado a lado para ser completamente transparentes. A la izquierda, frente al prorrateo por subescala, la ganancia del Transformer es masiva: −1,02 puntos en promedio global, con intervalo de −1,04 a −1,00, y hasta −5,09 puntos cuando falta la subescala completa de Estrés.
>
> A la derecha comparamos el Transformer contra nuestro mejor baseline clásico, MICE más LightGBM. Aunque el comité gana de forma estadísticamente significativa en los 12 escenarios, la magnitud cuenta la verdadera historia: en MCAR leve la diferencia es de apenas 2 centésimas de punto, prácticamente un empate clínico; en cambio, cuando la omisión es estructural y severa, la ventaja crece hasta −0,12 puntos en abandono con 10 ítems y −0,32 puntos cuando falta toda la subescala de Depresión.

**Señalar:** la escala del panel A (−5 a 0) frente a la escala fina del panel B (−0,5 a 0), destacando `dropout_k10` (−0,124) y `block_dep_100` (−0,324).

---

## Diapositiva 4. Métricas clínicas co-primarias (55 s)

**Título en pantalla:** «Menor cambio de categoría clínica y mejor discriminación en los 8 modelos»

**Texto para decir:**

> En métricas clínicas co-primarias, calculadas todas bajo la misma regla de redondeo `classify_predicted_scores`, se confirma exactamente el mismo patrón en los ocho modelos competitivos.
>
> A la izquierda, el porcentaje de participantes que cambia de categoría de severidad baja de 33,4 % en prorrateo por subescala a 27,9 % en MICE, 27,3 % en Ridge, 27,1 % en LightGBM y 26,6 % en el comité Transformer —una reducción pareada de 6,85 puntos porcentuales frente a prorrateo y 0,50 frente a LightGBM, que en `block_dep_100` llega a 2,76 puntos porcentuales menos—.
>
> En el centro y la derecha, el Macro-F1 de las cinco categorías sube de 0,591 a 0,679 en LightGBM y 0,683 en el Transformer, mientras el PR-AUC de riesgo alto alcanza 0,963 y 0,964 respectivamente.

**Señalar:** el salto de las dos barras superiores (prorrateo) al bloque multivariado, y la barra azul oscura inferior del comité Transformer.

---

## Diapositiva 5. Subgrupos demográficos y sesgo por severidad (55 s)

**Título en pantalla:** «Mejora uniforme por subgrupos; la compresión extrema afecta a ambos paradigmas»

**Texto para decir:**

> Verificamos si las mejoras dependían del país o la edad predominante en el dataset. En el panel izquierdo, el Transformer supera consistentemente tanto al prorrateo —entre 28 % y 32 % menos error— como a MICE más LightGBM —entre 0,05 y 0,08 puntos menos— en cada país, género y grupo etario.
>
> El panel derecho deja una lección clínica clave: la compresión hacia el centro de la escala no es un defecto exclusivo del Transformer, sino una propiedad compartida por ambos paradigmas al estimar valores esperados bajo alta incertidumbre. Cuando falta la subescala completa, ambos sobreestiman casos normales y subestiman casos extremadamente severos, aunque el Transformer comprime ligeramente menos que LightGBM: −4,2 puntos frente a −4,6 en *Extremely Severe*.

**Señalar:** las diferencias verdes frente a LightGBM en el panel A y las parejas de barras rojas/naranjas en los extremos *Normal* y *Extremely Severe* del panel B.

---

## Diapositiva 6. Análisis responsable de mapas de atención (60 s)

**Título en pantalla:** «La atención en Capa 1 agrupa subescalas y consulta ítems observados»

**Texto para decir:**

> Promediamos los mapas de atención de las cinco semillas en `mcar_40` sobre validación para observar cómo fluye la información dentro del Transformer.
>
> En la Capa 1, a la izquierda, emergen con nitidez los tres bloques diagonales de Depresión, Ansiedad y Estrés sin haber dado etiquetas de subescala en el preentrenamiento. Las preguntas ocultas dedican el 62,5 % de su atención a preguntas DASS observadas y ponderan de 2,8 a 4,9 veces más su propia subescala que las otras dos. En la Capa 3 la atención se vuelve más global e integra información auxiliar.
>
> Cerramos esta lámina con la advertencia metodológica obligatoria: un mayor peso de atención muestra qué variables pesaron más en el cómputo de esa capa, pero no prueba causalidad clínica ni sustituye una interpretación diagnóstica.

**Señalar:** los tres cuadrados diagonales en la Capa 1 (panel A) y la caída de las barras de Capa 1 a Capa 3 (panel C).

---

## Diapositiva 7. Límites y cierre hacia la evaluación única en prueba (45 s)

**Título en pantalla:** «Límites actuales y plan para la evaluación única en prueba»

**Texto para decir:**

> En conclusión, el evaluador único ya integra las Partes 1, 2 y 3 con nueve pruebas automáticas superadas y nos da una respuesta matizada y defendible: el grueso de la ganancia frente al prorrateo se logra con modelos multivariados clásicos como LightGBM, mientras el Tabular Transformer Fase 1 aporta una ventaja real pero focalizada en abandono severo y subescalas completas.
>
> Dos puntos quedan abiertos antes del veredicto final: primero, integrar la Parte 4 —el MLP con máscara, el ajuste fino de Fase 2 y la ablación sin preentrenar— para verificar si la Fase 2 reduce la compresión en casos extremadamente severos; segundo, desbloquear una sola vez el conjunto de prueba con `--split test --allow-test` y publicar los intervalos definitivos.

**Señalar:** las cuatro viñetas en orden.

---

## Preguntas probables y respuestas cortas

1. **¿Si la diferencia global entre Transformer y LightGBM es de solo 0,06 puntos, vale la pena usar un Transformer?**
   Depende del régimen de datos faltantes: en omisión aleatoria leve (20 %–40 %), `MICE + LightGBM` ofrece desempeño prácticamente equivalente con menor costo computacional; en abandono temprano severo (`dropout_k10`, −0,124 pts) y pérdida de una subescala completa (`block_dep_100`, −0,324 pts y −2,76 pp de cambio de categoría), el Transformer aporta una mejora más marcada. Además falta ver cuánto suma el ajuste fino en Fase 2.
2. **¿Por qué el evaluador reporta MAE-30 de 2,444 para LightGBM si en el cuaderno de Parte 2 aparecía ~2,09?**
   Porque en el cuaderno 02 el promedio se calculó sobre las 36 combinaciones (incluyendo las 6 celdas triviales de `block_*_100` con error 0 por construcción). El evaluador único excluye esas 6 celdas para todos los modelos por igual: `2,09 × 36 / 30` da exactamente `2,444`.
3. **¿Por qué aplicar Holm-Bonferroni además del bootstrap pareado?**
   El bootstrap pareado cancela la variabilidad entre participantes al evaluar los mismos 5 183 individuos, y Holm-Bonferroni controla falsos positivos al contrastar los 12 escenarios simultáneamente.
4. **¿Los mapas de atención prueban qué síntomas causan depresión o ansiedad?**
   No. Solo indican peso numérico en el cómputo de la red; mayor atención no implica causalidad clínica.
