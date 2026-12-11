# Guion corto de exposición — Parte 5: Evaluación estadística, atención e interpretación

Versión corta del guion de la parte 5, para cuando el tiempo de exposición es reducido. Acompaña a `docs/presentacion/integrante5_diapositivas_corta.md`, en el mismo orden. La versión completa (7 diapositivas, unos 7 minutos) está en `integrante5_guion.md`. Todas las cifras provienen de `notebooks/05_integrante5_evaluacion_e_interpretacion.ipynb` en `val` ($n = 5\,183$); `test` permanece bloqueado hasta integrar Partes 2 y 4.

## Cómo usar este guion

- Duración: unos 4 minutos a ritmo normal en 5 diapositivas principales.
- Las 4 diapositivas de respaldo están al final y solo se muestran si surgen preguntas.

## Qué se conserva y qué pasa a respaldo

| Contenido | En la versión corta | En la versión completa |
|---|---|---|
| Presentación de la parte y contrato del evaluador | Diapositiva 1 | Diapositiva 1 |
| Curva de tolerancia al umbral de 2 puntos | Diapositiva 2 | Diapositiva 2 |
| Bootstrap pareado + Holm-Bonferroni | Diapositiva 3 | Diapositiva 3 |
| Métricas clínicas co-primarias | Diapositiva 4 | Diapositiva 4 |
| Subgrupos demográficos y sesgo por severidad | Resumido en Diapositivas 4–5 + respaldo | Diapositiva 5 |
| Mapas de atención (5 semillas) | Resumido en Diapositiva 5 + respaldo | Diapositiva 6 |
| Límites y cierre hacia `test` | Diapositiva 5 | Diapositiva 7 |

---

## Diapositiva 1. Presentación de la parte (35 s)

**Título en pantalla:** «Evaluación estadística, atención e interpretación»

**Texto para decir:**

> Mi parte es la quinta: el evaluador unificado del equipo, las pruebas estadísticas, el análisis de atención y el cierre metodológico.
>
> Hoy presentamos el evaluador funcionando sobre validación comparando el comité de cinco semillas del Transformer Fase 1 frente al prorrateo por subescala y global; el conjunto de prueba permanece estrictamente bloqueado hasta que las Partes 2 y 4 congelen sus modelos finales.

**Señalar:** la pregunta y la línea del recorrido.

---

## Diapositiva 2. Curva de tolerancia al umbral de 2 puntos (55 s)

**Título en pantalla:** «El comité Transformer tolera de 3 a 4 preguntas ocultas más antes de 2 pts»

**Texto para decir:**

> Usando la rejilla densa de 4 a 36 ítems ocultos en validación, respondemos cuántas preguntas pueden faltar antes de cruzar los dos puntos de MAE, marcados en rojo.
>
> En omisión aleatoria, el prorrateo cruza a las 18,2 preguntas faltantes en promedio, mientras el comité Transformer tolera hasta 22,6 —más de cuatro preguntas extra y más de la mitad del cuestionario—. En abandono real por `Q#I`, pasa de 16,4 a 19,3 preguntas ocultas, casi tres ítems adicionales, con una dispersión mínima entre las cinco semillas.

**Señalar:** la línea roja en 2,0 y los recuadros de cruce en MCAR y abandono.

---

## Diapositiva 3. Bootstrap pareado y Holm-Bonferroni (50 s)

**Título en pantalla:** «Mejora estadísticamente real en los 12 escenarios (bootstrap + Holm)»

**Texto para decir:**

> Para verificar que estas ganancias no son ruido, aplicamos bootstrap pareado con mil réplicas sobre los mismos participantes y corrección de Holm-Bonferroni por comparaciones múltiples.
>
> En las 30 combinaciones activas, el comité reduce el MAE en 1,02 puntos frente al prorrateo por subescala y en 0,82 frente al prorrateo global, con intervalos de confianza muy estrechos que nunca cruzan cero. La diferencia es estadísticamente significativa en los 12 escenarios en ambos paneles.

**Señalar:** la línea vertical en cero y el título superior con los intervalos globales.

---

## Diapositiva 4. Métricas clínicas co-primarias (45 s)

**Título en pantalla:** «Reduce el cambio de categoría clínica y mantiene equidad por subgrupos»

**Texto para decir:**

> En métricas clínicas sobre validación, el comité reduce el porcentaje de personas que cambian de categoría clínica de 33,4 % a 26,6 % —casi siete puntos porcentuales menos—, eleva el Macro-F1 de severidad a 0,683 y el PR-AUC de riesgo alto a 0,964. Además, esta reducción se mantiene uniforme entre 28 % y 32 % al segmentar por país, género y edad.

**Señalar:** las tres barras azules oscuras del comité (26,6 %, 0,683 y 0,964).

---

## Diapositiva 5. Límites, atención y plan final en prueba (55 s)

**Título en pantalla:** «Límites clínicos, atención y evaluación única final en prueba»

**Texto para decir:**

> Cerramos con tres puntos clave. Primero, el principal límite clínico es la compresión hacia el centro: en casos extremadamente severos la Fase 1 subestima un punto con omisión parcial y 4,2 puntos sin subescala. Segundo, en las cinco semillas la atención de Capa 1 concentra el 62,5 % del peso en ítems observados y atiende de 2,8 a 4,9 veces más a la propia subescala, aclarando siempre que mayor atención no implica causalidad clínica.
>
> Por último, `test` sigue bloqueado por código. Apenas se integren LightGBM, Ridge, el MLP y la Fase 2, se registran sus `.npz` en `src/evaluate.py` y corremos una única vez la evaluación definitiva en prueba.

**Señalar:** las cuatro viñetas en orden.

---

## Preguntas probables y respuestas cortas

1. **¿Por qué bootstrap pareado + Holm-Bonferroni?**
   El bootstrap pareado compara ambos modelos sobre los mismos individuos para separar señal real de ruido muestral, y Holm-Bonferroni controla falsos positivos al evaluar los 12 escenarios a la vez.
2. **¿Por qué se evalúan 30 combinaciones y no 36?**
   Porque en `block_dep_100`, `block_anx_100` y `block_str_100` hay 6 subescalas completamente visibles cuyo error es 0 por construcción; incluirlas sesgaría el promedio a la baja.
3. **¿Los mapas de atención explican qué causa depresión o ansiedad?**
   No. Solo muestran cuánto pesó cada ficha en el cómputo de la red; mayor peso de atención no prueba causalidad clínica.
