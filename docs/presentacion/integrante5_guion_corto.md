# Guion corto de exposición — Parte 5: Evaluación estadística, atención e interpretación

Versión corta del guion de la parte 5, para cuando el tiempo de exposición es reducido. Acompaña a `docs/presentacion/integrante5_diapositivas_corta.md`, en el mismo orden. La versión completa (7 diapositivas, unos 7 minutos) está en `integrante5_guion.md`. Todas las cifras provienen de `notebooks/05_integrante5_evaluacion_e_interpretacion.ipynb` en `val` ($n = 5\,183$) integrando Partes 1, 2 y 3; `test` permanece bloqueado hasta integrar Parte 4.

## Cómo usar este guion

- Duración: unos 4 minutos a ritmo normal en 5 diapositivas principales.
- Las 4 diapositivas de respaldo están al final y solo se muestran si surgen preguntas.

## Qué se conserva y qué pasa a respaldo

| Contenido | En la versión corta | En la versión completa |
|---|---|---|
| Presentación de la parte y contrato del evaluador | Diapositiva 1 | Diapositiva 1 |
| Curva de tolerancia al umbral de 2 puntos (clásicos vs Transformer) | Diapositiva 2 | Diapositiva 2 |
| Bootstrap pareado + Holm-Bonferroni (vs Prorrateo y vs LightGBM) | Diapositiva 3 | Diapositiva 3 |
| Métricas clínicas co-primarias (8 modelos) | Diapositiva 4 | Diapositiva 4 |
| Subgrupos demográficos y sesgo por severidad | Resumido en Diapositiva 5 + respaldo | Diapositiva 5 |
| Mapas de atención (5 semillas) | Resumido en Diapositiva 5 + respaldo | Diapositiva 6 |
| Límites y cierre hacia `test` | Diapositiva 5 | Diapositiva 7 |

---

## Diapositiva 1. Presentación de la parte (35 s)

**Título en pantalla:** «Evaluación estadística, atención e interpretación»

**Texto para decir:**

> Mi parte es la quinta: el evaluador unificado del equipo, las pruebas estadísticas, el análisis de atención y el cierre metodológico.
>
> Hoy presentamos el evaluador funcionando sobre validación ya con diez modelos integrados: prorrateo, los seis modelos clásicos de Parte 2 —incluyendo MICE, Ridge y LightGBM— y el comité de cinco semillas del Transformer Fase 1; el conjunto de prueba permanece bloqueado hasta congelar la Parte 4.

**Señalar:** la pregunta y la línea del recorrido.

---

## Diapositiva 2. Curva de tolerancia al umbral de 2 puntos (55 s)

**Título en pantalla:** «Pasar a modelos multivariados suma ~4 ítems; el Transformer lidera en abandono»

**Texto para decir:**

> Usando la rejilla densa de 4 a 36 preguntas faltantes en validación, respondemos cuántas preguntas pueden faltar antes de cruzar los dos puntos de MAE.
>
> El gran salto ocurre al pasar del prorrateo univariado a modelos multivariados: en MCAR, el prorrateo cruza a las 18,2 preguntas, LightGBM sube a 22,3 y el comité Transformer llega a 22,6. En abandono real por `Q#I`, el prorrateo cruza a las 16,4 preguntas, LightGBM a 18,8 y el Transformer a 19,3 —casi tres ítems más que el prorrateo y medio ítem extra frente a LightGBM—.

**Señalar:** la línea roja en 2,0 y los recuadros de cruce en MCAR y abandono.

---

## Diapositiva 3. Bootstrap pareado y Holm-Bonferroni (50 s)

**Título en pantalla:** «Mejora real en los 12 escenarios frente a prorrateo y frente a LightGBM»

**Texto para decir:**

> Con bootstrap pareado de mil réplicas y corrección de Holm-Bonferroni comprobamos qué diferencias son reales. Frente al prorrateo por subescala el Transformer ahorra 1,02 puntos en las 30 combinaciones activas, y frente a MICE más LightGBM gana de forma significativa en los 12 escenarios pero con una ganancia global fina de −0,06 puntos.
>
> En MCAR leve ambos casi empatan clínicamente (−0,02 puntos), mientras la ventaja real del Transformer aparece en abandono severo (−0,12) y pérdida de toda la subescala de Depresión (−0,32).

**Señalar:** el contraste de escalas entre el panel A y el panel B, apuntando a `block_dep_100` (−0,324).

---

## Diapositiva 4. Métricas clínicas co-primarias (45 s)

**Título en pantalla:** «Menor cambio de categoría clínica y mejor desempeño en los 8 modelos»

**Texto para decir:**

> En las tres métricas clínicas co-primarias el orden es idéntico: el porcentaje de personas que cambian de categoría baja de 33,4 % en prorrateo a 27,1 % en LightGBM y 26,6 % en el comité Transformer, mientras el Macro-F1 sube a 0,683 y el PR-AUC de riesgo alto alcanza 0,964.

**Señalar:** el salto de prorrateo al bloque multivariado y la barra azul inferior del comité.

---

## Diapositiva 5. Límites, atención y plan final en prueba (55 s)

**Título en pantalla:** «Límites clínicos, atención y evaluación única final en prueba»

**Texto para decir:**

> Cerramos con cuatro conclusiones honestas. Primero, en MCAR leve LightGBM casi empata al Transformer con menor cómputo; el valor diferencial del Transformer está en abandono severo y bloques completos. Segundo, la compresión hacia el centro en casos extremadamente severos ocurre en ambos modelos (−4,2 en Transformer y −4,6 en LightGBM sin subescala). Tercero, en cinco semillas la atención de Capa 1 dedica 62,5 % del peso a ítems observados y 2,8×–4,9× a su subescala, aclarando siempre que mayor atención no prueba causalidad clínica.
>
> Por último, `test` sigue bloqueado por código hasta integrar la Parte 4 y ejecutar una sola vez la evaluación definitiva en prueba.

**Señalar:** las cuatro viñetas en orden.

---

## Preguntas probables y respuestas cortas

1. **¿Vale la pena el Transformer si solo gana 0,06 puntos globales frente a LightGBM?**
   En MCAR leve LightGBM es una alternativa muy competitiva y ligera; el Transformer marca una diferencia más apreciable en abandono extremo (−0,12 pts) y subescala completa de Depresión (−0,32 pts y −2,76 pp menos cambio de categoría), y aún resta evaluar el ajuste fino en Fase 2.
2. **¿Por qué se evalúan 30 combinaciones y no 36?**
   Porque en `block_dep_100`, `block_anx_100` y `block_str_100` hay 6 subescalas completamente visibles cuyo error es 0 por construcción; incluirlas sesgaría el promedio a la baja para todos los modelos.
3. **¿Los mapas de atención explican qué causa depresión o ansiedad?**
   No. Solo muestran cuánto pesó cada ficha en el cómputo de la red; mayor peso de atención no prueba causalidad clínica.
