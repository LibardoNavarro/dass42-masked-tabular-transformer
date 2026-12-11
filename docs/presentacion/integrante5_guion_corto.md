# Guion corto de exposición — Parte 5: Evaluación final en prueba, atención e interpretación

Versión corta del guion definitivo de la parte 5 (~4 minutos, 5 diapositivas principales + 4 de respaldo). Acompaña a `docs/presentacion/integrante5_diapositivas_corta.md` con las cifras finales en `test` ($n = 5\,178$).

---

## Diapositiva 1. Presentación de la parte (30 s)

**Título en pantalla:** «Evaluación final en prueba, atención e interpretación»

> Mi parte cierra el proyecto: evaluamos una única vez en prueba ($n = 5\,178$) los doce modelos congelados en validación de las cuatro partes anteriores —prorrateo, clásicos, MLP con máscara y Transformer Fase 1 y Fase 2— bajo las mismas 30 celdas activas y las mismas máscaras.

---

## Diapositiva 2. Curva de tolerancia al umbral de 2 puntos (50 s)

**Título en pantalla:** «El salto multivariado suma ~4 ítems; Fase 2 tolera 22,7 en MCAR y 19,5 en abandono»

> En la rejilla densa de 4 a 36 preguntas ocultas en prueba, el gran salto es dejar el prorrateo: en MCAR pasa de 18,3 preguntas a 22,4 con LightGBM, 22,6 con el MLP y 22,7 con el Transformer Fase 2 (+4,4 ítems). En abandono real por `Q#I`, sube de 16,4 a 19,0 con LightGBM, 19,3 con MLP y 19,5 con Fase 2 (+3,2 ítems).

---

## Diapositiva 3. Bootstrap pareado y Holm-Bonferroni (55 s)

**Título en pantalla:** «Fase 2 gana a Prorrateo (12/12), LightGBM (12/12) y rompe el empate con MLP (9/12)»

> Con bootstrap pareado de mil réplicas y Holm-Bonferroni, el Transformer Fase 2 ahorra 1,05 puntos frente a prorrateo (12/12) y 0,073 frente a LightGBM (12/12, llegando a −0,474 sin subescala de Depresión y −0,169 en abandono extremo). Frente al MLP con máscara, Fase 1 empataba estadísticamente (2,384 vs 2,387) y es el ajuste fino Fase 2 (2,371) el que rompe el empate con −0,017 puntos y 9 de 12 escenarios significativos.

---

## Diapositiva 4. Métricas clínicas co-primarias (40 s)

**Título en pantalla:** «Menor cambio de categoría clínica y mayor discriminación en los 10 modelos»

> En métricas clínicas sobre prueba, el cambio de categoría baja de 33,6 % con prorrateo a 27,1 % con LightGBM, 26,6 % con MLP y Fase 1, y 26,5 % con Fase 2 (−7,14 puntos porcentuales frente a prorrateo), con Macro-F1 de 0,680 y PR-AUC de 0,967.

---

## Diapositiva 5. Conclusiones, atención y límites (55 s)

**Título en pantalla:** «Conclusiones definitivas, atención y límites clínicos»

> En resumen: el mayor salto es pasar de prorrateo a modelos multivariados (−0,97 pts con LightGBM); el MLP empata al Transformer Fase 1 y el Transformer Fase 2 lidera en abandono severo y bloques completos, con generalización exacta entre validación (2,370) y prueba (2,371). La atención de Capa 1 agrupa subescalas sin etiquetas previas (2,8×–4,9×) recordando siempre que no prueba causalidad clínica, y aunque Fase 2 reduce la compresión en *Extremely Severe* (−3,9 frente a −4,4 de LightGBM), ese límite clínico impide uso diagnóstico autónomo.
