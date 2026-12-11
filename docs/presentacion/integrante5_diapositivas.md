---
marp: true
paginate: false
size: 16:9
style: |
  section { font-size: 25px; padding: 44px 60px; place-content: start; }
  section.portada, section.separador { place-content: safe center; }
  h1 { font-size: 46px; }
  h2 { font-size: 33px; margin-bottom: 0.4em; }
  p > img { display: block; margin: 0 auto; }
  section.texto { font-size: 30px; }
  section.texto h2 { font-size: 36px; }
  section.texto pre { font-size: 23px; margin-bottom: 1em; }
  section.tabla table { font-size: 18px; width: 100%; }
  section.tabla th, section.tabla td { padding: 6px 10px; }
  section.tabla p { font-size: 19px; margin-top: 0.6em; }
  li { margin-bottom: 0.15em; }
---

<!-- Versión completa de las diapositivas de la parte 5 (7 diapositivas principales y 3 de respaldo, unos 7 minutos).
     La versión corta está en integrante5_diapositivas_corta.md. El texto que se dice está en integrante5_guion.md.
     Todas las cifras provienen de notebooks/05_integrante5_evaluacion_e_interpretacion.ipynb y runs/eval/val_summary.json (conjunto val; test bloqueado hasta integrar Parte 4).
     Sin números en los títulos ni en las páginas: las partes se unen después en una sola presentación.
     Las diapositivas de respaldo van al final y solo se muestran si hay preguntas. -->

<!-- _class: portada -->

# Evaluación estadística, atención e interpretación

**Proyecto DASS-42 — Parte 5: comparación honesta y cierre metodológico**

**Pregunta:** ¿cuántas preguntas extra tolera cada familia antes de superar 2 puntos de MAE, son reales las diferencias frente a LightGBM y prorrateo, y qué muestra la atención?

- **Entrada:** líneas base clásicas (Parte 2) y predicciones `.npz` del Transformer (Parte 3)
- **Salida:** curva de tolerancia, IC 95 % por bootstrap pareado, métricas clínicas y mapas de atención
- **Referencia:** 10 modelos en `val` sobre las 30 celdas activas (`test` bloqueado hasta Parte 4)

**Recorrido:** tolerancia a 2 pts → bootstrap pareado → métricas clínicas → subgrupos y atención → límites

---

## El salto a modelos multivariados suma ~4 ítems; el Transformer lidera en abandono

![w:760](../../figures/31_curva_tolerancia_2pts.png)

En `val` (`eval_masks_curve.npz`): en **MCAR**, Prorrateo cruza 2 pts en **18,2**, `LightGBM` en **22,3** y Transformer en **22,6**; en **abandono `Q#I`**, **16,4 → 18,8 → 19,3**.

---

## Mejora contundente frente a prorrateo y ganancia fina real sobre LightGBM

![w:940](../../figures/32_bootstrap_pareado_escenarios.png)

Bootstrap pareado (1 000 réplicas, IC 95 %, Holm 12/12 en `val`): **−1,022** vs prorrateo y **−0,060** `[−0,066, −0,053]` vs `MICE + LightGBM` (hasta **−0,324** en `block_dep_100`).

---

## Menor cambio de categoría clínica y mejor discriminación en los 8 modelos

![w:980](../../figures/33_metricas_clinicas_severidad.png)

En `val` (30 celdas): cambio de categoría baja de **33,4 %** (prorrateo) a **27,1 %** (`LightGBM`) y **26,6 %** (Transformer); Macro-F1 sube a **0,683** y PR-AUC a **0,964**.

---

## Mejora uniforme por subgrupos; la compresión extrema afecta a ambos paradigmas

![w:960](../../figures/35_subgrupos_y_sesgo_clinico.png)

El Transformer supera a prorrateo (**−28 % a −32 %**) y a `LightGBM` (**−0,05 a −0,08** pts) en todo subgrupo; sin subescala ambos subestiman *Extremely Severe* (`−4,2` vs `−4,6`).

---

## La atención en Capa 1 agrupa subescalas y consulta ítems observados

![w:980](../../figures/36_atencion_5semillas_capas.png)

En 5 semillas (`mcar_40`, `val`), los ítems ocultos dedican **62,5 %** del peso a ítems DASS observados y **2,8× a 4,9×** más a su propia subescala. **Mayor atención no prueba causalidad clínica.**

---

<!-- _class: texto -->

## Límites actuales y plan para la evaluación única en prueba

- **Evaluación aún en `val` (falta Parte 4):** Partes 1, 2 y 3 ya están integradas; `test` sigue bloqueado (`allow_test=False`) hasta congelar MLP, Fase 2 y ablación
- **Costo vs beneficio en MCAR leve:** en `mcar_20`/`mcar_40`, `MICE + LightGBM` casi empata al Transformer (`−0,02` pts); la ventaja real surge en abandono severo y bloques completos
- **Compresión en extremos clínicos:** falta comprobar si el ajuste fino (Fase 2) reduce el sesgo negativo en *Extremely Severe*
- **Siguiente paso:** registrar Parte 4 en `src/evaluate.py` y ejecutar una única vez `--split test --allow-test`

---

<!-- _class: separador -->

# Diapositivas de respaldo

Solo se muestran si hay preguntas.

---

## Respaldo: reconstrucción ítem a ítem en celdas ocultas (`val`)

![w:980](../../figures/34_metricas_mecanisticas_qwk.png)

El comité Transformer logra QWK de **0,66–0,68** en omisión parcial y **0,58** en subescala completa (`LightGBM` **0,65–0,68** y **0,57**; prorrateo **0,10**).

---

<!-- _class: tabla -->

## Respaldo: tabla unificada en las 30 combinaciones activas (`val`)

| Modelo | MAE-30 | ≤ 2 pts | Cambio cat. | Macro-F1 | PR-AUC |
|---|---:|---:|---:|---:|---:|
| Moda / Mediana (Parte 2) | 6,141 / 5,411 | 31,4 % / 33,1 % | 56,5 % / 53,9 % | 0,365 / 0,390 | 0,877 / 0,891 |
| Prorrateo (subescala) | 3,406 | 52,3 % | 33,4 % | 0,591 | 0,898 |
| Prorrateo (global) | 3,205 | 48,6 % | 32,6 % | 0,616 | 0,948 |
| KNN k=30 (Parte 2) | 2,563 | 55,3 % | 28,2 % | 0,666 | 0,959 |
| MICE BayesianRidge (Parte 2) | 2,531 | 55,5 % | 27,9 % | 0,671 | 0,960 |
| MICE + Ridge (Parte 2) | 2,466 | 56,2 % | 27,3 % | 0,676 | 0,963 |
| MICE + LightGBM (Parte 2) | 2,444 | 56,8 % | 27,1 % | 0,679 | 0,963 |
| Transformer solo-DASS (3 sem.) | 2,487 | 56,4 % | 27,5 % | 0,674 | 0,960 |
| **Transformer Fase 1 (5 sem.)** | **2,384** | **57,7 %** | **26,6 %** | **0,683** | **0,964** |

Fuente: `notebooks/05_integrante5_evaluacion_e_interpretacion.ipynb`, conjunto `val` ($n = 5\,183$).

---

<!-- _class: texto -->

## Respaldo: garantías del evaluador único (`src/evaluate.py`)

- **Bloqueo de `test`:** cualquier llamada sobre `test` sin `allow_test=True` lanza `PermissionError`
- **30 celdas activas:** excluye las 6 celdas triviales de `block_*_100` para todos los modelos (incluidos los 6 de Parte 2)
- **Regla única clínica:** usa `classify_predicted_scores` (`np.rint` en `[0, 42]`) para severidad y riesgo alto
- **Verificación automática:** 9 pruebas en `tests/verify_integrante5.py` y huellas SHA-256 intactas
