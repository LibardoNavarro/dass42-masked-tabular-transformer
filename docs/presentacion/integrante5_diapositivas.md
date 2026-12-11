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
  li { margin-bottom: 0.15em; }
---

<!-- Versión completa de las diapositivas de la parte 5 (7 diapositivas principales y 3 de respaldo, unos 7 minutos).
     La versión corta está en integrante5_diapositivas_corta.md. El texto que se dice está en integrante5_guion.md.
     Todas las cifras provienen de notebooks/05_integrante5_evaluacion_e_interpretacion.ipynb y runs/eval/val_summary.json (conjunto val; test bloqueado hasta integrar Partes 2 y 4).
     Sin números en los títulos ni en las páginas: las partes se unen después en una sola presentación.
     Las diapositivas de respaldo van al final y solo se muestran si hay preguntas. -->

<!-- _class: portada -->

# Evaluación estadística, atención e interpretación

**Proyecto DASS-42 — Parte 5: comparación honesta y cierre metodológico**

**Pregunta:** ¿cuántas preguntas extra tolera el modelo antes de superar 2 puntos de MAE, son reales las diferencias frente a las referencias y qué muestra la atención?

- **Entrada:** predicciones en formato común (`.npz`) y modelos guardados en `runs/`
- **Salida:** curva de tolerancia, IC 95 % por bootstrap pareado, métricas clínicas y mapas de atención
- **Referencia:** prorrateo por subescala y prorrateo global en `val` (pendiente cierre final en `test`)

**Recorrido:** tolerancia a 2 pts → bootstrap pareado → métricas clínicas → subgrupos y atención → límites

---

## El comité Transformer tolera de 3 a 4 preguntas ocultas más antes de 2 pts

![w:770](../../figures/29_curva_tolerancia_2pts.png)

En `val` (`eval_masks_curve.npz`): bajo **MCAR** cruza 2,0 pts a las **22,6** preguntas (prorrateo **18,2**, +4,4); en **abandono `Q#I`** a las **19,3** (prorrateo **16,4**, +2,9).

---

## La mejora es real y significativa en los 12 escenarios tras Holm-Bonferroni

![w:960](../../figures/30_bootstrap_pareado_escenarios.png)

Bootstrap pareado (1 000 réplicas, IC 95 %, `val`): **−1,022** `[−1,043, −1,003]` frente a prorrateo por subescala y **−0,821** `[−0,854, −0,789]` frente a global (**12/12 significativos**).

---

## Menor cambio de categoría clínica y mayor discriminación de riesgo alto

![w:980](../../figures/31_metricas_clinicas_severidad.png)

En las 30 combinaciones activas de `val`: cambio de categoría baja de **33,4 %** a **26,6 %** (`−6,85 pp`, IC `[−7,11, −6,57]`); Macro-F1 sube de **0,591** a **0,683** y PR-AUC de **0,898** a **0,964**.

---

## Mejora uniforme por subgrupos, pero subestima casos extremadamente severos

![w:940](../../figures/33_subgrupos_y_sesgo_clinico.png)

Reducción estable del **27,8 % al 31,6 %** por país, género y edad en `val`; límite clínico: comprime hacia el centro (`−1,0` parcial / `−4,2` sin subescala en *Extremely Severe*).

---

## La atención en Capa 1 agrupa subescalas y consulta ítems observados

![w:980](../../figures/34_atencion_5semillas_capas.png)

En 5 semillas (`mcar_40`, `val`), los ítems ocultos dedican **62,5 %** del peso a ítems DASS observados y **2,8× a 4,9×** más a su propia subescala. **Mayor atención no prueba causalidad clínica.**

---

<!-- _class: texto -->

## Límites actuales y plan para la evaluación única en prueba

- **Evaluación aún provisional en `val`:** `test` permanece bloqueado (`allow_test=False`) hasta integrar los modelos finales de **Parte 2** (Ridge, LightGBM) y **Parte 4** (MLP, Fase 2 y ablación)
- **Compresión en extremos clínicos:** falta comprobar si el ajuste fino (Fase 2) reduce el sesgo negativo en *Extremely Severe*
- **Atención descriptiva, no causal:** los pesos reflejan flujo interno de información, no diagnóstico clínico
- **Siguiente paso:** registrar Partes 2 y 4 en `src/evaluate.py` y correr una única vez `--split test --allow-test`

---

<!-- _class: separador -->

# Diapositivas de respaldo

Solo se muestran si hay preguntas.

---

## Respaldo: reconstrucción ítem a ítem en celdas ocultas (`val`)

![w:980](../../figures/32_metricas_mecanisticas_qwk.png)

El comité Transformer logra QWK de **0,66–0,68** en omisión parcial y **0,58** en subescala completa (prorrateo por subescala **0,10**, global **0,49**).

---

## Respaldo: resumen comparativo en las 30 combinaciones activas (`val`)

| Modelo | MAE-30 (comité) | Cambio cat. | Macro-F1 | PR-AUC |
|---|---:|---:|---:|---:|
| Prorrateo (subescala) | 3,406 | 33,4 % | 0,591 | 0,898 |
| Prorrateo (global) | 3,205 | 32,6 % | 0,616 | 0,948 |
| Transformer solo-DASS (3 sem.) | 2,487 | 27,5 % | 0,674 | 0,960 |
| **Transformer Fase 1 (5 sem.)** | **2,384** | **26,6 %** | **0,683** | **0,964** |

Fuente: `notebooks/05_integrante5_evaluacion_e_interpretacion.ipynb`, conjunto `val` ($n = 5\,183$).

---

<!-- _class: texto -->

## Respaldo: garantías del evaluador único (`src/evaluate.py`)

- **Bloqueo de `test`:** cualquier llamada sobre `test` sin `allow_test=True` lanza `PermissionError`
- **30 celdas activas:** excluye las 6 celdas triviales de `block_*_100` donde el error es 0 por construcción
- **Regla única clínica:** usa `classify_predicted_scores` (`np.rint` en `[0, 42]`) para severidad y riesgo alto
- **Verificación automática:** 8 pruebas en `tests/verify_integrante5.py` y huellas SHA-256 intactas
