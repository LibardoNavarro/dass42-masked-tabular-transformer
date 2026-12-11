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
  section.texto { font-size: 29px; }
  section.texto h2 { font-size: 36px; }
  section.texto pre { font-size: 23px; margin-bottom: 1em; }
  li { margin-bottom: 0.15em; }
---

<!-- Versión corta de las diapositivas de la parte 5 (5 diapositivas principales y 4 de respaldo, unos 4 minutos).
     La versión completa está en integrante5_diapositivas.md. El texto que se dice está en integrante5_guion_corto.md.
     Todas las cifras provienen de notebooks/05_integrante5_evaluacion_e_interpretacion.ipynb (conjunto val; test bloqueado hasta integrar Partes 2 y 4).
     Sin números en los títulos ni en las páginas: las partes se unen después en una sola presentación.
     Las diapositivas de respaldo van al final y solo se muestran si hay preguntas. -->

<!-- _class: portada -->

# Evaluación estadística, atención e interpretación

**Proyecto DASS-42 — Parte 5: comparación honesta y cierre metodológico**

**Pregunta:** ¿cuántas preguntas extra tolera el modelo antes de 2 puntos de MAE, son reales las diferencias y qué muestra la atención?

- **Entrada:** predicciones `.npz` y modelos en `runs/` (formato común)
- **Salida:** curva de tolerancia, bootstrap pareado (IC 95 %) y mapas de atención
- **Referencia:** prorrateo subescala y global en `val` (cierre único en `test` pendiente)

**Recorrido:** tolerancia a 2 pts → bootstrap pareado → métricas clínicas → límites y cierre

---

## El comité Transformer tolera de 3 a 4 preguntas ocultas más antes de 2 pts

![w:770](../../figures/29_curva_tolerancia_2pts.png)

En `val` (`eval_masks_curve.npz`): **MCAR** cruza 2,0 pts en **22,6** vs **18,2** preguntas (+4,4); **abandono `Q#I`** en **19,3** vs **16,4** (+2,9).

---

## Mejora estadísticamente real en los 12 escenarios (bootstrap + Holm)

![w:940](../../figures/30_bootstrap_pareado_escenarios.png)

Bootstrap pareado (1 000 réplicas, IC 95 %, `val`): **−1,022** `[−1,043, −1,003]` vs subescala y **−0,821** `[−0,854, −0,789]` vs global; **12/12 significativos** tras Holm-Bonferroni.

---

## Reduce el cambio de categoría clínica y mantiene equidad por subgrupos

![w:960](../../figures/31_metricas_clinicas_severidad.png)

Cambio de categoría baja de **33,4 %** a **26,6 %** (`−6,85 pp`), Macro-F1 sube a **0,683** y PR-AUC a **0,964**; mejora del **28 % al 32 %** por país, género y edad (`val`).

---

<!-- _class: texto -->

## Límites clínicos, atención y evaluación única final en prueba

- **Sesgo hacia el centro:** en *Extremely Severe* subestima `−1,0` punto (parcial) y `−4,2` (sin subescala)
- **Atención (5 semillas, Capa 1):** 62,5 % del peso va a ítems observados y 2,8×–4,9× más a la propia subescala (**no implica causalidad clínica**)
- **Evaluación aún en `val`:** `test` permanece bloqueado (`allow_test=False`) hasta congelar **Parte 2** (Ridge, LightGBM) y **Parte 4** (MLP, Fase 2 y ablación)
- **Siguiente paso:** registrar Partes 2 y 4 en `src/evaluate.py` y ejecutar una sola vez `--split test --allow-test`

---

<!-- _class: separador -->

# Diapositivas de respaldo

Solo se muestran si hay preguntas.

---

## Respaldo: mapas de atención promedio en 5 semillas (`mcar_40`, `val`)

![w:980](../../figures/34_atencion_5semillas_capas.png)

En Capa 1 agrupa las tres subescalas sin etiquetas previas; en Capa 3 la atención se vuelve global (1,1×–1,4×). **Mayor atención no prueba causalidad.**

---

## Respaldo: subgrupos demográficos y sesgo por severidad real (`val`)

![w:940](../../figures/33_subgrupos_y_sesgo_clinico.png)

La reducción del MAE frente al prorrateo es estable (27,8 %–31,6 %) en país, género y edad; el principal límite es la compresión en los extremos clínicos.

---

## Respaldo: reconstrucción ítem a ítem en celdas ocultas (`val`)

![w:980](../../figures/32_metricas_mecanisticas_qwk.png)

QWK de **0,66–0,68** en omisión parcial y **0,58** en subescala completa (prorrateo por subescala **0,10**, global **0,49**).

---

<!-- _class: texto -->

## Respaldo: garantías del evaluador único (`src/evaluate.py`)

- **Bloqueo de `test`:** cualquier llamada sobre `test` sin `allow_test=True` lanza `PermissionError`
- **30 celdas activas:** excluye las 6 celdas triviales de `block_*_100`
- **Regla única clínica:** usa `classify_predicted_scores` (`np.rint` en `[0, 42]`)
- **Verificación automática:** 8 pruebas en `tests/verify_integrante5.py` y huellas SHA-256 intactas
