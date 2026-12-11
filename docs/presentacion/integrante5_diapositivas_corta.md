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
     Todas las cifras provienen de notebooks/05_integrante5_evaluacion_e_interpretacion.ipynb (conjunto val; test bloqueado hasta integrar Parte 4).
     Sin números en los títulos ni en las páginas: las partes se unen después en una sola presentación.
     Las diapositivas de respaldo van al final y solo se muestran si hay preguntas. -->

<!-- _class: portada -->

# Evaluación estadística, atención e interpretación

**Proyecto DASS-42 — Parte 5: comparación honesta y cierre metodológico**

**Pregunta:** ¿cuántas preguntas extra tolera cada familia antes de 2 puntos de MAE, son reales las diferencias y qué muestra la atención?

- **Entrada:** 6 baselines clásicos (Parte 2) y Transformer Fase 1 (Parte 3)
- **Salida:** curva de tolerancia, bootstrap pareado (IC 95 %) y mapas de atención
- **Referencia:** 10 modelos en `val` sobre 30 celdas activas (cierre único en `test` tras Parte 4)

**Recorrido:** tolerancia a 2 pts → bootstrap pareado → métricas clínicas → límites y cierre

---

## Pasar a modelos multivariados suma ~4 ítems; el Transformer lidera en abandono

![w:760](../../figures/31_curva_tolerancia_2pts.png)

En `val` (`eval_masks_curve.npz`): **MCAR** cruza 2 pts en **18,2** (prorrateo), **22,3** (`LightGBM`) y **22,6** (Transformer); **abandono `Q#I`** en **16,4 → 18,8 → 19,3**.

---

## Mejora real en los 12 escenarios frente a prorrateo y frente a LightGBM

![w:940](../../figures/32_bootstrap_pareado_escenarios.png)

Bootstrap pareado (1 000 réplicas, IC 95 %, Holm 12/12 en `val`): **−1,022** vs prorrateo y **−0,060** `[−0,066, −0,053]` vs `LightGBM` (hasta **−0,324** en `block_dep_100`).

---

## Menor cambio de categoría clínica y mejor desempeño en los 8 modelos

![w:960](../../figures/33_metricas_clinicas_severidad.png)

Cambio de categoría baja de **33,4 %** (prorrateo) a **27,1 %** (`LightGBM`) y **26,6 %** (Transformer); Macro-F1 sube a **0,683** y PR-AUC a **0,964** (`val`).

---

<!-- _class: texto -->

## Límites clínicos, atención y evaluación única final en prueba

- **Costo vs beneficio:** en MCAR leve, `MICE + LightGBM` casi empata al Transformer (`−0,02` pts); la ventaja real surge en abandono severo (`−0,12`) y bloques (`−0,32`)
- **Sesgo hacia el centro compartido:** sin subescala, *Extremely Severe* se subestima `−4,2` pts (Transformer) y `−4,6` (`LightGBM`)
- **Atención (5 semillas, Capa 1):** 62,5 % del peso va a ítems observados y 2,8×–4,9× a la propia subescala (**no implica causalidad clínica**)
- **Cierre pendiente (Parte 4):** registrar MLP, Fase 2 y ablación en `src/evaluate.py` y ejecutar una sola vez `--split test --allow-test`

---

<!-- _class: separador -->

# Diapositivas de respaldo

Solo se muestran si hay preguntas.

---

## Respaldo: mapas de atención promedio en 5 semillas (`mcar_40`, `val`)

![w:980](../../figures/36_atencion_5semillas_capas.png)

En Capa 1 agrupa las tres subescalas sin etiquetas previas; en Capa 3 la atención se vuelve global (1,1×–1,4×). **Mayor atención no prueba causalidad.**

---

## Respaldo: subgrupos demográficos y sesgo por severidad real (`val`)

![w:960](../../figures/35_subgrupos_y_sesgo_clinico.png)

Mejora uniforme frente a prorrateo (**−28 % a −32 %**) y frente a `LightGBM` (**−0,05 a −0,08** pts) en país, género y edad; ambos comprimen los extremos clínicos.

---

## Respaldo: reconstrucción ítem a ítem en celdas ocultas (`val`)

![w:980](../../figures/34_metricas_mecanisticas_qwk.png)

QWK de **0,66–0,68** en omisión parcial y **0,58** en subescala completa (`LightGBM` **0,65–0,68** y **0,57**; prorrateo **0,10**).

---

<!-- _class: texto -->

## Respaldo: garantías del evaluador único (`src/evaluate.py`)

- **Bloqueo de `test`:** cualquier llamada sobre `test` sin `allow_test=True` lanza `PermissionError`
- **30 celdas activas:** excluye las 6 celdas triviales de `block_*_100` para los 10 modelos
- **Regla única clínica:** usa `classify_predicted_scores` (`np.rint` en `[0, 42]`)
- **Verificación automática:** 9 pruebas en `tests/verify_integrante5.py` y huellas SHA-256 intactas
