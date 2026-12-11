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
  section.texto { font-size: 28px; }
  section.texto h2 { font-size: 36px; }
  section.texto pre { font-size: 23px; margin-bottom: 1em; }
  li { margin-bottom: 0.15em; }
---

<!-- Versión corta de las diapositivas de la parte 5 — CIERRE FINAL EN TEST (5 diapositivas principales y 4 de respaldo, unos 4 minutos).
     Todas las cifras provienen de notebooks/05_integrante5_evaluacion_e_interpretacion.ipynb y runs/eval/test_summary.json (n=5 178). -->

<!-- _class: portada -->

# Evaluación final en prueba, atención e interpretación

**Proyecto DASS-42 — Parte 5: veredicto definitivo y cierre metodológico**

**Pregunta:** ¿cuántas preguntas tolera cada familia antes de 2 puntos de MAE, son reales las diferencias y qué muestra la atención?

- **Entrada:** los 12 modelos congelados en `val` de Partes 1, 2, 3 y 4
- **Salida:** evaluación única final en `test` ($n = 5\,178$), bootstrap pareado y atención
- **Regla justa:** mismas 30 celdas activas y mismas máscaras congeladas para todos

**Recorrido:** tolerancia a 2 pts → bootstrap pareado → métricas clínicas → conclusiones y límites

---

## El salto multivariado suma ~4 ítems; Fase 2 tolera 22,7 en MCAR y 19,5 en abandono

![w:750](../../figures/31_curva_tolerancia_2pts.png)

En `test`: **MCAR** cruza 2 pts en **18,3** (Prorrateo), **22,4** (`LightGBM`), **22,6** (`MLP`) y **22,7** (TF Fase 2); **abandono `Q#I`**: **16,4 → 19,0 → 19,3 → 19,5**.

---

## Fase 2 gana a Prorrateo (12/12), LightGBM (12/12) y rompe el empate con MLP (9/12)

![w:960](../../figures/32_bootstrap_pareado_escenarios.png)

Bootstrap pareado en `test` (IC 95 %, Holm): **−1,047** vs Prorrateo, **−0,073** vs `LightGBM` (hasta **−0,474** en `block_dep_100`) y **−0,017** vs `MLP`.

---

## Menor cambio de categoría clínica y mayor discriminación en los 10 modelos

![w:960](../../figures/33_metricas_clinicas_severidad.png)

En `test`: cambio de categoría baja de **33,6 %** (Prorrateo) a **27,1 %** (`LightGBM`), **26,6 %** (`MLP` / TF F1) y **26,5 %** (TF Fase 2); Macro-F1 **0,680**; PR-AUC **0,967**.

---

<!-- _class: texto -->

## Conclusiones definitivas, atención y límites clínicos

- **Respuesta final (`test`):** el mayor salto es multivariado (`LightGBM` −0,97 pts vs Prorrateo); `MLP` (`2,387`) empata a TF Fase 1 (`2,384`); **TF Fase 2 (`2,371`)** lidera en abandono severo y bloques
- **Generalización limpia:** `val` (`2,370`) y `test` (`2,371`) coinciden al milésimo sin sobreajuste
- **Atención (5 semillas, Capa 1):** 62,4 % a ítems observados y 2,8×–4,9× a la propia subescala (**no implica causalidad clínica**)
- **Límite clínico:** Fase 2 reduce la compresión en *Extremely Severe* (`−3,9` vs `−4,4` de `LightGBM` sin subescala), pero el sesgo persiste

---

<!-- _class: separador -->

# Diapositivas de respaldo

Solo se muestran si hay preguntas.

---

## Respaldo: mapas de atención promedio en 5 semillas (`mcar_40`, `test`)

![w:980](../../figures/36_atencion_5semillas_capas.png)

En Capa 1 agrupa las tres subescalas sin etiquetas previas; en Capa 3 la atención se vuelve global. **Mayor atención no prueba causalidad.**

---

## Respaldo: subgrupos demográficos y sesgo por severidad real (`test`)

![w:960](../../figures/35_subgrupos_y_sesgo_clinico.png)

Mejora uniforme frente a Prorrateo y `LightGBM` en país, género y edad; Fase 2 reduce la compresión extrema frente a `LightGBM` (`−3,9` vs `−4,4`).

---

## Respaldo: reconstrucción ítem a ítem en celdas ocultas (`test`)

![w:980](../../figures/34_metricas_mecanisticas_qwk.png)

QWK de **0,66–0,68** en omisión parcial y **0,59** en subescala completa (`LightGBM` **0,57**, prorrateo **0,10**).

---

<!-- _class: texto -->

## Respaldo: garantías del evaluador único (`src/evaluate.py`)

- **Evaluación única en `test`:** bloqueado por defecto (`allow_test=False`) y ejecutado una sola vez tras congelar Partes 1–4 en `val`
- **30 celdas activas:** excluye las 6 celdas triviales de `block_*_100` para los 12 modelos
- **Regla única clínica:** usa `classify_predicted_scores` (`np.rint` en `[0, 42]`)
- **Verificación automática:** 9 pruebas en `tests/verify_integrante5.py` y huellas SHA-256 intactas
