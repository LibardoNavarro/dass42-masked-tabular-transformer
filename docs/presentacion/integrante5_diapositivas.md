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
  section.tabla table { font-size: 17px; width: 100%; }
  section.tabla th, section.tabla td { padding: 5px 9px; }
  section.tabla p { font-size: 18px; margin-top: 0.5em; }
  li { margin-bottom: 0.15em; }
---

<!-- Versión completa de las diapositivas de la parte 5 — CIERRE FINAL EN TEST (7 diapositivas principales y 3 de respaldo, unos 7 minutos).
     La versión corta está en integrante5_diapositivas_corta.md. El texto que se dice está en integrante5_guion.md.
     Todas las cifras provienen de notebooks/05_integrante5_evaluacion_e_interpretacion.ipynb y runs/eval/test_summary.json (evaluación única en test, n=5 178). -->

<!-- _class: portada -->

# Evaluación final en prueba, atención e interpretación

**Proyecto DASS-42 — Parte 5: veredicto definitivo y cierre metodológico**

**Pregunta:** ¿cuántas preguntas tolera cada familia antes de superar 2 puntos de MAE, son reales las diferencias entre LightGBM, MLP y Transformer, y qué muestra la atención?

- **Entrada:** los 12 modelos congelados en `val` de Partes 1, 2, 3 y 4 (sin reentrenar)
- **Salida:** evaluación única en `test` ($n = 5\,178$), curva de tolerancia, IC 95 % y mapas de atención
- **Regla justa:** exactamente las mismas 30 celdas activas y las mismas máscaras congeladas

**Recorrido:** tolerancia a 2 pts → bootstrap pareado → métricas clínicas → subgrupos y atención → conclusiones

---

## El salto multivariado suma ~4 ítems; Fase 2 tolera hasta 22,7 en MCAR y 19,5 en abandono

![w:750](../../figures/31_curva_tolerancia_2pts.png)

En `test` (`eval_masks_curve.npz`): **MCAR** cruza 2 pts en **18,3** (Prorrateo), **22,4** (`LightGBM`), **22,6** (`MLP`) y **22,7** (TF Fase 2); **abandono `Q#I`**: **16,4 → 19,0 → 19,3 → 19,5**.

---

## Fase 2 gana a Prorrateo (12/12), LightGBM (12/12) y rompe el empate frente al MLP (9/12)

![w:960](../../figures/32_bootstrap_pareado_escenarios.png)

Bootstrap pareado en `test` (IC 95 %, Holm): **−1,047** vs Prorrateo, **−0,073** vs `LightGBM` (hasta **−0,474** en `block_dep_100`) y **−0,017** vs `MLP` (9/12 parciales).

---

## Menor cambio de categoría clínica y mayor discriminación en los 10 modelos competitivos

![w:960](../../figures/33_metricas_clinicas_severidad.png)

En `test` (30 celdas): cambio de categoría baja de **33,6 %** (Prorrateo) a **27,1 %** (`LightGBM`), **26,6 %** (`MLP` / TF F1) y **26,5 %** (TF Fase 2); Macro-F1 **0,680**; PR-AUC **0,967**.

---

## Equidad uniforme por subgrupos; Fase 2 mitiga parcialmente la compresión extrema

![w:960](../../figures/35_subgrupos_y_sesgo_clinico.png)

Mejora estable en país, género y edad (`test`). Sin subescala, Fase 2 reduce la compresión frente a `LightGBM` (*Normal* `+2,5` vs `+3,7`; *Extremely Severe* `−3,9` vs `−4,4`), pero el límite persiste.

---

## La atención en Capa 1 agrupa las subescalas y consulta ítems observados

![w:980](../../figures/36_atencion_5semillas_capas.png)

En 5 semillas (`mcar_40`, `test`), los ítems ocultos dedican **62,4 %** del peso a ítems DASS observados y **2,8× a 4,9×** a su propia subescala. **Mayor atención no prueba causalidad clínica.**

---

<!-- _class: texto -->

## Conclusiones definitivas y límites honestos del proyecto

- **Respuesta cuantitativa (`test`, $n = 5\,178$):** antes de superar 2 pts de MAE pueden faltar hasta **22,7 ítems** en MCAR y **19,5** en abandono real `Q#I` (vs **18,3** y **16,4** con prorrateo)
- **Jerarquía real:** el gran salto es univariado → multivariado (**−0,97 pts** con `LightGBM`); `MLP` (`2,387`) empata a TF Fase 1 (`2,384`); **TF Fase 2 (`2,371`)** lidera con ventaja concentrada en abandono severo y bloques completos
- **Generalización limpia:** los MAE de `val` (`2,370`) y `test` (`2,371`) coinciden al milésimo sin sobreajuste
- **Límites clínicos:** compresión en *Extremely Severe* (`−3,9` pts sin subescala), sesgo muestral (57 % Malasia) y falta de ablación sin preentrenamiento (pendiente futura)

---

<!-- _class: separador -->

# Diapositivas de respaldo

Solo se muestran si hay preguntas.

---

## Respaldo: reconstrucción ítem a ítem en celdas ocultas (`test`)

![w:980](../../figures/34_metricas_mecanisticas_qwk.png)

Transformer Fase 2 logra QWK de **0,66–0,68** en omisión parcial y **0,59** en subescala completa (`LightGBM` **0,57**, prorrateo **0,10**).

---

<!-- _class: tabla -->

## Respaldo: tabla definitiva de los 12 modelos en `test` ($n = 5\,178$)

| Modelo | MAE-30 (`val` / `test`) | ≤ 2 pts | Cambio cat. | Macro-F1 | PR-AUC |
|---|---:|---:|---:|---:|---:|
| Moda / Mediana (P2) | 6,141 / 6,132 · 5,411 / 5,426 | 31,8 % / 32,7 % | 56,7 % / 54,5 % | 0,361 / 0,384 | 0,880 / 0,894 |
| Prorrateo (subescala / global) | 3,406 / 3,418 · 3,205 / 3,177 | 52,1 % / 48,8 % | 33,6 % / 32,3 % | 0,587 / 0,616 | 0,900 / 0,949 |
| KNN k=30 / MICE (P2) | 2,563 / 2,557 · 2,531 / 2,530 | 55,2 % / 55,5 % | 28,1 % / 27,8 % | 0,664 / 0,667 | 0,961 / 0,963 |
| MICE + Ridge / LightGBM (P2) | 2,466 / 2,465 · 2,444 / 2,444 | 56,2 % / 56,7 % | 27,3 % / 27,1 % | 0,672 / 0,675 | 0,965 / 0,965 |
| TF Fase 1 solo-DASS (3 sem.) | 2,487 / 2,485 | 56,4 % | 27,4 % | 0,672 | 0,963 |
| MLP con máscara (5 sem., P4) | 2,391 / 2,387 | 57,4 % | 26,6 % | 0,679 | 0,967 |
| TF Fase 1 (5 sem., P3) | 2,384 / 2,384 | 57,7 % | 26,6 % | 0,679 | 0,967 |
| **TF Fase 2 (3 sem., P4)** | **2,370 / 2,371** | **58,1 %** | **26,5 %** | **0,680** | **0,967** |

Fuente: `notebooks/05_integrante5_evaluacion_e_interpretacion.ipynb` (`val_summary.json` y `test_summary.json`).

---

<!-- _class: texto -->

## Respaldo: garantías del evaluador único (`src/evaluate.py`)

- **Cierre anti-fuga:** `test` permaneció bloqueado (`allow_test=False`) durante todo el desarrollo y se corrió una sola vez tras congelar Partes 1–4 en `val`
- **30 celdas activas:** excluye las 6 celdas triviales de `block_*_100` para los 12 modelos
- **Regla única clínica:** usa `classify_predicted_scores` (`np.rint` en `[0, 42]`)
- **Verificación automática:** 9 pruebas en `tests/verify_integrante5.py` y huellas SHA-256 intactas
