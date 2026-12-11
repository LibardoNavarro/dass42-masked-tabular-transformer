# Entregable de Integrante 5: Evaluación Estadística, Atención y Exposición

Este documento define el contrato del **evaluador único** del proyecto (Parte 5) y recoge los resultados preliminares de verificación en `val`. **El conjunto `test` permanece bloqueado** hasta que las Partes 2 (ML clásico) y 4 (MLP, Fase 2 y ablación) congelen sus modelos finales en `val`.

---

## 1. Qué contiene

| Archivo | Contenido |
|---|---|
| `src/evaluate.py` | Evaluador unificado (`run_full_evaluation`), bootstrap pareado (`paired_bootstrap_diff`), Holm-Bonferroni (`holm_bonferroni`), curva densa (`evaluate_tolerance_curve`), subgrupos (`evaluate_subgroups`) y atención en 5 semillas (`analyze_attention_5seeds`) |
| `src/eval_plots.py` | Generación de las figuras `29` a `34` a partir de `runs/eval/` (sin entrenar ni tocar `test`) |
| `runs/eval/val_summary.json` | Métricas completas de validación (30 celdas activas, bootstrap, curva de tolerancia, subgrupos y atención) |
| `runs/eval/attention_val.npz` | Mapas de atención promedio y desviación (5 semillas, 3 capas, `mcar_40` y `block_dep_100`) |
| `figures/29_…` a `figures/34_…` | Curva de tolerancia (2 pts), bootstrap pareado con Holm-Bonferroni, métricas clínicas, QWK/mecanísticas, subgrupos/sesgo y mapas de atención |
| `notebooks/05_integrante5_evaluacion_e_interpretacion.ipynb` | Cuaderno de evaluación e interpretación (lee `runs/eval/`, no entrena, no usa `test`) |
| `docs/presentacion/integrante5_diapositivas.md` y `_guion.md` | Versión completa de las diapositivas y guion de la Parte 5 (con versión corta `_corta.md` / `_guion_corto.md`) |
| `tests/verify_integrante5.py` | Batería de 8 pruebas automáticas (bloqueo de `test`, 30 celdas activas, bootstrap pareado, Holm-Bonferroni, QWK, atención y huellas SHA-256) |

---

## 2. Cómo registrar modelos de Partes 2 y 4 en el evaluador único

Cualquier modelo (Ridge, LightGBM, MLP con máscara, Transformer Fase 2 o Transformer sin preentrenamiento) que guarde sus predicciones en el formato común definido en `README_INTEGRANTE_3.md` (`preds_val.npz` y, en el cierre, `preds_test.npz`, con una matriz `(N, 42)` por escenario en `[0, 3]` más `orig_row_id`) se incorpora añadiendo una entrada a `DEFAULT_MODEL_REGISTRY` en `src/evaluate.py`:

```python
"lightgbm": {
    "label": "LightGBM (imputación por ítem)",
    "kind": "npz_runs",
    "run_dirs": ["runs/baselines/lightgbm_seed42"],
},
"transformer_f2": {
    "label": "Transformer Fase 2 (5 semillas)",
    "kind": "npz_runs",
    "run_dirs": [f"runs/finetune/tf_f2_seed{s}" for s in (42, 43, 44, 45, 46)],
},
```

Si `run_dirs` contiene varias semillas, el evaluador informa automáticamente **media ± desviación entre semillas** y el desempeño del **comité** (promedio de `E[q]` entre semillas antes de `reconstruct_subscale_scores`).

---

## 3. Reglas estadísticas y métricas del evaluador único

1. **Solo 30 celdas activas:** se excluyen las 6 combinaciones de `block_*_100` donde la subescala no tiene ítems ocultos (error 0 por construcción).
2. **Umbral clínico de 2,0 puntos y curva de tolerancia:** sobre `eval_masks_curve.npz` (4 a 36 ítems ocultos en pasos de 4, MCAR y abandono real `Q#I`) se mide el número máximo de ítems ocultos antes de superar 2,0 puntos de MAE.
3. **Métricas co-primarias clínicas:** `% cambio de categoría clínica` usando la regla única `classify_predicted_scores` (`np.rint` en `[0, 42]`), `Macro-F1` de severidad (5 clases) y `PR-AUC` de riesgo clínico alto (`y_high_risk`).
4. **Rigor estadístico:** bootstrap pareado por participante (1 000 réplicas, `SEED = 42`, IC 95 %) + corrección por comparaciones múltiples **Holm-Bonferroni** ($\alpha = 0{,}05$) sobre los 12 escenarios.
5. **Interpretación responsable de atención:** los mapas de atención reflejan peso en el cómputo de la red, **no causalidad clínica**.

---

## 4. Resultados preliminares en `val` (Fase A: Prorrateo vs Transformer Fase 1)

*Todas las cifras provienen de `runs/eval/val_summary.json` (`val`, $n = 5\,183$). `test` no se ha usado.*

| Modelo | MAE-30 (comité / semillas) | ≤ 2 pts | Cambio categoría | Macro-F1 sev. | PR-AUC riesgo alto |
|---|---|---:|---:|---:|---:|
| Prorrateo (subescala) | 3,406 | 52,3 % | 33,4 % | 0,591 | 0,898 |
| Prorrateo (global) | 3,205 | 48,6 % | 32,6 % | 0,616 | 0,948 |
| Transformer Fase 1 solo-DASS (3 sem.) | 2,487 (2,496 ± 0,003) | 56,4 % | 27,5 % | 0,674 | 0,960 |
| **Transformer Fase 1 (5 sem.)** | **2,384** (2,399 ± 0,007) | **57,7 %** | **26,6 %** | **0,683** | **0,964** |

* **Bootstrap pareado global (30 celdas, IC 95 %):** el comité de 5 semillas reduce el MAE en **−1,022** `[−1,043, −1,003]` frente al prorrateo por subescala y en **−0,821** `[−0,854, −0,789]` frente al prorrateo global, y reduce el cambio de categoría clínica en **−6,85 puntos porcentuales** (`[−7,11, −6,57]`). La mejora es significativa tras Holm-Bonferroni ($\alpha = 0{,}05$) en **12/12 escenarios**.
* **Curva de tolerancia al umbral de 2,0 puntos (`eval_masks_curve.npz`, `val`):**
  * **MCAR:** el prorrateo por subescala cruza los 2 puntos a las **18,2** preguntas ocultas en promedio (Ansiedad 16,4 · Estrés 18,2 · Depresión 20,0); el comité Transformer aguanta hasta **22,6** preguntas (**+4,4 ítems extra**, superando la mitad del cuestionario).
  * **Abandono real (`Q#I`):** el prorrateo cruza a las **16,4** preguntas ocultas; el comité Transformer aguanta hasta **19,3** (**+2,9 ítems extra**).

---

## 5. Cómo ejecutar la evaluación única final en `test` (solo al cierre del proyecto)

Una vez integradas las Partes 2 y 4 en `main` y congelados los modelos finales elegidos en `val`:

```bash
# 1) Exportar predicciones en test de los modelos congelados (exige allow_test=True)
# 2) Correr el evaluador único sobre test una sola vez:
python3 -m src.evaluate --split test --allow-test
```

Verificación actual (solo `val`, sin tocar `test`):

```bash
python3 tests/verify_integrante1.py
python3 tests/verify_integrante3.py
python3 tests/verify_integrante5.py
```
