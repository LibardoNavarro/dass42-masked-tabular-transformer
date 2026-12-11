# Entregable de Integrante 5: Evaluación Estadística, Atención y Exposición

Este documento define el contrato del **evaluador único** del proyecto (Parte 5) y recoge los resultados unificados en `val` integrando **Parte 1** (particiones y máscaras congeladas), **Parte 2** (líneas base clásicas: Moda, Mediana, Prorrateo, KNN, MICE, Ridge y LightGBM) y **Parte 3** (Tabular Transformer Fase 1). **El conjunto `test` permanece bloqueado** (`allow_test=False`) hasta que la **Parte 4** (MLP con máscara, ajuste fino Fase 2 y ablación) congele sus modelos finales en `val`.

---

## 1. Qué contiene

| Archivo | Contenido |
|---|---|
| `src/evaluate.py` | Evaluador unificado (`run_full_evaluation`), bootstrap pareado (`paired_bootstrap_diff`), Holm-Bonferroni (`holm_bonferroni`), curva densa (`evaluate_tolerance_curve`), subgrupos (`evaluate_subgroups`) y atención en 5 semillas (`analyze_attention_5seeds`) |
| `src/eval_plots.py` | Generación de las figuras `31` a `36` a partir de `runs/eval/` (sin entrenar ni tocar `test`) |
| `runs/eval/val_summary.json` | Métricas completas de validación sobre los 10 modelos registrados (30 celdas activas, bootstrap pareado, curva de tolerancia, subgrupos y atención) |
| `runs/eval/attention_val.npz` | Mapas de atención promedio y desviación (5 semillas, 3 capas, `mcar_40` y `block_dep_100`) |
| `figures/31_…` a `figures/36_…` | Curva de tolerancia (2 pts), bootstrap pareado con Holm-Bonferroni, métricas clínicas, QWK/mecanísticas, subgrupos/sesgo y mapas de atención (numeración coordinada tras `29_degradacion.png` y `30_tolerancia.png` de Parte 2) |
| `notebooks/05_integrante5_evaluacion_e_interpretacion.ipynb` | Cuaderno de evaluación e interpretación (lee `runs/eval/`, no entrena, no usa `test`) |
| `docs/presentacion/integrante5_diapositivas.md` y `_guion.md` | Versión completa de las diapositivas y guion de la Parte 5 (con versión corta `_corta.md` / `_guion_corto.md`) |
| `tests/verify_integrante5.py` | Batería de 9 pruebas automáticas (bloqueo de `test`, 30 celdas activas, integración de Parte 2, bootstrap pareado, Holm-Bonferroni, QWK, atención, figuras `31`–`36` y huellas SHA-256) |

---

## 2. Cómo registrar modelos en el evaluador único

El evaluador ya integra de forma declarativa en `DEFAULT_MODEL_REGISTRY` (`src/evaluate.py`):
- Los dos prorrateos (por subescala y global),
- Los 6 modelos clásicos de Parte 2 vía `src/baselines_clasicos.py` (`src/models/baselines_clasicos.joblib`, sin reentrenar),
- El Tabular Transformer Fase 1 (comité de 5 semillas y ablación solo-DASS de 3 semillas) en el formato común `.npz` (`README_INTEGRANTE_3.md`).

Cuando **Parte 4** congele sus corridas en `val` (`MLP con máscara`, `Transformer Fase 2` y `Transformer sin preentrenamiento`), basta añadir sus entradas `npz_runs` a `DEFAULT_MODEL_REGISTRY`:

```python
"mlp_mascara": {
    "label": "MLP con máscara (5 semillas)",
    "kind": "npz_runs",
    "run_dirs": [f"runs/mlp/mlp_seed{s}" for s in (42, 43, 44, 45, 46)],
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

1. **Solo 30 celdas activas:** se excluyen las 6 combinaciones de `block_*_100` donde la subescala no tiene ítems ocultos (error 0 por construcción). Todos los modelos —incluyendo los 6 de Parte 2— se reevalúan bajo exactamente esta misma regla.
2. **Umbral clínico de 2,0 puntos y curva de tolerancia:** sobre `eval_masks_curve.npz` (4 a 36 ítems ocultos en pasos de 4, MCAR y abandono real `Q#I`) se mide el número máximo de ítems ocultos antes de superar 2,0 puntos de MAE por subescala, en promedio y en la peor subescala.
3. **Métricas co-primarias clínicas:** `% cambio de categoría clínica` usando la regla única `classify_predicted_scores` (`np.rint` en `[0, 42]`), `Macro-F1` de severidad (5 clases) y `PR-AUC` de riesgo clínico alto (`y_high_risk`). Para métricas por ítem (QWK y Macro-F1) se aplica de forma uniforme `np.clip(np.rint(qa_pred), 0, 3)` sobre celdas ocultas (`mask == True`).
4. **Rigor estadístico:** bootstrap pareado por participante (1 000 réplicas, `SEED = 42`, IC 95 %) + corrección por comparaciones múltiples **Holm-Bonferroni** ($\alpha = 0{,}05$) sobre los 12 escenarios.
5. **Interpretación responsable de atención:** los mapas de atención reflejan peso en el cómputo de la red, **no causalidad clínica**.

---

## 4. Resultados unificados en `val` (Partes 1, 2 y 3 integradas; Parte 4 pendiente)

*Todas las cifras provienen de `runs/eval/val_summary.json` (`val`, $n = 5\,183$). `test` no se ha usado.*

| Modelo | MAE-30 (comité / semillas) | ≤ 2 pts | Cambio categoría | Macro-F1 sev. | PR-AUC riesgo alto |
|---|---|---:|---:|---:|---:|
| Moda (Parte 2) | 6,141 | 31,4 % | 56,5 % | 0,365 | 0,877 |
| Mediana (Parte 2) | 5,411 | 33,1 % | 53,9 % | 0,390 | 0,891 |
| Prorrateo (subescala) | 3,406 | 52,3 % | 33,4 % | 0,591 | 0,898 |
| Prorrateo (global) | 3,205 | 48,6 % | 32,6 % | 0,616 | 0,948 |
| KNN k=30 (Parte 2) | 2,563 | 55,3 % | 28,2 % | 0,666 | 0,959 |
| MICE BayesianRidge (Parte 2) | 2,531 | 55,5 % | 27,9 % | 0,671 | 0,960 |
| Transformer Fase 1 solo-DASS (3 sem.) | 2,487 (2,496 ± 0,003) | 56,4 % | 27,5 % | 0,674 | 0,960 |
| MICE + Ridge (Parte 2) | 2,466 | 56,2 % | 27,3 % | 0,676 | 0,963 |
| MICE + LightGBM (Parte 2) | 2,444 | 56,8 % | 27,1 % | 0,679 | 0,963 |
| **Transformer Fase 1 (comité 5 sem.)** | **2,384** (2,399 ± 0,007) | **57,7 %** | **26,6 %** | **0,683** | **0,964** |

### Lectura honesta de las diferencias estadísticas (bootstrap pareado + Holm-Bonferroni)

* **El mayor salto proviene de pasar de métodos univariados a multivariados:** `MICE + LightGBM` reduce el MAE-30 en **−0,962 puntos** (`[−0,982, −0,943]`, Holm 12/12) y el cambio de categoría en **−6,35 pp** (`33,4 % → 27,1 %`) frente al prorrateo por subescala.
* **Transformer Fase 1 frente a MICE + LightGBM (mejor baseline clásico):** el comité de 5 semillas añade una mejora **estadísticamente real en 12/12 escenarios tras Holm-Bonferroni**, pero **modesta en magnitud global**: **−0,060 puntos** (`[−0,066, −0,053]`, −2,4 %) y **−0,50 pp** de cambio de categoría (`[−0,63, −0,37]`, significativo en 5/12 escenarios).
  * En omisión aleatoria leve (`mcar_20`, `mcar_40`, `block_mixed_70`), LightGBM y Transformer son prácticamente equivalentes en la práctica (`−0,018` a `−0,020` pts).
  * La ventaja del Transformer se concentra en **omisión estructural severa**: `dropout_k10` (`−0,124` pts; `−1,14 pp`), `block_anx_100` (`−0,118` pts) y sobre todo `block_dep_100` (`−0,324` pts; **`−2,76 pp`** de cambio de categoría).
* **Comparación justa solo-DASS (sin TIPI ni demografía):** `Transformer solo-DASS` (`2,487`) supera a `MICE` (`2,531`) en **−0,043 pts** (`[−0,049, −0,038]`, Holm 8/12) y a `KNN` (`2,563`).
* **Curva de tolerancia al umbral de 2,0 puntos (`eval_masks_curve.npz`, `val`):**
  * **MCAR (promedio / peor subescala):** Prorrateo subescala **18,2 / 16,4** → MICE **21,7 / 21,0** → Ridge **22,1 / 21,2** → LightGBM **22,3 / 21,5** → **Transformer comité 22,6 / 21,6** (+4,4 ítems sobre Prorrateo; +0,3 sobre LightGBM).
  * **Abandono real `Q#I` (promedio / peor subescala):** Prorrateo subescala **16,4 / 15,2** → MICE **18,3 / 17,8** → Ridge **18,6 / 18,0** → LightGBM **18,8 / 18,3** → **Transformer comité 19,3 / 18,6** (+2,9 ítems sobre Prorrateo; +0,5 sobre LightGBM).
* **Compresión hacia el centro en extremos clínicos:** es un límite compartido por ambos paradigmas cuando falta una subescala completa (*Extremely Severe*: `−4,24` pts en Transformer vs `−4,57` en LightGBM; *Normal*: `+3,33` vs `+3,84`).

---

## 5. Cómo ejecutar la evaluación única final en `test` (solo al cierre del proyecto)

Una vez integrada la **Parte 4** en `main` y congelados los modelos finales elegidos en `val`:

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
