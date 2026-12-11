# Guía de Integración — Entregable de Integrante 1 (Datos, EDA y Motor de Enmascaramiento)

Este documento define el **contrato compartido** de datos, particiones congeladas y máscaras para que **Integrantes 2, 3, 4 y 5** trabajen en paralelo sobre exactamente los mismos datos y evaluaciones, sin fuga de información.

---

## 1. Artefactos Congelados (ya generados con `SEED = 42`)

* `data/processed/dass42_splits.npz` — Matrices NumPy limpias para `train` (`24,176`), `val` (`5,183`) y `test` (`5,178`).
* `data/processed/train.csv`, `val.csv`, `test.csv` — Los mismos splits en CSV listos para `pandas` / `scikit-learn` / `LightGBM` / `XGBoost`.
* `data/processed/eval_masks.npz` — **12 máscaras de evaluación congeladas** para `val` y `test`.
* `data/processed/eval_masks_curve.npz` — **Rejilla densa complementaria (18 escenarios, 4 a 36 ítems ocultos)** para la curva exacta de tolerancia frente al umbral de 2 puntos (archivo aparte; no altera las huellas de `eval_masks.npz`).
* `data/processed/dataset_metadata.json` — Auditoría completa de limpieza, estadísticos calculados **solo sobre `train`**, nombres de columnas y balance por split.
* `figures/01_...` a `figures/06_...` — 6 figuras de EDA, limpieza, correlaciones, sesgos y máscaras listas para la exposición.
* `notebooks/01_integrante1_eda_limpieza_y_mascaramiento.ipynb` — Cuaderno reproducible de principio a fin.

---

## 2. Convención Única de Máscaras (¡Leer antes de programar!)

En todo el proyecto:
* `mask[i, j] == True` (`1`) → el ítem `j` del participante `i` está **OCULTO / ENMASCARADO** (el modelo **no** debe verlo; en Tarea 1 la pérdida y métricas se calculan **solo aquí**).
* `mask[i, j] == False` (`0`) → el ítem `j` está **OBSERVADO / VISIBLE**.

### Los 12 escenarios congelados en `eval_masks.npz`
| Familia | Escenarios | % oculto (ítems/42) | Qué evalúa |
|---|---|---|---|
| **MCAR** | `mcar_20`, `mcar_40`, `mcar_60`, `mcar_75` | 19.1% (8), 40.5% (17), 59.5% (25), 76.2% (32) | Omisión aleatoria uniforme por persona |
| **Abandono real (`Q#I`)** | `dropout_k30`, `dropout_k20`, `dropout_k14`, `dropout_k10` | 28.6% (12), 52.4% (22), 66.7% (28), 76.2% (32) | Usuario abandona tras responder las primeras $k$ preguntas reales vistas |
| **Bloques / Subescala** | `block_dep_100`, `block_anx_100`, `block_str_100`, `block_mixed_70` | 33.3% (14), 33.3% (14), 33.3% (14), 42.9% (18) | Transferencia entre constructos cuando falta una subescala completa o parcial |

---

## 3. Cómo cargar datos y máscaras en 4 líneas de código

### Para Integrante 2 (Prorrateo clínico + ML clásico: Ridge / LightGBM)
```python
import numpy as np
from src import (
    load_processed_splits,
    load_eval_masks,
    apply_mask_to_qa,
    prorate_subscale_scores,
    reconstruct_subscale_scores,
)

tr = load_processed_splits("train")
va = load_processed_splits("val")
val_masks = load_eval_masks("val")

# 1) Baseline clínico oficial de prorrateo (promedio observado x 14; media de train si m=0)
tr_means = tr["y_scores"].mean(axis=0)
pred_prorrateo = prorate_subscale_scores(va["qa"], val_masks["mcar_40"], tr_means)
mae_prorrateo = np.abs(pred_prorrateo - va["y_scores"]).mean(axis=0)  # comparar contra 2.0 pts

# 2) Aplicar máscara MCAR 40% poniendo NaN en los ítems ocultos (para imputadores/LightGBM)
X_val_qa_masked = apply_mask_to_qa(va["qa"], val_masks["mcar_40"], fill_value=np.nan)
# Una vez tu modelo predice qa_pred_expected (N_val, 42), ensambla el puntaje total así:
# y_hat_scores = reconstruct_subscale_scores(va["qa"], qa_pred_expected, val_masks["mcar_40"])
```
*(Regla clave para TODOS los modelos: usar `reconstruct_subscale_scores(qa_true, qa_pred_expected, mask)` para conservar los ítems observados exactos y sumar la predicción esperada solo en los ocultos, evaluando el MAE respecto al umbral clínico de **2 puntos**).*

### Para Integrantes 3 y 4 (PyTorch: Tabular Transformer y MLP con máscara)
```python
import numpy as np
from src import load_processed_splits, load_eval_masks, sample_training_masks, apply_mask_to_qa

tr = load_processed_splits("train")
rng = np.random.default_rng(42)

# En cada paso/época de entrenamiento: generar máscaras dinámicas (MCAR + abandono + bloque)
batch_qa = tr["qa"][:256]      # int8 en {0, 1, 2, 3}
batch_qi = tr["qi"][:256]      # orden real 1..42 para simular abandono también en train
mask = sample_training_masks(len(batch_qa), rng=rng, qi_batch=batch_qi)

# Reemplazar ítems ocultos por el ID de token [MASK] = 4 (vocabulario 0,1,2,3 + 4=[MASK])
tokens_in = apply_mask_to_qa(batch_qa, mask, fill_value=4)
# Fase 1 (Masked Survey Modeling): calcular CrossEntropy SOLO donde mask == True contra batch_qa
```

### Para Integrante 5 (Evaluación única en `test` y subgrupos)
```python
from src import load_processed_splits, load_eval_masks

te = load_processed_splits("test")
test_masks = load_eval_masks("test")
# Metadatos disponibles para análisis de sesgos/subgrupos (NO usados como features):
countries = te["country"]
ages = te["demo_num"][:, 0]
genders = te["demo_cat"][:, 0]
```

---

## 4. Reglas anti-fuga y decisiones de contrato cerradas

1. **No tocar `test` para elegir hiperparámetros ni época de parada:** usar exclusivamente `val` y `load_eval_masks("val")` (o `load_curve_masks("val")` para la curva densa).
2. **Ajustar imputadores y escaladores solo con `train`:** el archivo `dataset_metadata.json` incluye referencia de medias/modas/medianas calculadas solo sobre `train`.
3. **Posición `Q#I` fuera del modelo base:** `Q1I..Q42I`, `Q1E..Q42E` y `meta_*` **no** entran al modelo base (solo se admiten en variantes explícitamente declaradas, como la variante `pos1` de Integrante 3). El escenario `dropout_k*` conserva su nombre porque corta la encuesta exactamente en el orden real en que el usuario vio las preguntas.
4. **Regla única de redondeo para severidad y riesgo alto:** al evaluar categorías clínicas o % de cambio de categoría a partir de puntajes continuos $\hat{S}_c$, todos los modelos deben usar `classify_predicted_scores(scores)` (que aplica `round_predicted_scores`: `np.rint` acotado a `[0, 42]` antes de los cortes oficiales DASS-42).
5. **Tratamiento de respuestas constantes (*straight-liners*):** tras los filtros de calidad (`VCL6=VCL9=VCL12=0`, `age ∈ [13, 90]`, `testelapse >= 42 s`), sobreviven **161 filas (0.47%)** con las 42 respuestas idénticas (`77` todo `0` = totalmente sano, `74` todo `3` = extremo severo, `5` todo `1`, `5` todo `2`). Se conservan deliberadamente porque aprobaron los controles de lectura y tiempo, y recortar los extremos `0` y `3` introduciría sesgo artificial en la cola clínica.
6. **Separación de columnas en los CSV (`train.csv`, `val.csv`, `test.csv`):** los CSV congelados no se alteran para preservar trazabilidad; quienes los carguen con `pandas` deben separar explícitamente:
   * **Entradas permitidas del modelo base (59):** `Q1A..Q42A` (aplicando la máscara!), `TIPI1..TIPI10`, `age`, `familysize`, `gender`, `education`, `urban`, `engnat`, `married`.
   * **Objetivos (solo evaluación/supervisión, 9):** `y_score_depression`, `y_score_anxiety`, `y_score_stress`, `y_sev_*`, `y_high_risk_*`.
   * **Metadatos y orden (prohibidos como entrada del modelo base, 45):** `orig_row_id`, `meta_country`, `meta_testelapse`, `Q1I..Q42I`.

---

## 5. Cómo verificar y usar la rejilla densa
```bash
python3 tests/verify_integrante1.py
```
Para cargar la rejilla densa (9 niveles MCAR `curve_mcar_m04..m36` + 9 niveles de abandono real `curve_dropout_k38..k06`):
```python
from src import load_curve_masks, classify_predicted_scores

curve_val = load_curve_masks("val")     # 18 máscaras booleanas (True = oculto)
# sev_hat, hr_hat = classify_predicted_scores(y_hat_scores)
```
*(No regenerar `data/processed/dass42_splits.npz`, `eval_masks.npz` ni `dataset_metadata.json`, pues sus huellas SHA-256 ya están registradas en todas las corridas de `runs/`.)*
