# Integrante 2 — Baselines clásicos

## Objetivo

Reconstruir ítems faltantes y estimar los puntajes DASS-42 mediante siete métodos: prorrateo, moda, mediana, KNN, IterativeImputer con Bayesian Ridge (MICE determinista), MICE + Ridge y MICE + LightGBM.

## Archivos

- `notebooks/02_integrante2_baselines_clasicos.ipynb`: desarrollo experimental (o su versión actualizada).
- `models/baselines_clasicos.joblib`: modelos, preprocesadores, configuraciones, versiones y métricas de validación.
- `src/baselines_clasicos.py`: inferencia sin reentrenamiento.
- `figures/integrante2_degradacion.png` y `figures/integrante2_tolerancia.png`: gráficas de validación.

## Integración con el integrante 5

Ejecutar desde la raíz del repositorio, con versiones compatibles con las registradas durante el entrenamiento. Comprobar primero la integración en validación; cambiar `split_name` a `"test"` solamente tras congelar todos los modelos e hiperparámetros.

```python
import numpy as np
from src import load_processed_splits, load_eval_masks, apply_mask_to_qa
from src.baselines_clasicos import load_baselines, predict_baselines

bundle = load_baselines()
print(bundle["metadata"]["libraries"])

split_name = "val"
split = load_processed_splits(split_name)
masks = load_eval_masks(split_name)

predictions = {}
for scenario, mask in masks.items():
    qa_masked = apply_mask_to_qa(split["qa"], mask, fill_value=np.nan)
    predictions[scenario] = predict_baselines(
        bundle=bundle, qa_masked=qa_masked, mask=mask, aux=split
    )
```

`predictions[escenario][modelo]["qa_pred"]` tiene forma `(N, 42)`; `predictions[escenario][modelo]["scores_pred"]` tiene forma `(N, 3)`. El prorrateo devuelve solamente `scores_pred`. Orden de subescalas: depresión, ansiedad y estrés. Las filas mantienen el orden de la partición congelada; `split["orig_row_id"]` identifica a los participantes. La máscara es booleana (`True` = oculto). Las respuestas observadas se conservan. Las métricas por ítem se calculan solo en posiciones ocultas; para Accuracy, Macro-F1 y QWK, discretizar las predicciones con `np.clip(np.floor(qa_pred + 0.5), 0, 3).astype(int)`; para MAE ordinal conservar los valores continuos. Los puntajes se evalúan como valores continuos.

Las métricas finales de validación están en `bundle["validation_metrics"]` (DataFrame) y los parámetros seleccionados en `bundle["selected_params"]`. No se requiere un CSV aparte. El integrante 5 debe generar sus propias predicciones de test y usar el mismo orden de filas y las mismas máscaras para comparaciones y bootstrap por participante. No ejecutar `.fit()` en test.

## Protocolo y limitaciones

Los ajustes se realizan en train, con selección por MAE promedio de las tres subescalas y doce escenarios en validación. Búsqueda limitada de hiperparámetros, con filtro inicial de 512 participantes y confirmación en validación completa. Los imputadores independientes usan ítems DASS; Ridge y LightGBM incorporan TIPI, demografía y máscara, conservando MICE original como preprocesador (sin ajuste out-of-fold). Se supone que las variables auxiliares están disponibles en los escenarios de abandono. MICE produce una imputación determinista. La referencia de 2 puntos de MAE es experimental, no diagnóstica. PR-AUC se calcula mediante integración trapezoidal de la curva precision-recall usando puntajes continuos como indicadores de ordenación, no probabilidades calibradas.

Cargar archivos joblib solamente de fuentes confiables. KNN conserva respuestas de entrenamiento: compartir el archivo de modelos por un canal privado autorizado si las condiciones del dataset no permiten su redistribución pública. Las versiones de dependencias se encuentran en `bundle["metadata"]["libraries"]`.
