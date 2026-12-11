# Entregable de Integrante 3: Tabular Transformer y preentrenamiento autosupervisado (Fase 1)

Este documento es el contrato de la parte 3 para los Integrantes 4 y 5. Sigue la misma estructura que `README_INTEGRANTE_1.md` y respeta todas sus reglas: mismos artefactos congelados, convención `True = oculto`, `[MASK] = 4`, puntaje ensamblado con `reconstruct_subscale_scores` y `test` sin tocar.

---

## 1. Qué contiene

| Archivo | Contenido |
|---|---|
| `src/features.py` | Entradas de los modelos neuronales a partir de `load_processed_splits`. Reutilizable por el MLP del Integrante 4 |
| `src/models/tabular_transformer.py` | `TransformerConfig`, `TabularTransformer`, `expected_items`, `assemble_scores`, `masked_reconstruction_loss` |
| `src/pretrain.py` | Entrenamiento de la Fase 1 con recuperación automática |
| `src/runs.py` | Identificador y huella de corrida, escritura atómica, cargar / reanudar / archivar |
| `src/run_queue.py` | Ejecuta en orden las corridas descritas en `experiments/queue/` |
| `src/predict.py` | Carga de modelos guardados, predicción, evaluación, exportación y mapas de atención |
| `src/pretrain_analysis.py` | Utilidades de análisis que leen `runs/`: matriz de MAE por semilla, escenario y subescala; medias por familia de escenarios; prorrateo global; porcentaje dentro del umbral de 2 puntos; resumen de atención por subescala |
| `src/pretrain_plots.py` | Curvas, tablas y figuras a partir de `runs/` (no entrena) |
| `tools/colab_sync.py` | Transferencia de código y corridas entre la máquina de control y un entorno de Colab (`push`, `pull`, `pull-live`) |
| `tests/verify_integrante3.py` | Pruebas automáticas (no-fuga, pérdida solo en ocultos, reanudación exacta, reutilización) |
| `runs/pretrain/<run_id>/` | Una carpeta por corrida con configuración, historial, checkpoints, métricas y predicciones |
| `runs/INDEX.md` | Tabla generada con todas las corridas |
| `notebooks/03_integrante3_transformer_preentrenamiento.ipynb` | Cuaderno académico de la Fase 1: resultados, interpretación y límites. No reentrena: lee `runs/` |
| `figures/07_…` a `figures/11_…` | Curvas de entrenamiento, MAE por escenario, dificultad por ítem y mapas de atención (primera y última capa) |
| `docs/GUION_EXPOSICION_INTEGRANTE_3.md` | Guion de la parte 3 de la exposición |
| `docs/COLAB_CONECTOR.md` | Cómo se ejecutaron los entrenamientos en Colab y sus límites |

Verificación:

```bash
python3 tests/verify_integrante1.py
python3 tests/verify_integrante3.py
```

---

## 2. El modelo

- **Fichas (tokens):** 42 ítems DASS + 10 ítems TIPI + 5 variables categóricas + 2 numéricas = 59. Cada ficha es la suma de un embedding de identidad (qué columna es) y un embedding de su valor.
- **Ítems ocultos:** entran con el valor `4 = [MASK]`. El valor real de una celda oculta nunca llega al modelo (hay una prueba automática que lo comprueba).
- **Faltantes reales** de TIPI y demografía: código `0` (categóricas y TIPI) o un vector de "faltante" (numéricas). Las numéricas se estandarizan con la media y desviación de `train` guardadas en `dataset_metadata.json`.
- **Sin codificación posicional:** las columnas de una tabla no tienen orden.
- **Codificador:** bloques Pre-Norm (normalización → atención → residual) con atención multi-cabeza escrita de forma explícita, para poder devolver los pesos de atención por capa y por cabeza.
- **Salida:** una capa lineal distinta por ítem, con 4 logits (respuestas 0..3). El valor esperado `E[q]` está en [0, 3].
- **Pérdida de la Fase 1:** entropía cruzada solo en las celdas ocultas. Las máscaras de entrenamiento salen de `sample_training_masks(..., qi_batch=...)` con sus valores por defecto, tal como indica el contrato del Integrante 1.
- **Criterio de parada:** entropía cruzada en celdas ocultas, promediada sobre los 12 escenarios congelados de `val`. Fijado antes de entrenar.

**Variantes declaradas** (no forman parte del modelo base; cada una es una corrida distinta con su propio identificador):

| Variante | Opción | Qué cambia |
|---|---|---|
| Solo-DASS | `use_aux=False` | El modelo solo ve los 42 ítems (misma información que el prorrateo) |
| Con posición | `use_position=True` | Añade la posición real de presentación (`Q#I`) de los ítems **observados**. Es el "experimento explícitamente declarado" que permite la regla 3 del contrato |
| Con bloques completos | `p_full_block=0.10` | En el 10 % de las filas de entrenamiento se oculta una subescala completa |
| Con término ordinal | `ordinal_lambda>0` | Añade `λ·|E[q] − q|` a la pérdida |

---

## 3. Cómo usarlo

### Cargar un modelo ya entrenado (no reentrena)
```python
from src.features import load_features
from src.masking import load_eval_masks
from src.predict import load_run_model, predict_expected_items
from src.data_pipeline import reconstruct_subscale_scores

modelo, info = load_run_model("runs/pretrain/d64_L3_H4_aux1_pos0_blk0_ord0_seed42")
val = load_features("val")
mask = load_eval_masks("val")["mcar_40"]

qa_pred_expected = predict_expected_items(modelo, val, mask)          # (N, 42) en [0, 3]
y_hat = reconstruct_subscale_scores(val["qa"], qa_pred_expected, mask)  # (N, 3) en [0, 42]
```

### Para el Integrante 4 (Fase 2: ajuste fino y ablación)
```python
import torch
from src.models import TabularTransformer, TransformerConfig, expected_items, assemble_scores
from src.predict import features_to_device, make_batch

ckpt = torch.load("runs/pretrain/<run_id>/checkpoints/best.pt", map_location="cpu", weights_only=True)
modelo = TabularTransformer(TransformerConfig(**ckpt["model_config"]))
modelo.load_state_dict(ckpt["model_state"])      # con preentrenamiento; omitir esta línea para la ablación

logits = modelo(lote)                             # (B, 42, 4)
esperado = expected_items(logits)                 # (B, 42), diferenciable
puntajes = assemble_scores(qa_real, esperado, mask)   # (B, 3), diferenciable: sirve para una pérdida de regresión
```
- El lote se arma con `make_batch(aux, idx, qa_in, dispositivo)`; ver el bucle de `src/pretrain.py`.
- `src/features.py` entrega las mismas entradas para el MLP, de modo que ambos modelos vean exactamente las mismas variables.
- **Presupuesto de la Fase 1** (para igualarlo en la ablación sin preentrenamiento): `runs/pretrain/<run_id>/val_metrics.json`, campo `budget` (épocas, pasos del optimizador, muestras vistas, segundos de entrenamiento y número de parámetros).
- Los cinco checkpoints de la configuración final (semillas distintas) se listan en `runs/INDEX.md`.

### Para el Integrante 5 (evaluación y atención)
```python
from src.predict import attention_map, export_predictions

mapa = attention_map(modelo, val, mask)   # (59, 59): promedio de cabezas de la última capa
# Las 42 primeras filas y columnas son los ítems DASS, en el orden Q1..Q42.

# Evaluación única final en test: exige la bandera explícita.
export_predictions("runs/pretrain/<run_id>", split="test", allow_test=True)
```
Mayor atención significa mayor peso en esa operación, no una prueba de importancia causal.

---

## 4. Formato común de predicciones (propuesta para todos los modelos)

Archivo `.npz` con:

| Clave | Forma | Contenido |
|---|---|---|
| un arreglo por escenario (`mcar_20`, …, `block_mixed_70`) | (N, 42) | `E[q]` en [0, 3] en las celdas ocultas; `0` en las observadas |
| `orig_row_id` | (N,) | Identificador de fila, en el mismo orden que `load_processed_splits` |

Con ese archivo, cualquier integrante calcula las métricas sin cargar el modelo:

```python
import numpy as np
z = np.load("runs/pretrain/<run_id>/preds_val.npz")
y_hat = reconstruct_subscale_scores(va["qa"], z["mcar_40"].astype(np.float32), val_masks["mcar_40"])
```
Las predicciones se guardan en `float16` (precisión del orden de 0,001 por ítem). Las métricas oficiales de cada corrida están en `val_metrics.json` y se calculan antes de esa conversión.

El campo `summary.mae_mean` de `val_metrics.json` y el "val MAE" que se imprime durante el entrenamiento promedian las 36 celdas escenario × subescala, incluidas las 6 celdas de los escenarios `block_*_100` en las que la subescala no tiene ítems ocultos y el error es cero por construcción; sirven solo para seguimiento. Las cifras que se informan (cuaderno 03 y `runs/INDEX.md`) promedian únicamente las 30 celdas con ítems ocultos (`src.pretrain_analysis.mae_matrix` y `family_means`).

---

## 5. Persistencia: no se reentrena sin necesidad

Cada corrida vive en `runs/pretrain/<run_id>/`:

```
config.json           configuración completa, huella, commit del código y huella de los datos
status.json           running | completed | failed; época; motivo de parada
environment.json      versiones y hardware
history.jsonl         una línea por época
train.log             registro técnico
checkpoints/last.pt   estado recuperable completo (modelo, optimizador, generadores aleatorios)
checkpoints/best.pt   pesos del mejor modelo en val
val_metrics.json      métricas finales por escenario, con el prorrateo como referencia
preds_val.npz         predicciones en val (formato común)
```

Al lanzar una corrida (`python3 -m src.pretrain ...` o `python3 -m src.run_queue`):

1. Si ya está completa con la misma huella, se carga y no se entrena.
2. Si quedó incompleta, se reanuda desde `last.pt`. En CPU, la prueba automática comprueba que se llega al mismo resultado que sin interrupción (identidad exacta de pesos). En GPU la reanudación continúa desde el mismo estado, pero no se garantiza identidad bit a bit, por el no determinismo de algunas operaciones de CUDA.
3. Si no existe, se entrena desde cero.
4. Repetir una corrida completa exige `--force-retrain`; la anterior se mueve a `runs/_archive/` y nunca se borra.

Cambiar una condición experimental cambia el `run_id`, de modo que es otra corrida. `config.json` guarda la huella SHA-256 de `dass42_splits.npz`, `eval_masks.npz` y `dataset_metadata.json`, como prueba de que la corrida usó los artefactos congelados del Integrante 1.

---

## 6. Reglas que cumple esta parte

1. `test` no se carga durante el entrenamiento ni la selección.
2. `data/processed/` solo se lee; no se regenera ni se modifica.
3. `Q#E` y los metadatos (`country`, `screensize`, …) no se usan nunca. `Q#I` se usa para simular abandono en las máscaras de entrenamiento (como indica el contrato) y, como entrada, solo en la variante declarada con posición.
4. Los resultados se informan con media y dispersión entre semillas, no con el mejor caso.

## 7. Resultados de la Fase 1 y modelos entregados

El análisis completo, con sus límites, está en `notebooks/03_integrante3_transformer_preentrenamiento.ipynb` (no reentrena: lee `runs/`). Todas las cifras son de `val`; `test` no se ha usado. El guion de la exposición de esta parte está en `docs/GUION_EXPOSICION_INTEGRANTE_3.md`.

**Configuración final:** `d_model = 64`, 3 capas, 4 cabezas, 59 fichas, sin posición, muestreador del contrato, entropía cruzada (135 336 parámetros). Se compararon cuatro tamaños con tres semillas cada uno; ninguno redujo el error del puntaje, y por la regla fijada de antemano se conserva el más pequeño.

**Modelos preentrenados para la Fase 2** (cargar con `load_run_model`; no reentrenar):

| Semilla | Corrida (`runs/pretrain/`) | Mejor época | Épocas | Pasos del optimizador | CE val |
|---|---|---|---|---|---|
| 42 | `d64_L3_H4_aux1_pos0_blk0_ord0_seed42` | 63 | 75 | 7 125 | 0,9880 |
| 43 | `d64_L3_H4_aux1_pos0_blk0_ord0_seed43` | 60 | 72 | 6 840 | 0,9871 |
| 44 | `d64_L3_H4_aux1_pos0_blk0_ord0_seed44` | 63 | 75 | 7 125 | 0,9875 |
| 45 | `d64_L3_H4_aux1_pos0_blk0_ord0_seed45` | 36 | 48 | 4 560 | 0,9898 |
| 46 | `d64_L3_H4_aux1_pos0_blk0_ord0_seed46` | 90 | 102 | 9 690 | 0,9859 |

El presupuesto exacto de cada corrida (épocas, pasos, muestras vistas y segundos) está en el campo `budget` de su `val_metrics.json`. Es el dato que necesita la ablación sin preentrenamiento para igualar el cómputo.

**Error del puntaje en `val`** (MAE en puntos, escala 0–42; media de 5 semillas; solo subescalas con ítems ocultos):

| Familia de escenarios | Modelo | Prorrateo |
|---|---|---|
| Omisión aleatoria (MCAR) | 1,94 | 2,51 |
| Abandono | 2,53 | 3,18 |
| Subescala completa | 4,44 | 9,19 |
| Bloque mixto | 1,68 | 2,10 |
| Todos | 2,40 | 3,41 |

El error medio queda por debajo del umbral clínico de 2 puntos solo con omisión moderada. Con una subescala completa ausente está entre 3,7 y 5,6 puntos.

**Variantes declaradas** (3 semillas cada una, frente a la base con las mismas semillas; ninguna reemplaza al modelo base):

| Variante | `run_id` | Resultado |
|---|---|---|
| Solo-DASS | `d64_L3_H4_aux0_...` | Error medio 2,50 (base 2,40; prorrateo 3,41). La mayor parte de la ventaja no depende de TIPI ni de demografía |
| Con posición `Q#I` | `d64_L3_H4_aux1_pos1_...` | Mejora solo en abandono (−0,045 puntos). Queda a decisión del equipo si se permite usar `Q#I` |
| Con bloques completos (10 %) | `..._blk10_...` | −0,036 puntos en subescala completa, del orden del ruido entre semillas |
| Con término ordinal (λ = 0,5) | `..._ord0p5_...` | Sin cambio en el error del puntaje |

**Trazabilidad.** Las 27 corridas (26 del estudio y una de prueba del circuito) están en `runs/pretrain/` y resumidas en `runs/INDEX.md`. Dos corridas se interrumpieron por la pérdida del entorno de Colab y se reanudaron desde su último punto de control. En 19 corridas el campo `code_commit` quedó como "desconocido" porque la copia enviada a Colab no incluía el historial de git; se corrigió durante la campaña. El modelo, la pérdida, el muestreador y el bucle de optimización no cambiaron entre corridas.

