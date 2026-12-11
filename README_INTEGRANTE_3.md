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
| `src/generalization.py` | Análisis de generalización y sobreajuste, solo por inferencia: brecha entre `train` y `val` del mismo modelo, evolución antes y después de la mejor época, error por subgrupos de `val`. Guarda sus resultados en `runs/analysis/generalizacion.json` |
| `tools/colab_sync.py` | Transferencia de código y corridas entre la máquina de control y un entorno de Colab (`push`, `pull`, `pull-live`) |
| `tests/verify_integrante3.py` | Pruebas automáticas (no-fuga, pérdida solo en ocultos, reanudación exacta, reutilización) |
| `runs/pretrain/<run_id>/` | Una carpeta por corrida con configuración, historial, checkpoints, métricas y predicciones |
| `runs/INDEX.md` | Tabla generada con todas las corridas |
| `notebooks/03_integrante3_transformer_preentrenamiento.ipynb` | Cuaderno académico de la Fase 1: resultados, interpretación y límites. No reentrena: lee `runs/` |
| `figures/07_…` a `figures/13_…` | Curvas de entrenamiento (una figura por semilla, `07_curvas_semilla_42` a `_46`, y la validación de las cinco semillas, `07_curvas_preentrenamiento`), MAE por escenario, dificultad por ítem, mapas de atención (primera y última capa), brecha de generalización y curva de aprendizaje por tamaño de datos |
| `figures/14_…` a `figures/28_…` | Máscaras de entrenamiento, mapa de error por escenario y subescala, error por familia, umbral clínico, capacidad, aporte de las variables auxiliares, variantes frente a la base (por familia y por escenario), antes y después de la mejor época, brecha según la capacidad, error por subgrupo, sesgo por severidad, dificultad frente a correlación entre ítems y atención por capa |
| `docs/presentacion/integrante3_diapositivas.md` | Diapositivas de la parte 3 en Markdown (9 diapositivas y 4 de respaldo) |
| `docs/presentacion/integrante3_guion.md` | Guion de la parte 3: texto para decir en cada diapositiva y preguntas probables |
| `docs/presentacion/integrante3_diapositivas_corta.md` y `integrante3_guion_corto.md` | Versión corta de la exposición (5 diapositivas y 6 de respaldo, unos 4 minutos y medio), con las mismas figuras y cifras |
| `docs/REPRODUCIBILIDAD.md` | Guía para verificar, regenerar los resultados sin entrenar y reentrenar los modelos, con las órdenes de cada condición experimental |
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
checkpoints/last.pt   estado recuperable completo (modelo, optimizador, generadores aleatorios); véase la nota
checkpoints/best.pt   pesos del mejor modelo en val
val_metrics.json      métricas finales por escenario, con el prorrateo como referencia
preds_val.npz         predicciones en val (formato común)
```

Al lanzar una corrida (`python3 -m src.pretrain ...` o `python3 -m src.run_queue`):

1. Si ya está completa con la misma huella, se carga y no se entrena.
2. Si quedó incompleta, se reanuda desde `last.pt`. En CPU, la prueba automática comprueba que se llega al mismo resultado que sin interrupción (identidad exacta de pesos). En GPU la reanudación continúa desde el mismo estado, pero no se garantiza identidad bit a bit, por el no determinismo de algunas operaciones de CUDA.
3. Si no existe, se entrena desde cero.
4. Repetir una corrida completa exige `--force-retrain`; la anterior se mueve a `runs/_archive/` y nunca se borra.

**Nota sobre `last.pt` en corridas completas.** En las 36 corridas guardadas actualmente, el `last.pt` de una corrida *completa* contiene los pesos del mejor modelo (los mismos que `best.pt`), no los de la última época: el cierre del entrenamiento recargaba el mejor modelo antes de escribirlo por última vez. No afecta a ningún resultado ni a la reanudación de corridas incompletas, pero impide evaluar el modelo de la última época. El código ya no lo reescribe, de modo que las corridas futuras sí conservan esos pesos.

Cambiar una condición experimental cambia el `run_id`, de modo que es otra corrida. `config.json` guarda la huella SHA-256 de `dass42_splits.npz`, `eval_masks.npz` y `dataset_metadata.json`, como prueba de que la corrida usó los artefactos congelados del Integrante 1.

---

## 6. Reglas que cumple esta parte

1. `test` no se carga durante el entrenamiento ni la selección.
2. `data/processed/` solo se lee; no se regenera ni se modifica.
3. `Q#E` y los metadatos (`country`, `screensize`, …) no se usan nunca. `Q#I` se usa para simular abandono en las máscaras de entrenamiento (como indica el contrato) y, como entrada, solo en la variante declarada con posición.
4. Los resultados se informan con media y dispersión entre semillas, no con el mejor caso.

## 7. Resultados de la Fase 1 y modelos entregados

El análisis completo, con sus límites, está en `notebooks/03_integrante3_transformer_preentrenamiento.ipynb` (no reentrena: lee `runs/`). Todas las cifras son de `val`; `test` no se ha usado. El guion de la exposición de esta parte está en `docs/presentacion/integrante3_guion.md`.

**Configuración final:** `d_model = 64`, 3 capas, 4 cabezas, 59 fichas, sin posición, muestreador del contrato, entropía cruzada (135 336 parámetros). Se compararon cuatro tamaños (de 135 336 a 599 592 parámetros) con tres semillas cada uno. Los modelos mayores no reducen el error del puntaje en `val` (de 2,397 a 2,400 puntos en los cuatro tamaños). Se conserva el de 135 336 parámetros por parsimonia: a igualdad de error se prefiere el modelo con menos parámetros.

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
| Bloque mixto | 1,68 | 2,09 |
| Todos | 2,40 | 3,41 |

El error medio queda por debajo del umbral clínico de 2 puntos solo con omisión moderada. Con una subescala completa ausente está entre 3,7 y 5,6 puntos. Sin los escenarios de subescala completa, la reducción frente al prorrateo es del 21 % (de 2,76 a 2,17 puntos).

**Variantes declaradas** (3 semillas cada una, frente a la base con las mismas semillas; ninguna reemplaza al modelo base):

| Variante | `run_id` | Resultado |
|---|---|---|
| Solo-DASS | `d64_L3_H4_aux0_...` | Error medio 2,50 (base 2,40; prorrateo 3,41). La mayor parte de la ventaja no depende de TIPI ni de demografía |
| Con posición `Q#I` | `d64_L3_H4_aux1_pos1_...` | Mejora solo en abandono (−0,045 puntos). Queda a decisión del equipo si se permite usar `Q#I` |
| Con bloques completos (10 %) | `..._blk10_...` | −0,036 puntos en subescala completa; mismo signo en las tres semillas, pero por debajo del doble del ruido de época (0,048). No distinguible |
| Con término ordinal (λ = 0,5) | `..._ord0p5_...` | Sin cambio en el error del puntaje (−0,002, con signos mezclados) |

**Generalización y sobreajuste** (sección 9 del cuaderno). El modelo rinde casi igual en personas nuevas que en las personas con las que se entrenó, y no hay señal de sobreajuste en el punto de parada.

| Comprobación | Resultado |
|---|---|
| Brecha entre `train` y `val` del modelo base (5 semillas) | Entropía cruzada +0,0083 ± 0,0007 (0,8 %); error del puntaje +0,021 ± 0,002 puntos (0,9 %) |
| Las 12 épocas posteriores a la mejor | La pérdida de `val` no sube de forma apreciable en ninguna corrida (la mayor subida es de 0,0002). La parada temprana se activó por oscilaciones de la validación, no por memorización |
| Capacidad | Con `d_model = 128` el modelo ajusta mejor `train` y la brecha es un tercio mayor (0,0111 frente a 0,0083), sin reducir el error en `val` |
| Tamaño de los datos (3 semillas) | Con 3 022, 6 044, 12 088 y 24 176 filas el MAE en `val` es 2,458, 2,431, 2,409 y 2,397; la reducción frente al prorrateo va del 28 % al 30 %. Rendimientos decrecientes |
| Subgrupos de `val` | Por género, lengua materna y edad la reducción frente al prorrateo es del 28 % al 30 %. El modelo acerca las estimaciones al centro de la escala: en el nivel extremadamente severo subestima 1,0 punto cuando quedan ítems de la subescala y 4,2 puntos cuando falta completa |

El análisis es solo inferencia sobre los modelos guardados (salvo las 9 corridas de la curva por tamaño de datos). Se regenera con `python3 -m src.generalization` y queda en `runs/analysis/generalizacion.json`. Figuras: `figures/12_brecha_generalizacion.png` y `figures/13_curva_aprendizaje_datos.png`.

**Trazabilidad.** Hay 36 corridas en `runs/pretrain/`, resumidas en `runs/INDEX.md`: 26 del estudio con todo `train`, 9 de la curva por tamaño de datos y una de prueba del circuito. Las 26 del estudio suman 114 minutos de entrenamiento en una GPU L4 (182 minutos contando la validación de cada época); las 9 de la curva, 32,5 minutos en una GPU T4 (83 con la validación), y ninguna de ellas se reanudó. Dos corridas del estudio se interrumpieron por la pérdida del entorno de Colab y se reanudaron desde su último punto de control. En 19 corridas el campo `code_commit` quedó como "desconocido" porque la copia enviada a Colab no incluía el historial de git; las posteriores guardan identificadores del historial de trabajo anterior a la publicación del repositorio, que no existen en el historial publicado. Ese campo no permite, por tanto, recuperar el código exacto de ninguna corrida. La comparabilidad se sostiene en la huella de datos y de configuración de cada corrida y en que el código publicado reproduce las métricas guardadas (sección 13 del cuaderno y `docs/REPRODUCIBILIDAD.md`). El modelo, la pérdida, el muestreador y el bucle de optimización no cambiaron entre corridas.

