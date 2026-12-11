# Guía de reproducibilidad de la parte 3

Esta guía explica cómo comprobar, regenerar y repetir el trabajo de la parte 3 (Tabular Transformer y preentrenamiento por enmascaramiento). Está pensada para quien evalúa el proyecto y quiere ejecutar los modelos por su cuenta.

Todas las órdenes se ejecutan desde la raíz del repositorio. Las órdenes y los tiempos de esta guía se probaron en una máquina Linux con 4 núcleos y sin GPU, salvo donde se indica.

---

## 1. Qué hay en el repositorio

El repositorio contiene todo lo necesario; no hay que descargar nada más.

| Qué | Dónde | Para qué sirve |
|---|---|---|
| Datos procesados y máscaras de evaluación | `data/processed/` | Entrada de todos los modelos. No se modifican |
| Código del modelo y del entrenamiento | `src/models/tabular_transformer.py`, `src/pretrain.py` | Reentrenar |
| Configuración de cada corrida | `runs/pretrain/<corrida>/config.json` | Saber con qué valores se entrenó |
| Pesos entrenados de las 35 corridas del estudio | `runs/pretrain/<corrida>/checkpoints/best.pt` | Evaluar sin entrenar |
| Historial por época y métricas | `runs/pretrain/<corrida>/history.jsonl`, `val_metrics.json` | Curvas y tablas |
| Predicciones sobre `val` | `runs/pretrain/<corrida>/preds_val.npz` | Análisis por persona |
| Versiones de las bibliotecas de cada corrida | `runs/pretrain/<corrida>/environment.json` | Reconstruir el entorno |
| Lista declarada de corridas | `experiments/queue/*.json` | Repetir toda la campaña |
| Cuaderno de resultados | `notebooks/03_integrante3_transformer_preentrenamiento.ipynb` | Tablas, figuras y análisis |

En `runs/pretrain/` hay además una carpeta terminada en `_circuito`: es la corrida corta, de 3 épocas, con la que se probó el circuito de Colab. No se usa en ningún análisis.

Hay tres niveles de reproducción, de menor a mayor costo:

| Nivel | Qué se comprueba | Tiempo |
|---|---|---|
| 1. Verificar | Los contratos de datos, el modelo y la persistencia | Menos de un minuto en CPU |
| 2. Regenerar resultados | Todas las tablas y figuras, a partir de los modelos guardados | Menos de un minuto en CPU |
| 3. Reentrenar | Que el entrenamiento, repetido desde cero, llega a resultados equivalentes | Minutos por corrida en GPU |

---

## 2. Instalación

Se necesita Python 3. El trabajo se ejecutó y se probó con Python 3.13; no se probaron versiones anteriores. Desde la raíz del repositorio:

```bash
pip install -r requirements.txt
```

Para ejecutar el cuaderno hace falta además Jupyter:

```bash
pip install jupyter
```

`requirements.txt` fija versiones mínimas, no exactas. Los entrenamientos entregados se ejecutaron con Python 3.13.18, PyTorch 2.14.1 (CUDA 13.0) y NumPy 2.4.6; esas versiones quedan registradas en el archivo `environment.json` de cada corrida. Las comprobaciones de esta guía se repitieron con PyTorch 2.15.0 y NumPy 2.5.3 en CPU.

No hace falta GPU para los niveles 1 y 2.

---

## 3. Nivel 1: verificar

```bash
python3 tests/verify_integrante1.py
```

```bash
python3 tests/verify_integrante3.py
```

La primera comprueba los datos y las máscaras (1 segundo). La segunda comprueba el modelo y la persistencia con 11 pruebas (46 segundos en CPU); entre ellas:

- el valor real de una celda oculta no altera la salida del modelo (no hay fuga);
- la pérdida solo recibe gradiente de las celdas ocultas;
- interrumpir un entrenamiento y reanudarlo da los mismos pesos que no interrumpirlo (en CPU);
- una corrida completa se carga sin reentrenar;
- exportar predicciones sobre `test` está bloqueado.

Ambas deben terminar con la línea `TODAS LAS PRUEBAS ... PASARON CON ÉXITO`. Las pruebas entrenan modelos diminutos durante unos segundos en una carpeta temporal; no tocan `runs/`.

---

## 4. Nivel 2: regenerar los resultados sin entrenar

El cuaderno no entrena. Lee `runs/` y vuelve a calcular todas las tablas y figuras.

Opción A, en Jupyter: abrir `notebooks/03_integrante3_transformer_preentrenamiento.ipynb` y elegir "Ejecutar todo".

Opción B, desde la consola:

```bash
jupyter execute notebooks/03_integrante3_transformer_preentrenamiento.ipynb --inplace
```

Tarda unos 35 segundos en CPU. Al ejecutarse vuelve a escribir las figuras `figures/07_…` a `figures/28_…`. Las figuras se dibujan con las funciones de `src/pretrain_plots.py`.

Dos celdas del cuaderno hacen comprobaciones explícitas:

- La sección 3 se detiene con un error si alguna corrida está incompleta o si se entrenó con archivos de datos distintos de los que hay en `data/processed/` (compara huellas SHA-256).
- La sección 13 carga los pesos de un modelo, lo evalúa de nuevo y compara con las métricas guardadas al entrenar.

### Cargar un modelo y evaluarlo por cuenta propia

```python
import torch
from src.data_pipeline import load_processed_splits
from src.features import load_features
from src.masking import load_eval_masks
from src.predict import evaluate_scenarios, load_run_model, summarize_metrics

carpeta = "runs/pretrain/d64_L3_H4_aux1_pos0_blk0_ord0_seed42"
modelo, config = load_run_model(carpeta, torch.device("cpu"))

val = load_features("val")
mascaras = load_eval_masks("val")
medias_train = load_processed_splits("train")["y_scores"].mean(axis=0)

resultados = evaluate_scenarios(modelo, val, mascaras, torch.device("cpu"), train_subscale_means=medias_train)
print(summarize_metrics(resultados))          # ce_mean debe ser 0.9880
print(resultados["block_dep_100"]["mae"])      # MAE por subescala [Dep, Anx, Str]
```

El MAE medio que devuelve `summarize_metrics` promedia las 36 combinaciones de escenario y subescala, incluidas las 6 que valen 0 por construcción (subescalas sin ítems ocultos en los escenarios de bloque completo). El cuaderno y `runs/INDEX.md` promedian solo las 30 con ítems ocultos. Por eso para la semilla 42 aparecen dos cifras, 2,006 y 2,407, que son la misma medición (2,006 × 36 / 30 = 2,407). La consola del entrenamiento imprime la primera.

El análisis de generalización de la sección 9 se guarda en `runs/analysis/generalizacion.json`. Para recalcularlo desde los modelos guardados (solo inferencia: evalúa 23 modelos sobre `train` y `val`; se ejecutó en GPU y no se midió cuánto tarda en CPU):

```bash
python3 -m src.generalization --force
```

---

## 5. Nivel 3: reentrenar

### 5.1 Una corrida ya completa no se repite

El entrenamiento está protegido contra repeticiones accidentales. Esta orden **no entrena**: encuentra la corrida en `runs/` y la carga.

```bash
python3 -m src.pretrain --seed 42
```

Salida esperada:

```
[d64_L3_H4_aux1_pos0_blk0_ord0_seed42] corrida completa encontrada: se carga sin entrenar (CE val 0.9880, MAE val 2.006)
```

### 5.2 Entrenar desde cero en otra carpeta

Para repetir un entrenamiento sin tocar los resultados entregados, se indica otra carpeta de salida con `--runs-root`:

```bash
python3 -m src.pretrain --seed 42 --runs-root runs_reproduccion
```

El programa imprime una línea por época con la pérdida de entrenamiento, la entropía cruzada y el MAE de validación, y marca con `mejor` las épocas en que guarda el modelo. Al terminar deja en `runs_reproduccion/pretrain/<corrida>/` los mismos archivos que hay en `runs/pretrain/<corrida>/`.

Si el entrenamiento se interrumpe, repetir la misma orden lo reanuda desde el último punto de control.

Para una prueba rápida de que todo funciona (unos 40 segundos en CPU; no es un resultado válido, solo comprueba el circuito):

```bash
python3 -m src.pretrain --seed 42 --limit-train 512 --max-epochs 2 --runs-root runs_reproduccion
```

### 5.3 Las condiciones experimentales

Todas las condiciones comparten los valores por defecto del programa: AdamW con tasa de aprendizaje 5e-4 constante, decaimiento de pesos 1e-2, *dropout* 0,1, lotes de 256, recorte del gradiente a norma 1, máximo de 150 épocas, paciencia de 12 épocas y mejora mínima de 1e-4. Cada condición añade una opción a la orden base.

| Condición | Sección del cuaderno | Opción que se añade | Semillas |
|---|---|---|---|
| Base (`d_model` 64, 3 capas, 4 cabezas) | 5, 6 | ninguna | 42, 43, 44, 45, 46 |
| 4 capas | 7 | `--n-layers 4` | 42, 43, 44 |
| `d_model` 128 | 7 | `--d-model 128` | 42, 43, 44 |
| `d_model` 128 y 4 capas | 7 | `--d-model 128 --n-layers 4` | 42, 43, 44 |
| Solo-DASS | 8 | `--no-aux` | 42, 43, 44 |
| Con posición | 8 | `--use-position` | 42, 43, 44 |
| Con bloques completos | 8 | `--p-full-block 0.10` | 42, 43, 44 |
| Con término ordinal | 8 | `--ordinal-lambda 0.5` | 42, 43, 44 |
| 12,5 % de `train` | 9.4 | `--limit-train 3022 --tag datos12` | 42, 43, 44 |
| 25 % de `train` | 9.4 | `--limit-train 6044 --tag datos25` | 42, 43, 44 |
| 50 % de `train` | 9.4 | `--limit-train 12088 --tag datos50` | 42, 43, 44 |

Por ejemplo, la variante Solo-DASS con la semilla 43:

```bash
python3 -m src.pretrain --seed 43 --no-aux --runs-root runs_reproduccion
```

La lista completa de opciones se obtiene con `python3 -m src.pretrain --help`.

### 5.4 Toda la campaña

Las corridas están declaradas una por una en `experiments/queue/`: las 35 del estudio y la corrida corta de prueba del circuito. Para ver la lista y su estado sin ejecutar nada:

```bash
python3 -m src.run_queue --list
```

Para repetirlas todas, en orden, en otra carpeta:

```bash
python3 -m src.run_queue --runs-root runs_reproduccion
```

Con `--stage base`, `--stage rejilla` u otra etapa se ejecuta solo una parte. Sin `--runs-root`, la orden no entrena nada: todas las corridas ya están completas en `runs/`.

### 5.5 Cuánto tarda

| Dónde | Tiempo |
|---|---|
| GPU L4 (Colab), una corrida base a la vez | 147 a 313 segundos por corrida (48 a 102 épocas), contando la validación de cada época; 97 a 206 segundos solo de entrenamiento |
| GPU L4, las 26 corridas con todo `train` | 182 minutos en total; 114 minutos solo de entrenamiento |
| GPU T4, las 9 corridas con una fracción de `train` | 83 minutos en total; 32,5 minutos solo de entrenamiento |
| CPU de 4 núcleos | Unos 30 segundos por época con todo `train`, contando la validación (medido en una sola época) |

Los tiempos de GPU proceden del historial de las corridas guardadas (`history.jsonl`, campos `seconds_train` y `seconds_eval`). El campo `train_seconds` de cada corrida y la columna "segundos" del cuaderno cuentan solo el entrenamiento. Parte de las corridas se ejecutó en grupos de tres sobre la misma GPU, lo que alarga cada una.

En CPU, una corrida base de 75 épocas tardaría del orden de 40 minutos. Es una estimación a partir de una época; no se ejecutó una corrida completa en CPU.

### 5.6 En Google Colab

El cuaderno `notebooks/00_colab_ejecucion_manual.ipynb` clona el repositorio en Colab, ejecuta las verificaciones y lanza la cola con una GPU. No necesita ningún conector ni credencial para entrenar; solo pide un token si se quieren subir los resultados a GitHub desde Colab. Como las corridas ya están completas, para repetirlas hay que añadir `--runs-root` a la orden de la celda 6, igual que en el apartado 5.4.

---

## 6. Qué resultados esperar

**Niveles 1 y 2: las mismas cifras.** Los pesos guardados producen las mismas métricas en cualquier equipo, con diferencias del orden de una diezmillonésima por la aritmética de punto flotante (sección 13 del cuaderno: 0,988032 guardado en GPU y 0,988032 recalculado en CPU).

**Nivel 3: cifras equivalentes, no idénticas.**

- Las semillas fijan los pesos iniciales, el orden de los lotes y las máscaras de entrenamiento. En CPU, dos ejecuciones con la misma semilla dan pesos idénticos (lo comprueba `tests/verify_integrante3.py`).
- Entre equipos distintos el resultado cambia ligeramente. La primera época de la semilla 42 repetida en CPU dio una entropía cruzada de validación de 1,0839; la corrida guardada, en una GPU L4, dio 1,0841.
- Esas diferencias se acumulan época a época y pueden cambiar el momento en que se activa la parada temprana, que es sensible: entre las cinco semillas entregadas, la mejor época va de la 36 a la 90.
- Lo esperable al reentrenar la configuración base es una entropía cruzada de validación dentro del intervalo observado entre semillas (0,9859 a 0,9898; media 0,9877, desviación 0,0014) y un MAE medio cercano a 2,40 puntos (2,390 a 2,407 entre semillas).

**Lo que no se comprobó.** No se repitió ninguna corrida completa en otro equipo. Tampoco se comprobó que dos ejecuciones en la misma GPU den resultados idénticos cifra a cifra. Dos de las corridas entregadas se interrumpieron y se reanudaron; la reanudación exacta está comprobada en CPU, no en GPU.

---

## 7. Trazabilidad de las corridas entregadas

Cada corrida guarda una huella calculada con su configuración completa, las huellas SHA-256 de los archivos de datos y la versión del procedimiento de entrenamiento (`ALGO_VERSION` en `src/runs.py`). El programa se niega a reutilizar una corrida cuya huella no coincida con la que calcula.

Cada corrida intenta guardar además el identificador de la versión del código (`code_commit` en `config.json`). Ese campo no sirve para recuperar el código exacto de las corridas entregadas:

- en 19 de las 35 corridas del estudio (y en la de prueba del circuito) vale `desconocido`, porque la copia del código enviada a Colab no incluía el historial de git;
- en las otras 16 contiene identificadores del historial de trabajo anterior a la publicación del repositorio, que no existen en el historial publicado.

La garantía de que las corridas son comparables y de que el código publicado las reproduce está en las comprobaciones de los niveles 1 y 2, no en ese campo.

---

## 8. Reglas que conviene respetar al repetir el trabajo

- **No usar `test`.** Ninguna cifra de la parte 3 procede de `test`. Ese conjunto se evalúa una sola vez, al final del proyecto. La exportación sobre `test` está bloqueada salvo que se pida de forma explícita.
- **No modificar `data/processed/`.** Si esos archivos cambian, las huellas dejan de coincidir y el cuaderno se detiene en la sección 3.
- **No usar `--force-retrain` sobre `runs/`.** Esa opción archiva la corrida entregada y la repite. Para experimentar, usar siempre `--runs-root` con otra carpeta.
- **Borrar la carpeta de prueba al terminar.** `runs_reproduccion/` no forma parte del repositorio y no debe subirse.

---

## 9. Problemas frecuentes

| Síntoma | Causa y solución |
|---|---|
| `ModuleNotFoundError: No module named 'src'` | La orden no se ejecutó desde la raíz del repositorio |
| El cuaderno falla en la sección 3 con "Alguna corrida usó otros datos" | `data/processed/` se modificó o se regeneró. Restaurarlo con `git checkout -- data/processed` |
| `python3 -m src.pretrain` termina al instante sin entrenar | Es el comportamiento previsto: la corrida ya existe. Añadir `--runs-root` con otra carpeta |
| Mensaje "huella distinta" al lanzar una corrida | En esa carpeta existe una corrida con el mismo nombre y otra configuración. Usar otra carpeta o añadir `--tag` con una etiqueta |
| `jupyter: command not found` | Falta instalar Jupyter (`pip install jupyter`) |
| El entrenamiento es muy lento | Se está ejecutando en CPU. La primera línea que imprime el programa indica el dispositivo |
