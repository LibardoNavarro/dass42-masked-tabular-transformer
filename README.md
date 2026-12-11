# DASS-42 Masked Tabular Transformer — Proyecto Final de Deep Learning

**Estimación de Depresión, Ansiedad y Estrés en Encuestas Incompletas (DASS-42) mediante Aprendizaje Autosupervisado por Enmascaramiento y Transformers Tabulares**

Universidad Nacional de Colombia · Asignatura: *Deep Learning*

---

## Pregunta de Investigación

> **En cuestionarios DASS-42 incompletos, donde las personas omiten preguntas o abandonan antes de terminar, ¿cuántas respuestas pueden faltar antes de que la estimación de los niveles de Depresión, Ansiedad y Estrés se desvíe más de 2 puntos de MAE por subescala, y logra un Tabular Transformer entrenado con enmascaramiento autosupervisado (*Masked Feature Modeling*) reducir esa degradación frente al prorrateo, la imputación con LightGBM y un MLP con máscara?**

En todos los modelos, la estimación justa del puntaje total conserva las respuestas observadas exactas y suma únicamente la predicción esperada de las preguntas ocultas:

$$\hat{S}_c = \sum_{j \in c \cap \text{obs}} q_j + \sum_{j \in c \cap \text{mask}} \mathbb{E}[\hat{q}_j]$$

---

## Estructura del Repositorio

```text
├── Propuesta_Proyecto_Final.md     # Propuesta formal, metodología, métricas y división para 5 integrantes
├── README_INTEGRANTE_1.md          # Contrato de datos, máscaras y snippets de inicio rápido para el equipo
├── README_INTEGRANTE_3.md          # Contrato del Tabular Transformer, formato de predicciones y resultados de la Fase 1
├── AGENTS.md                       # Reglas del repositorio para asistentes de código
├── requirements.txt                # Dependencias de Python por módulo
├── src/
│   ├── constants.py                # Clave oficial DASS-42, cortes clínicos, reglas de limpieza y SEED=42
│   ├── data_pipeline.py            # Limpieza auditable, splits estratificados 70/15/15, prorrateo y ensamblaje
│   ├── masking.py                  # 12 máscaras congeladas (MCAR, abandono Q#I, bloques) + sampler dinámico
│   ├── eda_plots.py                # Generación reproducible de las 6 figuras del EDA
│   ├── features.py                 # (Int. 3) Entradas de los modelos neuronales a partir de los splits
│   ├── models/
│   │   └── tabular_transformer.py  # (Int. 3) Modelo, valor esperado, ensamblaje de puntajes y pérdida enmascarada
│   ├── pretrain.py                 # (Int. 3) Entrenamiento de la Fase 1 con reanudación automática
│   ├── runs.py                     # (Int. 3) Identificador, huella y persistencia de cada corrida
│   ├── run_queue.py                # (Int. 3) Ejecuta en orden las corridas de experiments/queue/
│   ├── predict.py                  # (Int. 3) Carga de modelos, predicción, evaluación y mapas de atención
│   ├── pretrain_analysis.py        # (Int. 3) Tablas de análisis a partir de runs/
│   ├── pretrain_plots.py           # (Int. 3) Figuras a partir de runs/
│   └── generalization.py           # (Int. 3) Análisis de generalización y sobreajuste (solo inferencia)
├── data/
│   └── processed/                  # Artefactos congelados compartidos (listos tras git clone)
│       ├── dass42_splits.npz       # Splits limpios train (24,176) / val (5,183) / test (5,178) para NumPy/PyTorch
│       ├── eval_masks.npz          # 12 escenarios de máscaras congeladas para val y test (True = oculto)
│       ├── eval_masks_curve.npz    # Rejilla densa complementaria (18 escenarios, 4..36 ítems ocultos) para curva de tolerancia
│       ├── dataset_metadata.json   # Auditoría de limpieza y estadísticos calculados solo en train
│       ├── train.csv               # Split train en CSV para pandas / scikit-learn / LightGBM
│       ├── val.csv                 # Split val en CSV
│       └── test.csv                # Split test en CSV (usar una sola vez al final)
├── experiments/
│   └── queue/                      # (Int. 3) Una corrida declarada por archivo JSON
├── runs/
│   ├── INDEX.md                    # (Int. 3) Tabla generada con todas las corridas
│   ├── pretrain/<corrida>/         # (Int. 3) Configuración, historial, pesos, métricas y predicciones de cada corrida
│   └── analysis/                   # (Int. 3) Resultados del análisis de generalización
├── notebooks/
│   ├── 00_colab_ejecucion_manual.ipynb                       # (Int. 3) Ejecuta la cola de corridas en Google Colab
│   ├── 01_integrante1_eda_limpieza_y_mascaramiento.ipynb
│   └── 03_integrante3_transformer_preentrenamiento.ipynb     # (Int. 3) Resultados y análisis de la Fase 1; no entrena
├── figures/                        # 01–06: EDA (Int. 1, 180 DPI) · 07–28: preentrenamiento (Int. 3)
├── docs/
│   ├── ACUERDOS_DE_EQUIPO.md       # Acuerdos de trabajo propuestos para el equipo
│   ├── REPRODUCIBILIDAD.md         # (Int. 3) Cómo verificar, regenerar resultados y reentrenar
│   ├── COLAB_CONECTOR.md           # (Int. 3) Cómo se ejecutaron los entrenamientos en Colab
│   └── presentacion/               # Plantilla común de diapositivas y material de cada parte
├── tools/
│   └── colab_sync.py               # (Int. 3) Transferencia de código y corridas con un entorno de Colab
└── tests/
    ├── verify_integrante1.py       # Batería de 7 verificaciones automáticas (integridad y cero fuga)
    └── verify_integrante3.py       # (Int. 3) 11 verificaciones del modelo y la persistencia
```

---

## Inicio Rápido para el Equipo (Local o Google Colab)

Los artefactos limpios y congelados (`data/processed/`) ya están incluidos en el repositorio (~15 MB), por lo que **no hace falta descargar el dataset crudo de Kaggle para entrenar o evaluar modelos**:

```bash
git clone https://github.com/LibardoNavarro/dass42-masked-tabular-transformer.git
cd dass42-masked-tabular-transformer
pip install -r requirements.txt
python3 tests/verify_integrante1.py
```

Consulta [**README_INTEGRANTE_1.md**](README_INTEGRANTE_1.md) para ver los fragmentos exactos de carga para **Integrante 2** (Prorrateo, Ridge, LightGBM), **Integrantes 3 y 4** (Tabular Transformer y MLP en PyTorch) e **Integrante 5** (evaluación única en `test` con *bootstrap* IC 95%).

*(Si alguien desea regenerar `data/processed/` desde el TSV crudo original de OpenPsychometrics, basta con ubicar `data.csv` de `lucasgreenwell/depression-anxiety-stress-scales-responses` en `data/dass42/data.csv` y ejecutar `python3 -m src.data_pipeline`).*

---

## División de Trabajo (5 Integrantes)

| Integrante | Rol | Estado |
|---|---|---|
| **Integrante 1** | Datos, limpieza, EDA, partición sin fuga y motor de enmascaramiento | Completado, verificado (9 pruebas) y con diapositivas (`README_INTEGRANTE_1.md`) |
| **Integrante 2** | Líneas base clínicas (Prorrateo) y ML clásico (Ridge, LightGBM) | Pendiente |
| **Integrante 3** | Tabular Transformer y preentrenamiento autosupervisado (Fase 1) | Integrado en `main` (`README_INTEGRANTE_3.md`) |
| **Integrante 4** | Baseline MLP con máscara, ajuste Fase 2 y ablaciones (5 semillas) | Pendiente |
| **Integrante 5** | Evaluación estadística (*bootstrap* 95%), mapas de atención y exposición | Pendiente |

### Decisiones y pendientes por integrante

La siguiente tabla recoge lo que cada integrante debe definir o resolver para que las comparaciones finales sean justas y reproducibles.

| Integrante | Estado / Debe definir o resolver |
|---|---|
| **Integrante 1** | **Resuelto (`README_INTEGRANTE_1.md`):** `Q#I` queda fuera del modelo base (solo variantes declaradas); rejilla densa creada aparte en `data/processed/eval_masks_curve.npz` (18 escenarios, sin alterar `eval_masks.npz`); regla única de redondeo implementada en `classify_predicted_scores` (`np.rint` + clip `0..42`); separación explícita de columnas CSV documentada; cifras de correlación corregidas en la propuesta (93,4 % y mediana 0,419); criterio sobre *straight-liners* (161 filas, 0,47 %) documentado |
| **Integrante 2** | Prorrateo global además del prorrateo por subescala; un imputador multivariado fuerte; LightGBM entrenado con las mismas máscaras dinámicas; variantes con y sin TIPI y demografía; presupuesto de búsqueda de hiperparámetros |
| **Integrante 3** | Interfaz del modelo; formato común de predicciones; variantes declaradas con posición y solo-DASS; checkpoints con el presupuesto de cómputo registrado |
| **Integrante 4** | Adelantar el MLP a la semana 2; ablación con presupuesto de cómputo igualado; definir quién ensambla el comité de semillas |
| **Integrante 5** | Evaluador único disponible desde la semana 2; *bootstrap* pareado; corrección por comparaciones múltiples; porcentaje de cambio de categoría como métrica co-primaria; definir quién ejecuta la evaluación única en `test` |
| **Equipo** | Variables permitidas por modelo; criterio de selección en `val`; estructura de carpetas común |

Los acuerdos de trabajo propuestos para el equipo están en [`docs/ACUERDOS_DE_EQUIPO.md`](docs/ACUERDOS_DE_EQUIPO.md).
