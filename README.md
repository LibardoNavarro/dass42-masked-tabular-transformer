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
├── requirements.txt                # Dependencias de Python por módulo
├── src/
│   ├── constants.py                # Clave oficial DASS-42, cortes clínicos, reglas de limpieza y SEED=42
│   ├── data_pipeline.py            # Limpieza auditable, splits estratificados 70/15/15, prorrateo y ensamblaje
│   ├── masking.py                  # 12 máscaras congeladas (MCAR, abandono Q#I, bloques) + sampler dinámico
│   └── eda_plots.py                # Generación reproducible de las 6 figuras del EDA
├── data/
│   └── processed/                  # Artefactos congelados compartidos (listos tras git clone)
│       ├── dass42_splits.npz       # Splits limpios train (24,176) / val (5,183) / test (5,178) para NumPy/PyTorch
│       ├── eval_masks.npz          # 12 escenarios de máscaras congeladas para val y test (True = oculto)
│       ├── dataset_metadata.json   # Auditoría de limpieza y estadísticos calculados solo en train
│       ├── train.csv               # Split train en CSV para pandas / scikit-learn / LightGBM
│       ├── val.csv                 # Split val en CSV
│       └── test.csv                # Split test en CSV (usar una sola vez al final)
├── notebooks/
│   └── 01_integrante1_eda_limpieza_y_mascaramiento.ipynb
├── figures/                        # 6 figuras en alta resolución (180 DPI) listas para exposición
└── tests/
    └── verify_integrante1.py       # Batería de 7 verificaciones automáticas (integridad y cero fuga)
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
| **Integrante 1** | Datos, limpieza, EDA, partición sin fuga y motor de enmascaramiento | Completado y verificado |
| **Integrante 2** | Líneas base clínicas (Prorrateo) y ML clásico (Ridge, LightGBM) | Pendiente |
| **Integrante 3** | Tabular Transformer y preentrenamiento autosupervisado (Fase 1) | Entregado en la rama de trabajo, pendiente de revisión del equipo (ver `README_INTEGRANTE_3.md`) |
| **Integrante 4** | Baseline MLP con máscara, ajuste Fase 2 y ablaciones (5 semillas) | Pendiente |
| **Integrante 5** | Evaluación estadística (*bootstrap* 95%), mapas de atención y exposición | Pendiente |

### Decisiones y pendientes por integrante (propuesta del Integrante 3)

La siguiente tabla es una propuesta abierta a revisión del equipo, derivada de una revisión del repositorio. Recoge lo que cada integrante debe definir o resolver para que las comparaciones finales sean justas y reproducibles.

| Integrante | Debe definir o resolver |
|---|---|
| **Integrante 1** | Si la posición `Q#I` de los ítems observados puede usarse como entrada (o, en su defecto, renombrar el escenario de abandono); una rejilla densa de máscaras para la curva de tolerancia; un redondeo único para severidad y riesgo alto; separar entradas y objetivos en los CSV; corregir las cifras de correlación de la propuesta; documentar el tratamiento de respuestas descuidadas |
| **Integrante 2** | Prorrateo global además del prorrateo por subescala; un imputador multivariado fuerte; LightGBM entrenado con las mismas máscaras dinámicas; variantes con y sin TIPI y demografía; presupuesto de búsqueda de hiperparámetros |
| **Integrante 3** | Interfaz del modelo; formato común de predicciones; variantes declaradas con posición y solo-DASS; checkpoints con el presupuesto de cómputo registrado |
| **Integrante 4** | Adelantar el MLP a la semana 2; ablación con presupuesto de cómputo igualado; definir quién ensambla el comité de semillas |
| **Integrante 5** | Evaluador único disponible desde la semana 2; *bootstrap* pareado; corrección por comparaciones múltiples; porcentaje de cambio de categoría como métrica co-primaria; definir quién ejecuta la evaluación única en `test` |
| **Equipo** | Variables permitidas por modelo; criterio de selección en `val`; estructura de carpetas común |

Los acuerdos de trabajo propuestos para el equipo están en [`docs/ACUERDOS_DE_EQUIPO.md`](docs/ACUERDOS_DE_EQUIPO.md).
