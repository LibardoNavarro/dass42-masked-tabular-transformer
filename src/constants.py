"""Constantes oficiales del dataset DASS-42 y contratos del proyecto."""

from pathlib import Path

# Semilla maestra del proyecto (reproducibilidad)
SEED = 42

# Rutas por defecto relativas a la raíz del proyecto
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_PATH = PROJECT_ROOT / "data" / "dass42" / "data.csv"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
FIGURES_DIR = PROJECT_ROOT / "figures"

# Columnas del cuestionario DASS-42
QA_COLS = [f"Q{i}A" for i in range(1, 43)]  # Respuestas (raw 1..4 -> clínico 0..3)
QI_COLS = [f"Q{i}I" for i in range(1, 43)]  # Orden real de presentación (1..42)
QE_COLS = [f"Q{i}E" for i in range(1, 43)]  # Tiempo de respuesta por ítem (ms)

# Personalidad Big-Five (Ten Item Personality Inventory, 1..7; 0 = faltante)
TIPI_COLS = [f"TIPI{i}" for i in range(1, 11)]

# Variables demográficas limpias seleccionadas como features auxiliares
DEMO_NUM_COLS = ["age", "familysize"]
DEMO_CAT_COLS = ["gender", "education", "urban", "engnat", "married"]
DEMO_COLS = DEMO_NUM_COLS + DEMO_CAT_COLS

# Columnas de metadatos para análisis de sesgos/subgrupos (NO usar como features)
META_COLS = ["country", "screensize", "uniquenetworklocation", "testelapse"]

# Ítems trampa de validez (palabras ficticias: cuivocal, florted, verdid)
VCL_FAKE_COLS = ["VCL6", "VCL9", "VCL12"]

# Clave oficial DASS-42 (Lovibond & Lovibond, 1995) — numeración 1..42
DEP_ITEM_NUMS = [3, 5, 10, 13, 16, 17, 21, 24, 26, 31, 34, 37, 38, 42]
ANX_ITEM_NUMS = [2, 4, 7, 9, 15, 19, 20, 23, 25, 28, 30, 36, 40, 41]
STR_ITEM_NUMS = [1, 6, 8, 11, 12, 14, 18, 22, 27, 29, 32, 33, 35, 39]

# Índices 0-based dentro de la matriz Q#A de 42 columnas
DEP_IDX = [i - 1 for i in DEP_ITEM_NUMS]
ANX_IDX = [i - 1 for i in ANX_ITEM_NUMS]
STR_IDX = [i - 1 for i in STR_ITEM_NUMS]

SUBSCALE_NAMES = ["depression", "anxiety", "stress"]
SUBSCALE_INDICES = {
    "depression": DEP_IDX,
    "anxiety": ANX_IDX,
    "stress": STR_IDX,
}

# Cortes oficiales de severidad clínica DASS-42 (puntaje total 0..42 por subescala)
# 0: Normal, 1: Mild, 2: Moderate, 3: Severe, 4: Extremely Severe
SEVERITY_LABELS = ["Normal", "Mild", "Moderate", "Severe", "Extremely Severe"]
SEVERITY_CUTOFFS = {
    "depression": (9, 13, 20, 27),   # <=9 Normal, 10-13 Mild, 14-20 Mod, 21-27 Sev, >=28 ExtSev
    "anxiety": (7, 9, 14, 19),       # <=7 Normal, 8-9 Mild, 10-14 Mod, 15-19 Sev, >=20 ExtSev
    "stress": (14, 18, 25, 33),      # <=14 Normal, 15-18 Mild, 19-25 Mod, 26-33 Sev, >=34 ExtSev
}

# Umbrales de riesgo clínico alto (Severe o Extremely Severe)
HIGH_RISK_THRESHOLDS = {
    "depression": 21,
    "anxiety": 15,
    "stress": 26,
}

# Reglas de limpieza de filas y celdas (documentadas y auditadas en el EDA)
CLEANING_RULES = {
    "vcl_fake_must_be_zero": True,
    "age_min": 13,
    "age_max": 90,
    "testelapse_min_sec": 42.0,      # Mínimo 1 s por pregunta en promedio
    "familysize_min": 1,             # 0 es imposible ("incluyéndote a ti")
    "familysize_max": 20,
    "deduplicate_exact": True,
}

# Proporciones de partición estratificada
SPLIT_RATIOS = {
    "train": 0.70,
    "val": 0.15,
    "test": 0.15,
}
