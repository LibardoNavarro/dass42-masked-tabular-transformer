"""Construcción de entradas (fichas) para los modelos neuronales (Integrantes 3 y 4).

Convierte los arreglos congelados del Integrante 1 (`load_processed_splits`) en
arreglos enteros y reales listos para PyTorch, sin modificar ni regenerar datos.

Reglas del contrato (`README_INTEGRANTE_1.md`) que este módulo respeta:
  - Solo lee `data/processed/` mediante `load_processed_splits`; nunca los CSV.
  - Los estadísticos de estandarización provienen de `dataset_metadata.json`,
    calculados únicamente sobre `train`.
  - No expone `Q#E` ni metadatos (`country`, `screensize`, ...) como entradas.
  - `Q#I` (orden de presentación) se entrega aparte: solo lo usan el muestreador
    de máscaras de entrenamiento y la variante declarada con posición.

Codificación de faltantes: el código `0` significa "faltante" en TIPI y en las
variables categóricas; en las numéricas se entrega una bandera booleana.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

import numpy as np

from .constants import PROCESSED_DIR, DEMO_CAT_COLS, DEMO_NUM_COLS, TIPI_COLS
from .data_pipeline import load_processed_splits

N_ITEMS = 42                 # ítems DASS-42
N_CLASSES = 4                # respuestas 0..3
MASK_TOKEN = 4               # identificador de [MASK] (contrato del Integrante 1)
N_TIPI = len(TIPI_COLS)      # 10
N_DEMO_CAT = len(DEMO_CAT_COLS)   # 5
N_DEMO_NUM = len(DEMO_NUM_COLS)   # 2
TIPI_VOCAB = 8               # 0 = faltante, 1..7 = respuesta

# Número de códigos por variable categórica, incluido el 0 = faltante.
# Rangos válidos definidos en `src/data_pipeline.py` (gender 1..3, education 1..4,
# urban 1..3, engnat 1..2, married 1..3).
DEMO_CAT_VOCAB = {"gender": 4, "education": 5, "urban": 4, "engnat": 3, "married": 4}


def load_train_reference_stats(path: Path = PROCESSED_DIR / "dataset_metadata.json") -> Dict[str, np.ndarray]:
    """Media y desviación de las variables numéricas, calculadas solo sobre `train`."""
    with open(path, encoding="utf-8") as f:
        ref = json.load(f)["train_only_reference_stats"]
    mean = np.array([ref["demo_num_mean"][c] for c in DEMO_NUM_COLS], dtype=np.float32)
    std = np.array([ref["demo_num_std"][c] for c in DEMO_NUM_COLS], dtype=np.float32)
    return {"mean": mean, "std": std}


def build_features(split: Dict[str, np.ndarray], ref_stats: Dict[str, np.ndarray] | None = None) -> Dict[str, np.ndarray]:
    """Convierte un split congelado en entradas numéricas para los modelos.

    Retorna un diccionario con:
      qa               (N, 42) int64 en 0..3      respuestas reales (objetivo y entrada observada)
      qi               (N, 42) int64 en 1..42     orden de presentación (no es entrada del modelo base)
      tipi             (N, 10) int64 en 0..7      0 = faltante
      demo_cat         (N, 5)  int64              0 = faltante
      demo_num         (N, 2)  float32            estandarizado con `train`; faltante -> 0.0
      demo_num_missing (N, 2)  bool               True = faltante
      y_scores         (N, 3)  float32            puntajes reales por subescala (solo para métricas)
      orig_row_id      (N,)    int64              identificador de fila para trazabilidad
    """
    if ref_stats is None:
        ref_stats = load_train_reference_stats()

    tipi_raw = split["tipi"]
    tipi = np.where(np.isnan(tipi_raw), 0, tipi_raw).astype(np.int64)

    cat_raw = split["demo_cat"]
    demo_cat = np.where(np.isnan(cat_raw), 0, cat_raw).astype(np.int64)

    num_raw = split["demo_num"].astype(np.float32)
    num_missing = np.isnan(num_raw)
    demo_num = (num_raw - ref_stats["mean"]) / ref_stats["std"]
    demo_num = np.where(num_missing, 0.0, demo_num).astype(np.float32)

    feats = {
        "qa": split["qa"].astype(np.int64),
        "qi": split["qi"].astype(np.int64),
        "tipi": tipi,
        "demo_cat": demo_cat,
        "demo_num": demo_num,
        "demo_num_missing": num_missing,
        "y_scores": split["y_scores"].astype(np.float32),
        "orig_row_id": split["orig_row_id"].astype(np.int64),
    }
    assert feats["qa"].min() >= 0 and feats["qa"].max() <= 3
    assert feats["tipi"].min() >= 0 and feats["tipi"].max() < TIPI_VOCAB
    for j, name in enumerate(DEMO_CAT_COLS):
        assert demo_cat[:, j].max() < DEMO_CAT_VOCAB[name], f"Código fuera de rango en {name}"
    return feats


def load_features(split_name: str) -> Dict[str, np.ndarray]:
    """Atajo: carga un split congelado y construye sus entradas.

    `test` no debe usarse en entrenamiento ni en selección; la exportación de
    predicciones sobre `test` exige una bandera explícita en `src/predict.py`.
    """
    return build_features(load_processed_splits(split_name))
