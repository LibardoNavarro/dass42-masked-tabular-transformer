"""Motor reproducible de enmascaramiento para encuestas incompletas (DASS-42).

CONVENCIÓN ÚNICA EN TODO EL PROYECTO:
    mask[i, j] == True  -> El ítem j del participante i está OCULTO / ENMASCARADO (faltante).
    mask[i, j] == False -> El ítem j del participante i está OBSERVADO (visible para el modelo).

Escenarios de evaluación compartidos (12 en total):
  1. MCAR (omisión aleatoria uniforme por persona):
     - mcar_20  (8/42  = 19.0% oculto)
     - mcar_40  (17/42 = 40.5% oculto)
     - mcar_60  (25/42 = 59.5% oculto)
     - mcar_75  (32/42 = 76.2% oculto)
  2. Abandono temprano realista (Survey Dropout usando el orden real Q1I..Q42I):
     - dropout_k30 (responde primeras 30 preguntas vistas -> 12/42 = 28.6% oculto)
     - dropout_k20 (responde primeras 20 preguntas vistas -> 22/42 = 52.4% oculto)
     - dropout_k14 (responde primeras 14 preguntas vistas -> 28/42 = 66.7% oculto)
     - dropout_k10 (responde primeras 10 preguntas vistas -> 32/42 = 76.2% oculto)
  3. Omisión por bloque / subescala (prueba transferencia entre constructos):
     - block_dep_100  (oculta los 14 ítems de Depresión -> 33.3% oculto)
     - block_anx_100  (oculta los 14 ítems de Ansiedad  -> 33.3% oculto)
     - block_str_100  (oculta los 14 ítems de Estrés    -> 33.3% oculto)
     - block_mixed_70 (oculta 10/14 de una subescala al azar + 8/28 de las otras dos -> 42.9% oculto)
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple
import numpy as np

from .constants import (
    SEED,
    PROCESSED_DIR,
    DEP_IDX,
    ANX_IDX,
    STR_IDX,
)

MASK_SCENARIOS = [
    "mcar_20",
    "mcar_40",
    "mcar_60",
    "mcar_75",
    "dropout_k30",
    "dropout_k20",
    "dropout_k14",
    "dropout_k10",
    "block_dep_100",
    "block_anx_100",
    "block_str_100",
    "block_mixed_70",
]

# Rejilla densa complementaria para trazar la curva exacta de tolerancia (umbral de 2 puntos).
# Se guarda en `data/processed/eval_masks_curve.npz` SIN modificar `eval_masks.npz`.
CURVE_MASKED_COUNTS = [4, 8, 12, 16, 20, 24, 28, 32, 36]
CURVE_SCENARIOS = (
    [f"curve_mcar_m{m:02d}" for m in CURVE_MASKED_COUNTS]
    + [f"curve_dropout_k{42 - m:02d}" for m in CURVE_MASKED_COUNTS]
)


def _make_mcar_mask(n_rows: int, n_items: int, n_masked: int, rng: np.random.Generator) -> np.ndarray:
    """Genera máscara MCAR con exactamente `n_masked` ítems ocultos por fila."""
    mask = np.zeros((n_rows, n_items), dtype=bool)
    # Vectorizado mediante argsort de ruido uniforme por fila (rápido y determinista)
    noise = rng.random((n_rows, n_items))
    idx = np.argpartition(noise, n_masked, axis=1)[:, :n_masked]
    rows = np.arange(n_rows)[:, None]
    mask[rows, idx] = True
    return mask


def _make_dropout_mask(qi_order: np.ndarray, k_observed: int) -> np.ndarray:
    """Simula abandono tras ver las primeras `k_observed` preguntas reales (Q#I <= k).

    Como `Q#I` contiene la posición real (1..42) en que el encuestado vio cada ítem,
    los ítems con `Q#I > k_observed` quedan ocultos (True).
    """
    return qi_order > k_observed


def _make_subscale_block_mask(n_rows: int, n_items: int, subscale_idx: list[int]) -> np.ndarray:
    """Oculta completamente una subescala de 14 ítems."""
    mask = np.zeros((n_rows, n_items), dtype=bool)
    mask[:, subscale_idx] = True
    return mask


def _make_mixed_block_mask(n_rows: int, n_items: int, rng: np.random.Generator) -> np.ndarray:
    """Por cada fila, elige 1 subescala al azar y oculta 10/14 (71%) + 8/28 (29%) del resto."""
    subscales = [np.array(DEP_IDX), np.array(ANX_IDX), np.array(STR_IDX)]
    all_idx = np.arange(n_items)
    mask = np.zeros((n_rows, n_items), dtype=bool)
    chosen_sub = rng.integers(0, 3, size=n_rows)

    for s_id, sub_idx in enumerate(subscales):
        row_ids = np.where(chosen_sub == s_id)[0]
        if len(row_ids) == 0:
            continue
        other_idx = np.setdiff1d(all_idx, sub_idx)

        # Ocultar 10 de los 14 ítems de la subescala elegida
        noise_sub = rng.random((len(row_ids), len(sub_idx)))
        pick_sub = np.argpartition(noise_sub, 10, axis=1)[:, :10]
        mask[row_ids[:, None], sub_idx[pick_sub]] = True

        # Ocultar 8 de los 28 ítems restantes
        noise_oth = rng.random((len(row_ids), len(other_idx)))
        pick_oth = np.argpartition(noise_oth, 8, axis=1)[:, :8]
        mask[row_ids[:, None], other_idx[pick_oth]] = True

    return mask


def generate_eval_masks(
    qi_order: np.ndarray,
    seed: int = SEED,
    split_tag: str = "test",
) -> Dict[str, np.ndarray]:
    """Genera el conjunto completo de 12 máscaras congeladas para un split (val o test).

    Parámetros
    ----------
    qi_order : np.ndarray de forma (N, 42)
        Orden real de presentación de las preguntas (valores 1..42 por fila).
    seed : int
        Semilla base. Se combina con `split_tag` para que `val` y `test` tengan
        flujos aleatorios independientes y reproducibles.
    split_tag : str
        Etiqueta del split ("val" o "test").

    Retorna
    -------
    dict[str, np.ndarray]
        Diccionario `{nombre_escenario: mask_bool_(N, 42)}`.
    """
    n_rows, n_items = qi_order.shape
    assert n_items == 42, f"Se esperaban 42 columnas en qi_order, se recibieron {n_items}"

    # Semilla determinista independiente por split
    offset = 1000 if split_tag == "val" else 2000 if split_tag == "test" else 3000
    rng = np.random.default_rng(seed + offset)

    masks: Dict[str, np.ndarray] = {}

    # 1. MCAR (exact k items hidden per participant)
    masks["mcar_20"] = _make_mcar_mask(n_rows, n_items, n_masked=round(0.20 * n_items), rng=rng)  # 8/42
    masks["mcar_40"] = _make_mcar_mask(n_rows, n_items, n_masked=round(0.40 * n_items), rng=rng)  # 17/42
    masks["mcar_60"] = _make_mcar_mask(n_rows, n_items, n_masked=round(0.60 * n_items), rng=rng)  # 25/42
    masks["mcar_75"] = _make_mcar_mask(n_rows, n_items, n_masked=round(0.75 * n_items), rng=rng)  # 32/42

    # 2. Abandono temprano realista (Survey Dropout según orden real Q#I)
    masks["dropout_k30"] = _make_dropout_mask(qi_order, k_observed=30)
    masks["dropout_k20"] = _make_dropout_mask(qi_order, k_observed=20)
    masks["dropout_k14"] = _make_dropout_mask(qi_order, k_observed=14)
    masks["dropout_k10"] = _make_dropout_mask(qi_order, k_observed=10)

    # 3. Omisión por bloques / subescala
    masks["block_dep_100"] = _make_subscale_block_mask(n_rows, n_items, DEP_IDX)
    masks["block_anx_100"] = _make_subscale_block_mask(n_rows, n_items, ANX_IDX)
    masks["block_str_100"] = _make_subscale_block_mask(n_rows, n_items, STR_IDX)
    masks["block_mixed_70"] = _make_mixed_block_mask(n_rows, n_items, rng=rng)

    # Verificaciones de integridad
    for name, m in masks.items():
        assert m.shape == (n_rows, 42) and m.dtype == np.bool_, f"Máscara inválida en {name}"
        assert not m.all(axis=1).any(), f"Fila 100% enmascarada detectada en {name}"
        assert m.any(axis=1).all(), f"Fila sin enmascarar detectada en {name}"

    return masks


def save_eval_masks(
    val_masks: Dict[str, np.ndarray],
    test_masks: Dict[str, np.ndarray],
    out_path: Path = PROCESSED_DIR / "eval_masks.npz",
) -> Path:
    """Guarda las máscaras congeladas de `val` y `test` en un solo archivo `.npz` comprimido."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {}
    for name, m in val_masks.items():
        payload[f"val__{name}"] = m.astype(np.bool_)
    for name, m in test_masks.items():
        payload[f"test__{name}"] = m.astype(np.bool_)
    np.savez_compressed(out_path, **payload)
    return out_path


def load_eval_masks(
    split: str = "test",
    path: Path = PROCESSED_DIR / "eval_masks.npz",
) -> Dict[str, np.ndarray]:
    """Carga las 12 máscaras congeladas de un split ('val' o 'test').

    Ejemplo de uso (Integrantes 2, 3, 4 y 5):
        >>> masks = load_eval_masks("test")
        >>> m_40 = masks["mcar_40"]   # shape (N_test, 42), True = oculto
    """
    assert split in ("val", "test"), f"split debe ser 'val' o 'test', no {split!r}"
    prefix = f"{split}__"
    with np.load(path) as data:
        return {k[len(prefix):]: data[k].astype(bool) for k in data.files if k.startswith(prefix)}


def sample_training_masks(
    batch_size: int,
    rng: np.random.Generator,
    n_items: int = 42,
    min_rate: float = 0.15,
    max_rate: float = 0.75,
    p_block: float = 0.15,
    qi_batch: Optional[np.ndarray] = None,
    p_dropout: float = 0.15,
) -> np.ndarray:
    """Genera máscaras dinámicas durante el entrenamiento (Fase 1 y Fase 2).

    Mezcla tres patrones para que el modelo aprenda robustez general:
      - MCAR con tasa muestreada por fila p ~ Uniform(min_rate, max_rate)
      - Bloque de subescala (con probabilidad `p_block`)
      - Abandono secuencial según `qi_batch` (con probabilidad `p_dropout` si se pasa `qi_batch`)

    Retorna `mask` de forma `(batch_size, 42)` con `True = oculto`, garantizando
    al menos 1 ítem visible y 1 ítem oculto por fila.
    """
    mask = np.zeros((batch_size, n_items), dtype=bool)
    u = rng.random(batch_size)
    subscales = [DEP_IDX, ANX_IDX, STR_IDX]

    eff_p_dropout = p_dropout if qi_batch is not None else 0.0

    for i in range(batch_size):
        if u[i] < eff_p_dropout:
            # Abandono secuencial entre 8 y 35 preguntas observadas
            k_obs = int(rng.integers(8, 36))
            mask[i] = qi_batch[i] > k_obs
        elif u[i] < eff_p_dropout + p_block:
            # Bloque de una subescala completa o parcial (70%-100%) + ruido leve
            sub = subscales[int(rng.integers(0, 3))]
            sub_rate = rng.uniform(0.70, 1.0)
            k_sub = max(1, int(round(sub_rate * len(sub))))
            chosen = rng.choice(sub, size=k_sub, replace=False)
            mask[i, chosen] = True
            # Pequeña omisión adicional aleatoria en el resto
            extra_p = rng.uniform(0.0, 0.25)
            extra = rng.random(n_items) < extra_p
            mask[i] |= extra
            if mask[i].all():
                mask[i, int(rng.integers(0, n_items))] = False
        else:
            # MCAR con tasa dinámica por muestra
            rate = rng.uniform(min_rate, max_rate)
            k_mask = int(np.clip(round(rate * n_items), 1, n_items - 1))
            chosen = rng.choice(n_items, size=k_mask, replace=False)
            mask[i, chosen] = True

    return mask


def apply_mask_to_qa(
    qa_values: np.ndarray,
    mask: np.ndarray,
    fill_value: float = np.nan,
) -> np.ndarray:
    """Aplica una máscara booleana (`True = oculto`) a una matriz `Q#A` de forma `(N, 42)`.

    Útil tanto para baselines clásicos (`fill_value=np.nan`) como para tokens
    enteros en PyTorch (`fill_value=-1` o `fill_value=4` como ID de `[MASK]`).
    """
    dtype = np.float32 if (isinstance(fill_value, float) and np.isnan(fill_value)) else qa_values.dtype
    out = qa_values.astype(dtype, copy=True)
    out[mask] = fill_value
    return out


def generate_curve_masks(
    qi_order: np.ndarray,
    seed: int = SEED,
    split_tag: str = "test",
) -> Dict[str, np.ndarray]:
    """Genera la rejilla densa de 18 máscaras para la curva de tolerancia (4..36 ítems ocultos).

    Cubre 9 niveles de omisión aleatoria (`curve_mcar_m04`..`m36`) y 9 niveles
    equivalentes de abandono temprano por orden real `Q#I` (`curve_dropout_k38`..`k06`),
    usando una semilla determinista independiente de `eval_masks.npz`.
    """
    n_rows, n_items = qi_order.shape
    assert n_items == 42, f"Se esperaban 42 columnas en qi_order, se recibieron {n_items}"

    offset = 5000 if split_tag == "val" else 6000 if split_tag == "test" else 7000
    rng = np.random.default_rng(seed + offset)

    masks: Dict[str, np.ndarray] = {}
    for m_hidden in CURVE_MASKED_COUNTS:
        masks[f"curve_mcar_m{m_hidden:02d}"] = _make_mcar_mask(n_rows, n_items, n_masked=m_hidden, rng=rng)
    for m_hidden in CURVE_MASKED_COUNTS:
        k_obs = n_items - m_hidden
        masks[f"curve_dropout_k{k_obs:02d}"] = _make_dropout_mask(qi_order, k_observed=k_obs)

    for name, m in masks.items():
        assert m.shape == (n_rows, 42) and m.dtype == np.bool_
        assert not m.all(axis=1).any() and m.any(axis=1).all()
    return masks


def save_curve_masks(
    val_masks: Dict[str, np.ndarray],
    test_masks: Dict[str, np.ndarray],
    out_path: Path = PROCESSED_DIR / "eval_masks_curve.npz",
) -> Path:
    """Guarda la rejilla densa en `data/processed/eval_masks_curve.npz` (archivo aparte)."""
    return save_eval_masks(val_masks, test_masks, out_path=out_path)


def load_curve_masks(
    split: str = "test",
    path: Path = PROCESSED_DIR / "eval_masks_curve.npz",
) -> Dict[str, np.ndarray]:
    """Carga las 18 máscaras densas de la curva de tolerancia ('val' o 'test')."""
    return load_eval_masks(split=split, path=path)


if __name__ == "__main__":
    from .data_pipeline import load_processed_splits

    va_qi = load_processed_splits("val")["qi"]
    te_qi = load_processed_splits("test")["qi"]
    out = save_curve_masks(
        generate_curve_masks(va_qi, seed=SEED, split_tag="val"),
        generate_curve_masks(te_qi, seed=SEED, split_tag="test"),
    )
    print(f"Rejilla densa guardada en {out} ({len(CURVE_SCENARIOS)} escenarios para val y test).")
