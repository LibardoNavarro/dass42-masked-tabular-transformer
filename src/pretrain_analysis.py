"""Cálculos de análisis de la Fase 1 a partir de `runs/` (sin reentrenar).

Funciones pequeñas que usa el cuaderno `notebooks/03_...ipynb` para construir sus
tablas. Solo leen artefactos guardados (`val_metrics.json`, `preds_val.npz`,
`config.json`) y los datos de `val`; nunca cargan `test`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np

from .constants import DEP_IDX, ANX_IDX, STR_IDX
from .data_pipeline import prorate_subscale_scores, reconstruct_subscale_scores
from .masking import MASK_SCENARIOS
from .runs import RUNS_ROOT, PretrainConfig, make_run_id, read_json

SUBSCALES = ["dep", "anx", "str"]
SUBSCALE_INDEX = [DEP_IDX, ANX_IDX, STR_IDX]

# Familias de escenarios y qué subescalas tienen ítems ocultos en cada escenario.
FAMILIES = {
    "MCAR": ["mcar_20", "mcar_40", "mcar_60", "mcar_75"],
    "Abandono": ["dropout_k30", "dropout_k20", "dropout_k14", "dropout_k10"],
    "Bloque completo": ["block_dep_100", "block_anx_100", "block_str_100"],
    "Bloque mixto": ["block_mixed_70"],
}
_BLOCK_HIDDEN = {"block_dep_100": [0], "block_anx_100": [1], "block_str_100": [2]}


def hidden_subscale_ids(scenario: str) -> List[int]:
    """Índices de las subescalas con ítems ocultos en el escenario (0=dep, 1=anx, 2=str)."""
    return _BLOCK_HIDDEN.get(scenario, [0, 1, 2])


def run_dirs_for(seeds: Iterable[int], runs_root: Path = RUNS_ROOT, **config) -> List[Path]:
    """Carpetas de las corridas con la configuración dada, una por semilla."""
    out = []
    for s in seeds:
        rid = make_run_id(PretrainConfig(seed=s, **config))
        out.append(Path(runs_root) / "pretrain" / rid)
    return out


def load_all_metrics(run_dirs: Sequence[Path]) -> List[Dict]:
    return [read_json(Path(d) / "val_metrics.json") for d in run_dirs]


def mae_matrix(run_dirs: Sequence[Path], key: str = "mae") -> np.ndarray:
    """MAE por corrida, escenario y subescala: forma (n_corridas, 12, 3).

    Las subescalas sin ítems ocultos (escenarios de bloque completo) quedan en NaN
    para que no entren en ningún promedio.
    """
    metrics = load_all_metrics(run_dirs)
    out = np.full((len(metrics), len(MASK_SCENARIOS), 3), np.nan)
    for i, m in enumerate(metrics):
        for j, sc in enumerate(MASK_SCENARIOS):
            for k in hidden_subscale_ids(sc):
                out[i, j, k] = m["scenarios"][sc][key][k]
    return out


def family_means(mae: np.ndarray) -> Dict[str, np.ndarray]:
    """Promedio del MAE por familia de escenarios para cada corrida: {familia: (n_corridas,)}."""
    out = {}
    for fam, scenarios in FAMILIES.items():
        idx = [MASK_SCENARIOS.index(s) for s in scenarios]
        out[fam] = np.nanmean(mae[:, idx, :], axis=(1, 2))
    out["Todos"] = np.nanmean(mae, axis=(1, 2))
    return out


def mean_sd(x: np.ndarray, axis: int = 0):
    """Media y desviación estándar muestral (ddof=1) a lo largo de las corridas."""
    x = np.asarray(x, dtype=float)
    sd = np.std(x, axis=axis, ddof=1) if x.shape[axis] > 1 else np.full(np.mean(x, axis=axis).shape, np.nan)
    return np.mean(x, axis=axis), sd


def global_prorate_scores(qa_true: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Prorrateo global (referencia adicional): media de TODOS los ítems observados de la persona.

    Cada ítem oculto se imputa con la media de las respuestas observadas de la
    misma persona, sin importar la subescala. A diferencia del prorrateo por
    subescala, sigue definido cuando una subescala completa está oculta.
    """
    obs = ~mask
    person_mean = (qa_true * obs).sum(axis=1) / np.maximum(obs.sum(axis=1), 1)
    expected = np.repeat(person_mean[:, None], qa_true.shape[1], axis=1)
    return reconstruct_subscale_scores(qa_true, expected, mask)


def within_threshold_table(
    run_dir: Path,
    val: Dict[str, np.ndarray],
    val_masks: Dict[str, np.ndarray],
    train_subscale_means: np.ndarray,
    threshold: float = 2.0,
) -> List[Dict]:
    """Por escenario: MAE y porcentaje de estimaciones con error absoluto <= umbral, por método.

    Métodos: modelo (desde `preds_val.npz`), prorrateo por subescala y prorrateo
    global. Se promedia solo sobre las subescalas con ítems ocultos.

    Los campos `pct2_*` son el porcentaje de estimaciones persona × subescala
    (solo subescalas con ítems ocultos) cuyo error absoluto es <= umbral. En los
    escenarios `block_*_100` coincide con el porcentaje de personas, porque solo
    hay una subescala oculta.
    """
    rows = []
    with np.load(Path(run_dir) / "preds_val.npz") as z:
        assert np.array_equal(z["orig_row_id"], val["orig_row_id"])
        for sc in MASK_SCENARIOS:
            mask = val_masks[sc]
            ks = hidden_subscale_ids(sc)
            y = val["y_scores"][:, ks]
            est = {
                "modelo": reconstruct_subscale_scores(val["qa"], z[sc].astype(np.float32), mask)[:, ks],
                "prorrateo": prorate_subscale_scores(val["qa"], mask, train_subscale_means)[:, ks],
                "prorrateo_global": global_prorate_scores(val["qa"], mask)[:, ks],
            }
            row = {"escenario": sc, "ocultos": float(mask.sum(axis=1).mean())}
            for name, s_hat in est.items():
                err = np.abs(s_hat - y)
                row[f"mae_{name}"] = float(err.mean())
                row[f"pct2_{name}"] = float(100.0 * (err <= threshold).mean())
            rows.append(row)
    return rows


def attention_block_summary(att: np.ndarray, n_items: int = 42) -> Dict[str, float]:
    """Atención media ítem->ítem dentro de la misma subescala y hacia otras subescalas.

    Se informa la atención media por ítem destino (para descontar que hay 13
    destinos de la misma subescala y 28 de las otras), excluyendo la diagonal,
    y la fracción total de atención que los ítems DASS dan a fichas auxiliares.
    """
    a = att[:n_items, :n_items]
    sub = np.zeros(n_items, dtype=int)
    for k, idx in enumerate(SUBSCALE_INDEX):
        sub[idx] = k
    same = sub[:, None] == sub[None, :]
    off_diag = ~np.eye(n_items, dtype=bool)
    out = {
        "misma_subescala": float(a[same & off_diag].mean()),
        "otra_subescala": float(a[~same].mean()),
        "diagonal": float(np.diag(a).mean()),
        "uniforme": 1.0 / att.shape[1],
    }
    if att.shape[1] > n_items:
        out["hacia_auxiliares_total"] = float(att[:n_items, n_items:].sum(axis=1).mean())
    return out


def attention_block_matrix(att: np.ndarray, n_items: int = 42) -> np.ndarray:
    """Atención media por ítem destino entre subescalas: matriz 3 × 3.

    La fila es la subescala del ítem que consulta y la columna la del ítem
    atendido (orden Depresión, Ansiedad, Estrés). Se excluye la diagonal del mapa
    (la atención de un ítem a sí mismo).
    """
    a = np.array(att[:n_items, :n_items], dtype=float)
    np.fill_diagonal(a, np.nan)
    out = np.zeros((3, 3))
    for i, rows in enumerate(SUBSCALE_INDEX):
        for j, cols in enumerate(SUBSCALE_INDEX):
            out[i, j] = np.nanmean(a[np.ix_(rows, cols)])
    return out


def epoch_noise_by_family(run_dir: Path, last_n: int = 25) -> Dict[str, float]:
    """Desviación del MAE por familia entre las últimas `last_n` épocas de una corrida.

    Mide cuánto cambia el error del puntaje de una época a la siguiente cuando el
    entrenamiento ya está en su meseta: es el ruido que introduce la elección de
    la época de parada, y sirve de vara para juzgar diferencias pequeñas.
    """
    import json

    with open(Path(run_dir) / "history.jsonl", encoding="utf-8") as f:
        hist = [json.loads(line) for line in f if line.strip()][-last_n:]
    per_epoch = {fam: [] for fam in list(FAMILIES) + ["Todos"]}
    for h in hist:
        cells = {sc: [h["val_mae"][sc][k] for k in hidden_subscale_ids(sc)] for sc in MASK_SCENARIOS}
        for fam, names in FAMILIES.items():
            per_epoch[fam].append(np.mean([v for sc in names for v in cells[sc]]))
        per_epoch["Todos"].append(np.mean([v for sc in MASK_SCENARIOS for v in cells[sc]]))
    return {fam: float(np.std(v, ddof=1)) for fam, v in per_epoch.items()}
