"""Análisis de generalización y sobreajuste de la Fase 1 (solo inferencia, sin reentrenar).

Responde, con los modelos ya guardados en `runs/pretrain/`, cuatro preguntas:

1. Brecha de generalización: ¿cuánto mejor rinde el modelo sobre filas de `train`
   (que vio al entrenar) que sobre `val` (que no vio)? Se evalúa el mismo modelo,
   en modo de inferencia, con máscaras del mismo tipo en ambos conjuntos.
2. Evolución del sobreajuste: cómo cambian la pérdida de entrenamiento y la de
   validación en las épocas anteriores y posteriores a la mejor época, a partir
   del historial guardado (`history.jsonl`). Los pesos de la última época no se
   pueden evaluar: en una corrida completa, `last.pt` contiene los pesos del
   mejor modelo (véase `epoch_trend`).
3. Capacidad y tamaño de datos: la brecha para las configuraciones más grandes y
   para las corridas entrenadas con una fracción de `train`.
4. Estabilidad entre subgrupos de `val`: error por género, lengua materna, edad
   y nivel de severidad real.

Diseño de la comparación `train` frente a `val`
-----------------------------------------------
- Las filas de `train` se evalúan en subconjuntos disjuntos del mismo tamaño que
  `val`, elegidos con una permutación fija. Usar varios subconjuntos da la
  variación que cabe esperar entre dos muestras de ese tamaño, que es la vara
  con la que se juzga si la diferencia con `val` es apreciable.
- Las máscaras de `train` se generan en memoria con `generate_eval_masks`
  (mismo procedimiento que las de `val`, flujo aleatorio propio). No se guardan
  ni se modifica `data/processed/`.
- El prorrateo se calcula en los mismos conjuntos como control: no aprende nada,
  así que su error solo cambia si las muestras difieren en dificultad.

Los resultados se guardan en `runs/analysis/generalizacion.json` y se reutilizan:
una corrida ya evaluada no se vuelve a evaluar. Nunca se carga `test`.

Uso:
    python3 -m src.generalization            # calcula lo que falte y guarda
    python3 -m src.generalization --force    # recalcula todo
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch

from .constants import SEED
from .data_pipeline import load_processed_splits, prorate_subscale_scores, reconstruct_subscale_scores
from .features import build_features
from .masking import MASK_SCENARIOS, generate_eval_masks, load_eval_masks
from .predict import evaluate_scenarios, load_run_model
from .pretrain_analysis import FAMILIES, hidden_subscale_ids
from .runs import RUNS_ROOT, atomic_write_json, mae_hidden_mean, read_json

ANALYSIS_PATH = RUNS_ROOT / "analysis" / "generalizacion.json"
ANALYSIS_VERSION = 2
TABLES_VERSION = 2      # versión de las tablas por subgrupo y severidad (se recalculan si cambia)
MAX_TRAIN_SUBSETS = 4
SEVERITY_LABELS = ["Normal", "Leve", "Moderado", "Severo", "Extremadamente severo"]


# --------------------------------------------------------------------------- #
# Conjuntos de evaluación
# --------------------------------------------------------------------------- #

def subset_features(feats: Dict[str, np.ndarray], rows: np.ndarray) -> Dict[str, np.ndarray]:
    """Filas `rows` de un diccionario de entradas."""
    return {k: v[rows] for k, v in feats.items()}


def train_eval_rows(n_seen: int, n_per_subset: int, seed: int = SEED) -> List[np.ndarray]:
    """Subconjuntos disjuntos de las primeras `n_seen` filas de `train`.

    `n_seen` es el número de filas con las que se entrenó la corrida (todas, o
    las primeras N si se usó `limit_train`). Si hay menos filas que
    `n_per_subset` se devuelve un único subconjunto con todas.
    """
    if n_seen <= n_per_subset:
        return [np.arange(n_seen)]
    perm = np.random.default_rng([seed, n_seen]).permutation(n_seen)
    k = min(MAX_TRAIN_SUBSETS, n_seen // n_per_subset)
    return [np.sort(perm[i * n_per_subset : (i + 1) * n_per_subset]) for i in range(k)]


def _family_values(scenarios: Dict[str, Dict], key: str) -> Dict[str, float]:
    """Promedio por familia de escenarios, solo sobre subescalas con ítems ocultos."""
    out: Dict[str, float] = {}
    for fam, names in FAMILIES.items():
        vals = [scenarios[sc][key][k] for sc in names for k in hidden_subscale_ids(sc)]
        out[fam] = float(np.mean(vals))
    return out


def _summarize(scenarios: Dict[str, Dict]) -> Dict[str, Any]:
    """Resumen de una evaluación sobre los 12 escenarios."""
    return {
        "ce": float(np.mean([s["ce"] for s in scenarios.values()])),
        "acc": float(np.mean([s["acc"] for s in scenarios.values()])),
        "mae": mae_hidden_mean(scenarios, "mae"),
        "prorate_mae": mae_hidden_mean(scenarios, "prorate_mae"),
        "mae_family": _family_values(scenarios, "mae"),
        "ce_family": {fam: float(np.mean([scenarios[s]["ce"] for s in names])) for fam, names in FAMILIES.items()},
    }


# --------------------------------------------------------------------------- #
# Evolución por época (desde el historial guardado)
# --------------------------------------------------------------------------- #

def epoch_trend(run_dir, window: int = 12) -> Dict[str, Any]:
    """Pérdida de entrenamiento y de validación antes y después de la mejor época.

    Compara dos ventanas del historial de la corrida: las `window` épocas
    anteriores a la mejor y las posteriores (hasta `window`). La mejor época se
    excluye de ambas, porque es por construcción el mínimo de la validación y
    compararla con cualquier otra época daría siempre una subida.

    `train_ce` se registra durante el entrenamiento (con dropout y máscaras
    nuevas en cada lote), así que su nivel no es comparable con el de `val`;
    sí lo es su cambio entre dos ventanas de la misma corrida.

    No se usan los pesos de la última época porque no se conservaron: al cerrar
    una corrida, el entrenamiento recarga el mejor modelo y vuelve a escribir
    `last.pt`, de modo que en una corrida completa `last.pt` y `best.pt` tienen
    los mismos pesos.
    """
    import json

    run_dir = Path(run_dir)
    with open(run_dir / "history.jsonl", encoding="utf-8") as f:
        hist = [json.loads(line) for line in f if line.strip()]
    best = int(read_json(run_dir / "val_metrics.json")["best_epoch"])

    def mae30(h: Dict[str, Any]) -> float:
        return float(np.mean([h["val_mae"][sc][k] for sc in MASK_SCENARIOS for k in hidden_subscale_ids(sc)]))

    def window_mean(rows: List[Dict[str, Any]]) -> Optional[Dict[str, float]]:
        if not rows:
            return None
        return {
            "train_ce": float(np.mean([h["train_ce"] for h in rows])),
            "val_ce": float(np.mean([h["val_ce_mean"] for h in rows])),
            "val_mae": float(np.mean([mae30(h) for h in rows])),
            "n_epochs": len(rows),
        }

    before = [h for h in hist if best - window <= h["epoch"] < best]
    after = [h for h in hist if best < h["epoch"] <= best + window]
    at_best = next(h for h in hist if h["epoch"] == best)
    return {
        "run_id": run_dir.name, "best_epoch": best, "last_epoch": int(hist[-1]["epoch"]),
        "before": window_mean(before), "after": window_mean(after),
        "at_best": {"train_ce": float(at_best["train_ce"]), "val_ce": float(at_best["val_ce_mean"]), "val_mae": mae30(at_best)},
    }


# --------------------------------------------------------------------------- #
# Brecha train-val de una corrida
# --------------------------------------------------------------------------- #

def evaluate_run(
    run_dir,
    val_set,
    train_feats: Dict[str, np.ndarray],
    train_means: np.ndarray,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """Evalúa el mejor modelo de una corrida sobre `val` y sobre subconjuntos de las filas de `train` que vio."""
    run_dir = Path(run_dir)
    config = read_json(run_dir / "config.json")
    cfg = config["config"] if "config" in config else config
    metrics = read_json(run_dir / "val_metrics.json")
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, info = load_run_model(run_dir, device)
    epoch = int(info["epoch"])

    val_feats, val_masks = val_set
    val_scen = evaluate_scenarios(model, val_feats, val_masks, device, train_subscale_means=train_means)
    val_sum = _summarize(val_scen)

    limit = int(cfg.get("limit_train", 0) or 0)
    n_seen = limit if limit > 0 else len(train_feats["qa"])
    subsets = []
    for rows in train_eval_rows(n_seen, len(val_feats["qa"])):
        feats = subset_features(train_feats, rows)
        masks = generate_eval_masks(feats["qi"], seed=SEED, split_tag="train")
        scen = evaluate_scenarios(model, feats, masks, device, train_subscale_means=train_means)
        subsets.append(_summarize(scen))

    def agg(key: str) -> Dict[str, Optional[float]]:
        vals = np.array([s[key] for s in subsets], dtype=float)
        return {"mean": float(vals.mean()), "sd": float(vals.std(ddof=1)) if len(vals) > 1 else None}

    out = {
        "run_id": run_dir.name,
        "epoch": epoch,
        "best_epoch": int(metrics["best_epoch"]),
        "seed": int(cfg["seed"]),
        "d_model": int(cfg["d_model"]),
        "n_layers": int(cfg["n_layers"]),
        "n_parameters": int(metrics["budget"]["n_parameters"]),
        "limit_train": limit,
        "n_train_seen": n_seen,
        "n_train_subsets": len(subsets),
        "n_train_rows_per_subset": int(min(n_seen, len(val_feats["qa"]))),
        "val": val_sum,
        "train": {
            "ce": agg("ce"), "acc": agg("acc"), "mae": agg("mae"), "prorate_mae": agg("prorate_mae"),
            "mae_family": {fam: float(np.mean([s["mae_family"][fam] for s in subsets])) for fam in FAMILIES},
            "ce_per_subset": [s["ce"] for s in subsets],
            "mae_per_subset": [s["mae"] for s in subsets],
        },
        # Comprobación: la CE de val recalculada aquí debe coincidir con la guardada al entrenar.
        "val_ce_stored": float(metrics["summary"]["ce_mean"]),
    }
    return out


# --------------------------------------------------------------------------- #
# Error por subgrupos de val (desde las predicciones guardadas)
# --------------------------------------------------------------------------- #

def _abs_errors(run_dir, val: Dict[str, np.ndarray], val_masks: Dict[str, np.ndarray]) -> np.ndarray:
    """Error con signo del puntaje por persona: forma (12, N, 3); NaN donde la subescala no tiene ocultos."""
    out = np.full((len(MASK_SCENARIOS), len(val["qa"]), 3), np.nan)
    with np.load(Path(run_dir) / "preds_val.npz") as z:
        assert np.array_equal(z["orig_row_id"], val["orig_row_id"])
        for j, sc in enumerate(MASK_SCENARIOS):
            s_hat = reconstruct_subscale_scores(val["qa"], z[sc].astype(np.float32), val_masks[sc])
            ks = hidden_subscale_ids(sc)
            out[j][:, ks] = (s_hat - val["y_scores"])[:, ks]
    return out


def _prorate_errors(val: Dict[str, np.ndarray], val_masks: Dict[str, np.ndarray], train_means: np.ndarray) -> np.ndarray:
    out = np.full((len(MASK_SCENARIOS), len(val["qa"]), 3), np.nan)
    for j, sc in enumerate(MASK_SCENARIOS):
        s_hat = prorate_subscale_scores(val["qa"], val_masks[sc], train_means)
        ks = hidden_subscale_ids(sc)
        out[j][:, ks] = (s_hat - val["y_scores"])[:, ks]
    return out


def _groupings(val: Dict[str, np.ndarray]) -> Dict[str, List]:
    """Subgrupos de `val`: lista de (etiqueta, máscara booleana de personas)."""
    gender, engnat = val["demo_cat"][:, 0], val["demo_cat"][:, 3]
    age = val["demo_num"][:, 0]
    return {
        "Género (código)": [(f"{int(c)}", gender == c) for c in (1, 2, 3)],
        "Inglés como lengua materna (código)": [(f"{int(c)}", engnat == c) for c in (1, 2)],
        "Edad": [
            ("18 o menos", age <= 18), ("19 a 21", (age >= 19) & (age <= 21)),
            ("22 a 25", (age >= 22) & (age <= 25)), ("26 o más", age >= 26),
        ],
    }


def subgroup_table(run_dirs: Sequence, val, val_masks, train_means) -> List[Dict[str, Any]]:
    """MAE por subgrupo de `val`: media entre semillas del modelo y prorrateo.

    El MAE de cada subgrupo es el promedio de las 30 celdas escenario × subescala
    con ítems ocultos, igual que en el resto del análisis.
    """
    model_err = np.stack([np.abs(_abs_errors(d, val, val_masks)) for d in run_dirs])   # (S, 12, N, 3)
    pro_err = np.abs(_prorate_errors(val, val_masks, train_means))                      # (12, N, 3)
    block_idx = [MASK_SCENARIOS.index(s) for s in FAMILIES["Bloque completo"]]
    rows = []
    for grouping, groups in _groupings(val).items():
        for label, sel in groups:
            sel = np.asarray(sel, dtype=bool)
            per_seed = np.nanmean(np.mean(model_err[:, :, sel, :], axis=2), axis=(1, 2))        # (S,)
            per_seed_blk = np.nanmean(np.mean(model_err[:, block_idx][:, :, sel, :], axis=2), axis=(1, 2))
            rows.append({
                "agrupacion": grouping, "grupo": label, "n": int(sel.sum()),
                "puntaje_medio": float(val["y_scores"][sel].mean()),
                "mae_modelo": float(per_seed.mean()),
                "mae_modelo_sd": float(per_seed.std(ddof=1)) if len(per_seed) > 1 else None,
                "mae_prorrateo": float(np.nanmean(np.mean(pro_err[:, sel, :], axis=1))),
                "mae_modelo_bloque": float(per_seed_blk.mean()),
                "mae_prorrateo_bloque": float(np.nanmean(np.mean(pro_err[block_idx][:, sel, :], axis=1))),
            })
    return rows


def severity_table(run_dirs: Sequence, val, val_masks, train_means) -> List[Dict[str, Any]]:
    """Error y sesgo por nivel de severidad real de la subescala estimada.

    Se separan dos situaciones: los 9 escenarios en los que quedan ítems
    observados de la subescala estimada y los 3 en los que falta entera. En cada
    una se juntan todas las estimaciones persona × subescala con ítems ocultos y
    se agrupan por la severidad real de esa subescala (`y_sev`). El sesgo es el
    error medio con signo (estimado − real).
    """
    model = np.stack([_abs_errors(d, val, val_masks) for d in run_dirs])    # con signo, (S, 12, N, 3)
    pro = _prorate_errors(val, val_masks, train_means)
    sev = val["y_sev"]                                                       # (N, 3)
    rows = []
    families = {
        "Quedan ítems de la subescala (9 escenarios)": [s for s in MASK_SCENARIOS if s not in FAMILIES["Bloque completo"]],
        "Falta la subescala completa (3 escenarios)": list(FAMILIES["Bloque completo"]),
    }
    for fam in families:
        idx = [MASK_SCENARIOS.index(s) for s in families[fam]]
        for level, name in enumerate(SEVERITY_LABELS):
            sel = np.broadcast_to(sev == level, (len(idx),) + sev.shape)    # (E, N, 3)
            m = model[:, idx][:, sel]                                        # (S, n_est)
            p = pro[idx][sel]
            ok = ~np.isnan(p)
            rows.append({
                "familia": fam, "severidad": name,
                "n_estimaciones": int(ok.sum()),
                "mae_modelo": float(np.mean(np.abs(m[:, ok]))),
                "sesgo_modelo": float(np.mean(m[:, ok])),
                "mae_prorrateo": float(np.mean(np.abs(p[ok]))),
                "sesgo_prorrateo": float(np.mean(p[ok])),
            })
    return rows


# --------------------------------------------------------------------------- #
# Orquestación con caché
# --------------------------------------------------------------------------- #

def completed_runs(runs_root: Path = RUNS_ROOT) -> List[Path]:
    """Corridas completas de la Fase 1 (se excluye la corrida de prueba del circuito)."""
    out = []
    for d in sorted((Path(runs_root) / "pretrain").iterdir()):
        status = d / "status.json"
        if not status.exists() or read_json(status).get("state") != "completed":
            continue
        if d.name.endswith("_circuito"):
            continue
        out.append(d)
    return out


def default_gap_runs(runs_root: Path = RUNS_ROOT) -> List[Path]:
    """Corridas para la brecha: configuración base, rejilla de capacidad y curva por tamaño de datos."""
    keep = []
    for d in completed_runs(runs_root):
        cfg = read_json(d / "config.json")
        cfg = cfg["config"] if "config" in cfg else cfg
        is_variant = (not cfg["use_aux"]) or cfg["use_position"] or cfg["p_full_block"] > 0 or cfg["ordinal_lambda"] > 0
        if not is_variant:
            keep.append(d)
    return keep


def load_or_compute(
    runs_root: Path = RUNS_ROOT,
    out_path: Path = ANALYSIS_PATH,
    force: bool = False,
    compute: bool = True,
    verbose: bool = False,
) -> Dict[str, Any]:
    """Devuelve el análisis; evalúa solo las corridas que aún no están en la caché.

    Con `compute=False` solo lee lo guardado (para el cuaderno).
    """
    out_path = Path(out_path)
    cache: Dict[str, Any] = {"version": ANALYSIS_VERSION, "gaps": {}}
    if out_path.exists() and not force:
        loaded = read_json(out_path)
        if loaded.get("version") == ANALYSIS_VERSION:
            cache = loaded
    if not compute:
        return cache

    torch.set_grad_enabled(False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    val_split = load_processed_splits("val")
    train_split = load_processed_splits("train")
    val_feats, train_feats = build_features(val_split), build_features(train_split)
    val_masks = load_eval_masks("val")
    train_means = train_split["y_scores"].mean(axis=0)

    # La lista de corridas se fija una sola vez: si otra corrida termina mientras se evalúa,
    # entra en la siguiente llamada y no a mitad de esta.
    runs = default_gap_runs(runs_root)
    changed = False
    for run_dir in runs:
        best_epoch = int(read_json(run_dir / "val_metrics.json")["best_epoch"])
        key = run_dir.name
        prev = cache["gaps"].get(key)
        if prev is not None and prev["best_epoch"] == best_epoch:
            continue
        t0 = time.time()
        cache["gaps"][key] = evaluate_run(run_dir, (val_feats, val_masks), train_feats, train_means, device)
        changed = True
        if verbose:
            g = cache["gaps"][key]
            print(f"{key} | CE train {g['train']['ce']['mean']:.4f} | CE val {g['val']['ce']:.4f} | {time.time() - t0:.1f} s", flush=True)
        atomic_write_json(out_path, cache)
    cache["trends"] = {d.name: epoch_trend(d) for d in runs}

    base = [d for d in runs
            if cache["gaps"][d.name]["limit_train"] == 0
            and cache["gaps"][d.name]["d_model"] == 64
            and cache["gaps"][d.name]["n_layers"] == 3]
    base_ids = [d.name for d in base]
    if changed or force or cache.get("subgroup_runs") != base_ids or cache.get("tables_version") != TABLES_VERSION:
        cache["subgroup_runs"] = base_ids
        cache["tables_version"] = TABLES_VERSION
        cache["subgroups"] = subgroup_table(base, val_split, val_masks, train_means)
        cache["severity"] = severity_table(base, val_split, val_masks, train_means)
    meta = cache.get("meta", {})
    meta.update({
        "n_val": int(len(val_feats["qa"])),
        "n_train": int(len(train_feats["qa"])),
        "max_train_subsets": MAX_TRAIN_SUBSETS,
        "mask_seed": SEED,
        "train_mask_split_tag": "train",
    })
    if changed or "device" not in meta:
        meta["device"] = str(device)      # dispositivo de la última llamada que evaluó algún modelo
    cache["meta"] = meta
    atomic_write_json(out_path, cache)
    return cache


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Análisis de generalización de la Fase 1 (solo inferencia)")
    p.add_argument("--force", action="store_true", help="recalcular todo aunque exista la caché")
    args = p.parse_args(argv)
    res = load_or_compute(force=args.force, verbose=True)
    print(f"{len(res['gaps'])} evaluaciones guardadas en {ANALYSIS_PATH}")


if __name__ == "__main__":
    main()
