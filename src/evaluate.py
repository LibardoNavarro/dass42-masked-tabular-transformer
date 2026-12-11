"""Evaluador unificado, rigor estadístico y análisis de atención (Integrante 5).

Este módulo centraliza la comparación honesta entre todos los modelos del
proyecto sobre los mismos participantes y las mismas máscaras congeladas:
  - Métrica principal: MAE del puntaje total (0–42) frente al umbral de 2,0 pts.
  - Métricas co-primarias clínicas: % de cambio de categoría (`classify_predicted_scores`),
    Macro-F1 de severidad (5 clases) y PR-AUC / F1 de riesgo clínico alto.
  - Curva de tolerancia densa sobre `eval_masks_curve.npz` (4..36 ítems ocultos).
  - Rigor estadístico: bootstrap pareado (1 000 réplicas, IC 95 %, SEED=42) y
    corrección por comparaciones múltiples (Holm-Bonferroni).
  - Métricas mecanísticas por ítem (solo celdas ocultas): MAE ordinal, Macro-F1 y QWK.
  - Análisis por subgrupos demográficos (país, género, edad) y sesgo por severidad.
  - Análisis de atención promediado sobre 5 semillas (con advertencia explícita de
    que mayor peso de atención NO prueba causalidad clínica).

Reglas estrictas respetadas:
  - `test` está bloqueado por defecto (`allow_test=False`). Solo se ejecuta una
    única vez al cierre del proyecto cuando Partes 2 y 4 congelen sus modelos en `val`.
  - Nunca modifica `data/processed/` ni reentrena modelos.
  - Al agregar por escenario × subescala excluye siempre las 6 celdas triviales de
    `block_*_100` donde el error es 0 por construcción (promedia solo 30 celdas).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.metrics import average_precision_score, cohen_kappa_score, f1_score

from .constants import (
    ANX_IDX,
    DEP_IDX,
    PROCESSED_DIR,
    PROJECT_ROOT,
    SEED,
    STR_IDX,
    SUBSCALE_NAMES,
    SEVERITY_LABELS,
)
from .data_pipeline import (
    classify_predicted_scores,
    load_processed_splits,
    prorate_subscale_scores,
    reconstruct_subscale_scores,
)
from .masking import (
    CURVE_MASKED_COUNTS,
    CURVE_SCENARIOS,
    MASK_SCENARIOS,
    apply_mask_to_qa,
    load_curve_masks,
    load_eval_masks,
)
from .pretrain_analysis import FAMILIES, global_prorate_scores, hidden_subscale_ids

EVAL_DIR = PROJECT_ROOT / "runs" / "eval"
CLINICAL_THRESHOLD = 2.0

# Registro declarativo completo (Partes 1, 2, 3 y 4 integradas):
# Incluye prorrateo, los 6 modelos clásicos de Parte 2 (`baselines_clasicos.joblib`),
# el MLP con máscara (5 semillas, Parte 4), el Tabular Transformer Fase 1 (Parte 3)
# y el Tabular Transformer Fase 2 con ajuste fino orientado al puntaje (3 semillas, Parte 4).
DEFAULT_MODEL_REGISTRY: Dict[str, Dict[str, Any]] = {
    "moda": {
        "label": "Moda (Parte 2)",
        "kind": "baselines_joblib",
        "baseline_name": "Moda",
    },
    "mediana": {
        "label": "Mediana (Parte 2)",
        "kind": "baselines_joblib",
        "baseline_name": "Mediana",
    },
    "prorrateo_subescala": {
        "label": "Prorrateo (subescala)",
        "kind": "prorate_subscale",
    },
    "prorrateo_global": {
        "label": "Prorrateo (global)",
        "kind": "prorate_global",
    },
    "knn": {
        "label": "KNN k=30 (Parte 2)",
        "kind": "baselines_joblib",
        "baseline_name": "KNN",
    },
    "mice": {
        "label": "MICE BayesianRidge (Parte 2)",
        "kind": "baselines_joblib",
        "baseline_name": "MICE",
    },
    "ridge": {
        "label": "MICE + Ridge (Parte 2)",
        "kind": "baselines_joblib",
        "baseline_name": "Ridge",
    },
    "lightgbm": {
        "label": "MICE + LightGBM (Parte 2)",
        "kind": "baselines_joblib",
        "baseline_name": "LightGBM",
    },
    "mlp_mascara": {
        "label": "MLP con máscara (comité 5 sem., P4)",
        "kind": "torch_runs",
        "arch": "mlp",
        "run_dirs": [
            f"runs/mlp/mlp_256x256x128_aux1_seed{s}"
            for s in (42, 43, 44, 45, 46)
        ],
    },
    "transformer_f1_solo_dass": {
        "label": "Transformer Fase 1 solo-DASS (3 sem.)",
        "kind": "torch_runs",
        "arch": "transformer",
        "run_dirs": [
            f"runs/pretrain/d64_L3_H4_aux0_pos0_blk0_ord0_seed{s}"
            for s in (42, 43, 44)
        ],
    },
    "transformer_f1": {
        "label": "Transformer Fase 1 (comité 5 sem., P3)",
        "kind": "torch_runs",
        "arch": "transformer",
        "run_dirs": [
            f"runs/pretrain/d64_L3_H4_aux1_pos0_blk0_ord0_seed{s}"
            for s in (42, 43, 44, 45, 46)
        ],
    },
    "transformer_f2": {
        "label": "Transformer Fase 2 (comité 3 sem., P4)",
        "kind": "torch_runs",
        "arch": "transformer",
        "run_dirs": [
            f"runs/finetune/ft_d64_L3_H4_aux1_pos0_blk0_ord0_sw0p25_seed{s}"
            for s in (42, 43, 44)
        ],
    },
}


# --------------------------------------------------------------------------- #
# Protección estricta contra fuga de `test`
# --------------------------------------------------------------------------- #

def assert_split_allowed(split: str, allow_test: bool = False) -> None:
    """Bloquea cualquier evaluación sobre `test` salvo autorización explícita."""
    if split not in ("val", "test"):
        raise ValueError(f"split debe ser 'val' o 'test', no {split!r}")
    if split == "test" and not allow_test:
        raise PermissionError(
            "Evaluación sobre `test` bloqueada por defecto. `test` solo se evalúa "
            "una única vez al cierre del proyecto (exige allow_test=True)."
        )


# --------------------------------------------------------------------------- #
# Estadística: bootstrap pareado y corrección de Holm-Bonferroni
# --------------------------------------------------------------------------- #

def paired_bootstrap_diff(
    errors_a: np.ndarray,
    errors_b: np.ndarray,
    n_resamples: int = 1000,
    alpha: float = 0.05,
    seed: int = SEED,
) -> Dict[str, float]:
    """Bootstrap pareado sobre `diff = metric(A) - metric(B)` por participante.

    `errors_a` y `errors_b` tienen forma `(N,)` y representan el error (o indicador
    0/1 de cambio de categoría) de cada participante bajo el modelo A y el modelo B.
    Valores negativos indican que A tiene MENOR error que B (A mejora a B).

    Devuelve:
      diff_obs    diferencia observada mean(A - B)
      ci_low      límite inferior del IC (1 - alpha)
      ci_high     límite superior del IC (1 - alpha)
      p_value     valor p bilateral aproximado por bootstrap pareado
      excludes_0  True si el intervalo de confianza no cruza el cero
    """
    a = np.asarray(errors_a, dtype=np.float64)
    b = np.asarray(errors_b, dtype=np.float64)
    assert a.shape == b.shape and a.ndim == 1
    d = a - b
    n = len(d)
    diff_obs = float(d.mean())

    rng = np.random.default_rng(seed)
    # Vectorizado en bloques para mantener memoria acotada y alta velocidad
    boot_means = np.empty(n_resamples, dtype=np.float64)
    chunk = 200
    for start in range(0, n_resamples, chunk):
        m = min(chunk, n_resamples - start)
        idx = rng.integers(0, n, size=(m, n))
        boot_means[start : start + m] = d[idx].mean(axis=1)

    lo = float(np.quantile(boot_means, alpha / 2.0))
    hi = float(np.quantile(boot_means, 1.0 - alpha / 2.0))
    # Valor p bilateral con corrección +1/(B+1) para evitar p = 0 exacto
    p_le = (np.sum(boot_means <= 0.0) + 1.0) / (n_resamples + 1.0)
    p_ge = (np.sum(boot_means >= 0.0) + 1.0) / (n_resamples + 1.0)
    p_val = float(min(1.0, 2.0 * min(p_le, p_ge)))

    return {
        "diff_obs": diff_obs,
        "ci_low": lo,
        "ci_high": hi,
        "p_value": p_val,
        "excludes_0": bool((lo > 0.0) or (hi < 0.0)),
    }


def holm_bonferroni(p_values: Sequence[float], alpha: float = 0.05) -> Tuple[List[float], List[bool]]:
    """Ajuste de Holm-Bonferroni para comparaciones múltiples.

    Devuelve `(p_ajustados, significativos_alpha)` en el mismo orden de entrada.
    """
    m = len(p_values)
    if m == 0:
        return [], []
    order = np.argsort(p_values)
    adj_sorted = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        cand = float(p_values[idx]) * (m - rank)
        running_max = min(1.0, max(running_max, cand))
        adj_sorted[rank] = running_max

    adj = [0.0] * m
    for rank, idx in enumerate(order):
        adj[int(idx)] = float(adj_sorted[rank])
    sig = [bool(p < alpha) for p in adj]
    return adj, sig


# --------------------------------------------------------------------------- #
# Carga de predicciones en formato común y cálculo de métricas
# --------------------------------------------------------------------------- #

def _train_subscale_means() -> np.ndarray:
    tr = load_processed_splits("train")
    return tr["y_scores"].mean(axis=0).astype(np.float64)


def _prorate_expected_items(qa: np.ndarray, mask: np.ndarray, train_item_means: np.ndarray) -> np.ndarray:
    """Representación por ítem del prorrateo por subescala (para métricas ítem a ítem)."""
    obs = ~mask
    out = qa.astype(np.float64).copy()
    for idx in (DEP_IDX, ANX_IDX, STR_IDX):
        obs_sub = obs[:, idx]
        n_obs = obs_sub.sum(axis=1, keepdims=True)
        sub_mean = (qa[:, idx] * obs_sub).sum(axis=1, keepdims=True) / np.maximum(n_obs, 1)
        fallback = np.broadcast_to(train_item_means[idx][None, :], (len(qa), len(idx)))
        fill = np.where(n_obs > 0, sub_mean, fallback)
        sub_mask = mask[:, idx]
        out[:, idx] = np.where(sub_mask, fill, out[:, idx])
    return out


def _global_prorate_expected_items(qa: np.ndarray, mask: np.ndarray) -> np.ndarray:
    obs = ~mask
    p_mean = (qa * obs).sum(axis=1, keepdims=True) / np.maximum(obs.sum(axis=1, keepdims=True), 1)
    return np.where(mask, p_mean, qa.astype(np.float64))


def _predict_classical_baselines_batch(
    baseline_names: Sequence[str],
    split_data: Dict[str, np.ndarray],
    masks: Dict[str, np.ndarray],
    scenarios: Sequence[str] = MASK_SCENARIOS,
    bundle: Optional[Dict[str, Any]] = None,
    batch_size: int = 512,
) -> Dict[str, Dict[str, Any]]:
    """Ejecuta en lote los modelos clásicos de Parte 2 evitando recalcular MICE auxiliar."""
    from concurrent.futures import ThreadPoolExecutor
    from .baselines_clasicos import load_baselines, predict_baselines

    if bundle is None:
        bundle = load_baselines()
    qa = split_data["qa"]
    names = tuple(baseline_names)
    fast_names = tuple(n for n in names if n != "KNN")
    has_knn = "KNN" in names
    per_model_scores: Dict[str, Dict[str, np.ndarray]] = {n: {} for n in names}
    per_model_items: Dict[str, Dict[str, np.ndarray]] = {n: {} for n in names}

    if fast_names:
        for sc in scenarios:
            mask = masks[sc]
            qa_masked = apply_mask_to_qa(qa, mask, fill_value=np.nan)
            preds = predict_baselines(
                bundle=bundle,
                qa_masked=qa_masked,
                mask=mask,
                aux=split_data,
                models=fast_names,
                batch_size=batch_size,
            )
            for name in fast_names:
                eq = preds[name]["qa_pred"].astype(np.float64)
                per_model_items[name][sc] = eq
                per_model_scores[name][sc] = reconstruct_subscale_scores(qa, eq, mask)

    if has_knn:
        def _run_knn_sc(sc: str):
            mask = masks[sc]
            qa_masked = apply_mask_to_qa(qa, mask, fill_value=np.nan)
            eq = predict_baselines(
                bundle=bundle,
                qa_masked=qa_masked,
                mask=mask,
                aux=split_data,
                models=("KNN",),
                batch_size=batch_size,
            )["KNN"]["qa_pred"].astype(np.float64)
            return sc, eq, reconstruct_subscale_scores(qa, eq, mask)

        with ThreadPoolExecutor(max_workers=min(6, len(scenarios))) as ex:
            for sc, eq, sc_hat in ex.map(_run_knn_sc, scenarios):
                per_model_items["KNN"][sc] = eq
                per_model_scores["KNN"][sc] = sc_hat

    return {
        name: {
            "per_seed_scores": [per_model_scores[name]],
            "committee_scores": per_model_scores[name],
            "committee_items": per_model_items[name],
            "n_seeds": 1,
        }
        for name in names
    }


def _load_torch_checkpoint_model(run_dir: Path, arch: str, device):
    """Carga un checkpoint congelado (`best.pt`) en modo inferencia sin reentrenar."""
    import torch

    ckpt_path = run_dir / "checkpoints" / "best.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"No existe el checkpoint congelado {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    if arch == "transformer":
        from .models.tabular_transformer import TabularTransformer, TransformerConfig

        cfg = TransformerConfig(**ckpt["model_config"])
        model = TabularTransformer(cfg).to(device)
    elif arch == "mlp":
        from .models.mlp_masked import MLPConfig, MaskedMLP

        mcfg = dict(ckpt["model_config"])
        if isinstance(mcfg.get("hidden_dims"), list):
            mcfg["hidden_dims"] = tuple(mcfg["hidden_dims"])
        cfg = MLPConfig(**mcfg)
        model = MaskedMLP(cfg).to(device)
    else:
        raise ValueError(f"Arquitectura PyTorch no soportada: {arch!r}")

    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model


def load_model_scenario_predictions(
    model_spec: Dict[str, Any],
    split_data: Dict[str, np.ndarray],
    masks: Dict[str, np.ndarray],
    split_name: str,
    train_subscale_means: np.ndarray,
    train_item_means: np.ndarray,
    root: Path = PROJECT_ROOT,
    baselines_cache: Optional[Dict[str, Dict[str, Any]]] = None,
    baselines_bundle: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Carga predicciones de un modelo (o comité de semillas) en todos los escenarios.

    Para `npz_runs` y `torch_runs`: si existe `preds_<split>.npz` lo carga directamente;
    si falta (p. ej. `seed44` en Fase 2 o la evaluación única final en `test`), ejecuta
    inferencia pura sobre `checkpoints/best.pt` congelado sin escribir en carpetas ajenas.
    """
    kind = model_spec["kind"]
    qa = split_data["qa"]
    orig_ids = split_data["orig_row_id"]

    if kind == "prorate_subscale":
        scores = {sc: prorate_subscale_scores(qa, masks[sc], train_subscale_means) for sc in MASK_SCENARIOS}
        items = {sc: _prorate_expected_items(qa, masks[sc], train_item_means) for sc in MASK_SCENARIOS}
        return {"per_seed_scores": [scores], "committee_scores": scores, "committee_items": items, "n_seeds": 1}

    if kind == "prorate_global":
        scores = {sc: global_prorate_scores(qa, masks[sc]) for sc in MASK_SCENARIOS}
        items = {sc: _global_prorate_expected_items(qa, masks[sc]) for sc in MASK_SCENARIOS}
        return {"per_seed_scores": [scores], "committee_scores": scores, "committee_items": items, "n_seeds": 1}

    if kind == "baselines_joblib":
        bname = model_spec["baseline_name"]
        if baselines_cache is not None and bname in baselines_cache:
            return baselines_cache[bname]
        return _predict_classical_baselines_batch(
            [bname], split_data, masks, scenarios=MASK_SCENARIOS, bundle=baselines_bundle
        )[bname]

    if kind in ("npz_runs", "torch_runs"):
        run_dirs = [root / d for d in model_spec["run_dirs"]]
        arch = model_spec.get("arch", "transformer")
        per_seed_scores: List[Dict[str, np.ndarray]] = []
        acc_items: Dict[str, np.ndarray] = {}
        fname = f"preds_{split_name}.npz"

        feats = None
        device = None
        predict_fn = None

        for rdir in run_dirs:
            npz_path = rdir / fname
            seed_sc: Dict[str, np.ndarray] = {}
            if npz_path.exists():
                with np.load(npz_path) as z:
                    assert np.array_equal(z["orig_row_id"], orig_ids), (
                        f"orig_row_id desalineado en {npz_path}"
                    )
                    for sc in MASK_SCENARIOS:
                        eq = z[sc].astype(np.float64)
                        seed_sc[sc] = reconstruct_subscale_scores(qa, eq, masks[sc])
                        acc_items[sc] = eq if sc not in acc_items else acc_items[sc] + eq
            else:
                if kind == "npz_runs":
                    raise FileNotFoundError(
                        f"No existe {npz_path}. Exporta primero las predicciones del split '{split_name}'."
                    )
                if feats is None:
                    import torch
                    from .features import build_features
                    from .predict import predict_expected_items

                    feats = build_features(split_data)
                    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
                    predict_fn = predict_expected_items
                mod = _load_torch_checkpoint_model(rdir, arch=arch, device=device)
                for sc in MASK_SCENARIOS:
                    eq = predict_fn(mod, feats, masks[sc], device=device).astype(np.float64)
                    seed_sc[sc] = reconstruct_subscale_scores(qa, eq, masks[sc])
                    acc_items[sc] = eq if sc not in acc_items else acc_items[sc] + eq
            per_seed_scores.append(seed_sc)

        n_seeds = len(run_dirs)
        comm_items = {sc: acc_items[sc] / n_seeds for sc in MASK_SCENARIOS}
        comm_scores = {
            sc: reconstruct_subscale_scores(qa, comm_items[sc], masks[sc])
            for sc in MASK_SCENARIOS
        }
        return {
            "per_seed_scores": per_seed_scores,
            "committee_scores": comm_scores,
            "committee_items": comm_items,
            "n_seeds": n_seeds,
        }

    raise ValueError(f"Tipo de modelo no soportado: {kind!r}")


def compute_scenario_metrics(
    scores_hat: np.ndarray,
    items_hat: np.ndarray,
    split_data: Dict[str, np.ndarray],
    mask: np.ndarray,
    scenario: str,
    threshold: float = CLINICAL_THRESHOLD,
) -> Dict[str, Any]:
    """Calcula todas las métricas principales, clínicas y mecanísticas para un escenario."""
    y_true = split_data["y_scores"].astype(np.float64)
    sev_true = split_data["y_sev"]
    hr_true = split_data["y_high_risk"]
    qa_true = split_data["qa"]

    ks = hidden_subscale_ids(scenario)
    sev_hat, hr_hat = classify_predicted_scores(scores_hat)

    abs_err = np.abs(scores_hat - y_true)
    per_sub: Dict[str, Dict[str, float]] = {}
    for k in ks:
        sname = SUBSCALE_NAMES[k]
        per_sub[sname] = {
            "mae": float(abs_err[:, k].mean()),
            "pct_within_2": float(100.0 * (abs_err[:, k] <= threshold).mean()),
            "cat_change_pct": float(100.0 * (sev_hat[:, k] != sev_true[:, k]).mean()),
            "sev_macro_f1": float(f1_score(sev_true[:, k], sev_hat[:, k], average="macro", zero_division=0)),
            "hr_pr_auc": float(average_precision_score(hr_true[:, k], scores_hat[:, k])),
            "hr_f1": float(f1_score(hr_true[:, k], hr_hat[:, k], zero_division=0)),
        }

    # Métricas mecanísticas por ítem (estrictamente sobre celdas ocultas mask == True)
    q_true_m = qa_true[mask].astype(np.int64)
    q_pred_cont_m = items_hat[mask].astype(np.float64)
    q_pred_disc_m = np.clip(np.rint(q_pred_cont_m), 0, 3).astype(np.int64)

    item_metrics = {
        "item_mae": float(np.abs(q_pred_cont_m - q_true_m).mean()),
        "item_acc": float((q_pred_disc_m == q_true_m).mean()),
        "item_macro_f1": float(f1_score(q_true_m, q_pred_disc_m, average="macro", zero_division=0)),
        "item_qwk": float(cohen_kappa_score(q_true_m, q_pred_disc_m, weights="quadratic")),
    }

    # Promedios sobre las subescalas activas (con ítems ocultos) del escenario
    agg = {
        key: float(np.mean([per_sub[SUBSCALE_NAMES[k]][key] for k in ks]))
        for key in ("mae", "pct_within_2", "cat_change_pct", "sev_macro_f1", "hr_pr_auc", "hr_f1")
    }
    return {
        "hidden_subscales": [SUBSCALE_NAMES[k] for k in ks],
        "hidden_per_row": float(mask.sum(axis=1).mean()),
        "aggregate": agg,
        "per_subscale": per_sub,
        "item_metrics": item_metrics,
    }


def _aggregate_30_cells(
    scores_by_sc: Dict[str, np.ndarray],
    split_data: Dict[str, np.ndarray],
) -> Dict[str, Any]:
    """Promedia métricas estrictamente sobre las 30 combinaciones escenario × subescala con ocultos."""
    y_true = split_data["y_scores"].astype(np.float64)
    sev_true = split_data["y_sev"]
    hr_true = split_data["y_high_risk"]

    mae_cells, cat_cells, f1_cells, pr_cells, w2_cells = [], [], [], [], []
    fam_mae: Dict[str, List[float]] = {f: [] for f in FAMILIES}
    fam_cat: Dict[str, List[float]] = {f: [] for f in FAMILIES}

    # Error por participante promediado sobre las 30 celdas activas (para bootstrap global pareado)
    n = len(y_true)
    per_person_mae_sum = np.zeros(n, dtype=np.float64)
    per_person_cat_sum = np.zeros(n, dtype=np.float64)
    n_active_cells = 0

    sc_to_fam = {sc: fam for fam, scs in FAMILIES.items() for sc in scs}

    for sc in MASK_SCENARIOS:
        ks = hidden_subscale_ids(sc)
        yhat = scores_by_sc[sc]
        sev_hat, _ = classify_predicted_scores(yhat)
        fam = sc_to_fam[sc]
        for k in ks:
            err = np.abs(yhat[:, k] - y_true[:, k])
            cat_chg = (sev_hat[:, k] != sev_true[:, k]).astype(np.float64)
            per_person_mae_sum += err
            per_person_cat_sum += cat_chg
            n_active_cells += 1

            mae_v = float(err.mean())
            cat_v = float(100.0 * cat_chg.mean())
            mae_cells.append(mae_v)
            cat_cells.append(cat_v)
            w2_cells.append(float(100.0 * (err <= CLINICAL_THRESHOLD).mean()))
            f1_cells.append(float(f1_score(sev_true[:, k], sev_hat[:, k], average="macro", zero_division=0)))
            pr_cells.append(float(average_precision_score(hr_true[:, k], yhat[:, k])))
            fam_mae[fam].append(mae_v)
            fam_cat[fam].append(cat_v)

    assert n_active_cells == 30, f"Se esperaban 30 celdas activas, se contaron {n_active_cells}"
    return {
        "n_active_cells": n_active_cells,
        "mae_30": float(np.mean(mae_cells)),
        "pct_within_2_30": float(np.mean(w2_cells)),
        "cat_change_pct_30": float(np.mean(cat_cells)),
        "sev_macro_f1_30": float(np.mean(f1_cells)),
        "hr_pr_auc_30": float(np.mean(pr_cells)),
        "family_mae": {f: float(np.mean(v)) for f, v in fam_mae.items()},
        "family_cat_change_pct": {f: float(np.mean(v)) for f, v in fam_cat.items()},
        "per_person_mae_30": per_person_mae_sum / n_active_cells,
        "per_person_cat_30": 100.0 * (per_person_cat_sum / n_active_cells),
    }


def _interpolate_crossing(xs: Sequence[int], ys: Sequence[float], threshold: float = CLINICAL_THRESHOLD) -> Optional[float]:
    """Estima por interpolación lineal en cuántos ítems ocultos MAE cruza `threshold`."""
    if ys[0] > threshold:
        return 0.0
    for i in range(len(xs) - 1):
        if ys[i] <= threshold < ys[i + 1]:
            frac = (threshold - ys[i]) / (ys[i + 1] - ys[i])
            return float(xs[i] + frac * (xs[i + 1] - xs[i]))
    return None


def evaluate_tolerance_curve(
    split_name: str,
    split_data: Dict[str, np.ndarray],
    train_subscale_means: np.ndarray,
    tf1_run_dirs: Sequence[Path],
    allow_test: bool = False,
    baselines_bundle: Optional[Dict[str, Any]] = None,
    mlp_run_dirs: Optional[Sequence[Path]] = None,
    tf2_run_dirs: Optional[Sequence[Path]] = None,
) -> Dict[str, Any]:
    """Evalúa la curva densa de tolerancia (4..36 ítems ocultos) sobre `eval_masks_curve.npz`.

    Incluye Prorrateo (subescala y global), MICE, Ridge y LightGBM (Parte 2),
    MLP con máscara (Parte 4), Transformer Fase 1 (Parte 3) y Transformer Fase 2 (Parte 4).
    """
    assert_split_allowed(split_name, allow_test=allow_test)
    import torch
    from .baselines_clasicos import load_baselines, predict_baselines
    from .features import build_features
    from .predict import predict_expected_items

    curve_masks = load_curve_masks(split_name)
    feats = build_features(split_data)
    qa = split_data["qa"]
    y_true = split_data["y_scores"].astype(np.float64)

    if baselines_bundle is None:
        baselines_bundle = load_baselines()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tf1_models = [_load_torch_checkpoint_model(d, "transformer", device) for d in tf1_run_dirs]
    mlp_models = [_load_torch_checkpoint_model(d, "mlp", device) for d in (mlp_run_dirs or [])]
    tf2_models = [_load_torch_checkpoint_model(d, "transformer", device) for d in (tf2_run_dirs or [])]

    out: Dict[str, Any] = {
        "counts": list(CURVE_MASKED_COUNTS),
        "threshold": CLINICAL_THRESHOLD,
        "methods": {},
    }

    def _eval_ensemble_mask(mod_list, mask):
        seed_eqs = []
        seed_maes = []
        for mod in mod_list:
            eq = predict_expected_items(mod, feats, mask, device=device)
            seed_eqs.append(eq)
            sc_hat = reconstruct_subscale_scores(qa, eq, mask)
            seed_maes.append(np.abs(sc_hat - y_true).mean(axis=0))
        comm_eq = np.mean(seed_eqs, axis=0)
        comm_hat = reconstruct_subscale_scores(qa, comm_eq, mask)
        comm_mae = np.abs(comm_hat - y_true).mean(axis=0).tolist()
        arr = np.array(seed_maes)
        s_mean = arr.mean(axis=0).tolist()
        s_sd = arr.std(axis=0, ddof=1).tolist() if len(mod_list) > 1 else [0.0, 0.0, 0.0]
        return comm_mae, s_mean, s_sd

    for family_key, prefix_fn in [
        ("mcar", lambda m: f"curve_mcar_m{m:02d}"),
        ("dropout", lambda m: f"curve_dropout_k{42 - m:02d}"),
    ]:
        pro_sub_curve = []
        pro_glb_curve = []
        mice_curve = []
        ridge_curve = []
        lgbm_curve = []
        mlp_comm_curve, mlp_mean_curve, mlp_sd_curve = [], [], []
        tf1_comm_curve, tf1_mean_curve, tf1_sd_curve = [], [], []
        tf2_comm_curve, tf2_mean_curve, tf2_sd_curve = [], [], []

        for m in CURVE_MASKED_COUNTS:
            sc = prefix_fn(m)
            mask = curve_masks[sc]

            ps = prorate_subscale_scores(qa, mask, train_subscale_means)
            pg = global_prorate_scores(qa, mask)
            pro_sub_curve.append(np.abs(ps - y_true).mean(axis=0).tolist())
            pro_glb_curve.append(np.abs(pg - y_true).mean(axis=0).tolist())

            qa_masked = apply_mask_to_qa(qa, mask, fill_value=np.nan)
            b_preds = predict_baselines(
                bundle=baselines_bundle,
                qa_masked=qa_masked,
                mask=mask,
                aux=split_data,
                models=("MICE", "Ridge", "LightGBM"),
            )
            for bname, lst in [("MICE", mice_curve), ("Ridge", ridge_curve), ("LightGBM", lgbm_curve)]:
                b_sc = reconstruct_subscale_scores(qa, b_preds[bname]["qa_pred"].astype(np.float64), mask)
                lst.append(np.abs(b_sc - y_true).mean(axis=0).tolist())

            c1, m1, s1 = _eval_ensemble_mask(tf1_models, mask)
            tf1_comm_curve.append(c1)
            tf1_mean_curve.append(m1)
            tf1_sd_curve.append(s1)

            if mlp_models:
                cm, mm, sm = _eval_ensemble_mask(mlp_models, mask)
                mlp_comm_curve.append(cm)
                mlp_mean_curve.append(mm)
                mlp_sd_curve.append(sm)

            if tf2_models:
                c2, m2, s2 = _eval_ensemble_mask(tf2_models, mask)
                tf2_comm_curve.append(c2)
                tf2_mean_curve.append(m2)
                tf2_sd_curve.append(s2)

        def _pack(curve_mat):
            arr = np.array(curve_mat)  # (9, 3)
            mean_all = arr.mean(axis=1).tolist()
            worst_all = arr.max(axis=1).tolist()
            crossings = {
                SUBSCALE_NAMES[k]: _interpolate_crossing(CURVE_MASKED_COUNTS, arr[:, k].tolist())
                for k in range(3)
            }
            crossings["promedio"] = _interpolate_crossing(CURVE_MASKED_COUNTS, mean_all)
            crossings["peor_subescala"] = _interpolate_crossing(CURVE_MASKED_COUNTS, worst_all)
            max_discrete = {
                SUBSCALE_NAMES[k]: max([0] + [m for m, v in zip(CURVE_MASKED_COUNTS, arr[:, k]) if v <= CLINICAL_THRESHOLD])
                for k in range(3)
            }
            max_discrete["promedio"] = max([0] + [m for m, v in zip(CURVE_MASKED_COUNTS, mean_all) if v <= CLINICAL_THRESHOLD])
            max_discrete["peor_subescala"] = max([0] + [m for m, v in zip(CURVE_MASKED_COUNTS, worst_all) if v <= CLINICAL_THRESHOLD])
            return {
                "mae_by_subscale": curve_mat,
                "mae_mean": mean_all,
                "mae_worst_subscale": worst_all,
                "crossing_2pts_interp": crossings,
                "max_hidden_le_2pts_grid": max_discrete,
            }

        fam_dict: Dict[str, Any] = {
            "prorrateo_subescala": _pack(pro_sub_curve),
            "prorrateo_global": _pack(pro_glb_curve),
            "mice": _pack(mice_curve),
            "ridge": _pack(ridge_curve),
            "lightgbm": _pack(lgbm_curve),
            "transformer_f1_comite": _pack(tf1_comm_curve),
            "transformer_f1_media_semillas": {
                **_pack(tf1_mean_curve),
                "mae_sd_by_subscale": tf1_sd_curve,
            },
        }
        if mlp_models:
            fam_dict["mlp_mascara_comite"] = _pack(mlp_comm_curve)
            fam_dict["mlp_mascara_media_semillas"] = {
                **_pack(mlp_mean_curve),
                "mae_sd_by_subscale": mlp_sd_curve,
            }
        if tf2_models:
            fam_dict["transformer_f2_comite"] = _pack(tf2_comm_curve)
            fam_dict["transformer_f2_media_semillas"] = {
                **_pack(tf2_mean_curve),
                "mae_sd_by_subscale": tf2_sd_curve,
            }
        out["methods"][family_key] = fam_dict
    return out


def evaluate_subgroups(
    scores_model: Dict[str, np.ndarray],
    scores_prorate: Dict[str, np.ndarray],
    split_data: Dict[str, np.ndarray],
    scores_classical: Optional[Dict[str, np.ndarray]] = None,
    scores_mlp: Optional[Dict[str, np.ndarray]] = None,
    scores_tf1: Optional[Dict[str, np.ndarray]] = None,
) -> Dict[str, Any]:
    """Desglose por país, género, grupo de edad y banda de severidad real (30 celdas)."""
    y_true = split_data["y_scores"].astype(np.float64)
    sev_true = split_data["y_sev"]
    n = len(y_true)

    def _per_person_30(sc_dict: Optional[Dict[str, np.ndarray]]) -> Optional[np.ndarray]:
        if sc_dict is None:
            return None
        acc = np.zeros(n, dtype=np.float64)
        for sc in MASK_SCENARIOS:
            for k in hidden_subscale_ids(sc):
                acc += np.abs(sc_dict[sc][:, k] - y_true[:, k])
        return acc / 30.0

    err_m = _per_person_30(scores_model)
    err_p = _per_person_30(scores_prorate)
    err_c = _per_person_30(scores_classical)
    err_mlp = _per_person_30(scores_mlp)
    err_tf1 = _per_person_30(scores_tf1)

    def _summarize(mask_idx: np.ndarray) -> Dict[str, float]:
        mm = float(err_m[mask_idx].mean())
        mp = float(err_p[mask_idx].mean())
        entry: Dict[str, float] = {
            "n": int(mask_idx.sum()),
            "mae_model": mm,
            "mae_prorate": mp,
            "reduction_pct": float(100.0 * (mp - mm) / mp) if mp > 0 else 0.0,
        }
        if err_c is not None:
            mc = float(err_c[mask_idx].mean())
            entry["mae_lightgbm"] = mc
            entry["reduction_vs_lightgbm_pct"] = float(100.0 * (mc - mm) / mc) if mc > 0 else 0.0
        if err_mlp is not None:
            entry["mae_mlp"] = float(err_mlp[mask_idx].mean())
        if err_tf1 is not None:
            entry["mae_tf1"] = float(err_tf1[mask_idx].mean())
        return entry

    country = split_data["country"]
    gender = split_data["demo_cat"][:, 0]
    age = split_data["demo_num"][:, 0]

    subgroups: Dict[str, Any] = {
        "pais": {
            "Malasia (MY)": _summarize(country == "MY"),
            "Estados Unidos (US)": _summarize(country == "US"),
            "Otros países": _summarize((country != "MY") & (country != "US")),
        },
        "genero": {
            "Mujer": _summarize(gender == 2),
            "Hombre": _summarize(gender == 1),
            "Otro / Faltante": _summarize((gender == 3) | np.isnan(gender)),
        },
        "edad": {
            "13–19": _summarize((age >= 13) & (age <= 19)),
            "20–24": _summarize((age >= 20) & (age <= 24)),
            "25–34": _summarize((age >= 25) & (age <= 34)),
            "35+": _summarize(age >= 35),
        },
    }

    partial_scs = [sc for sc in MASK_SCENARIOS if not sc.endswith("_100")]
    block_scs = ["block_dep_100", "block_anx_100", "block_str_100"]

    def _bias_by_sev(scores_dict: Dict[str, np.ndarray], sc_list: List[str]) -> Dict[str, Dict[str, float]]:
        by_lvl = {lvl: [] for lvl in range(5)}
        abs_lvl = {lvl: [] for lvl in range(5)}
        for sc in sc_list:
            for k in hidden_subscale_ids(sc):
                diff = scores_dict[sc][:, k] - y_true[:, k]
                for lvl in range(5):
                    sel = sev_true[:, k] == lvl
                    if sel.any():
                        by_lvl[lvl].append(diff[sel])
                        abs_lvl[lvl].append(np.abs(diff[sel]))
        res = {}
        for lvl, lbl in enumerate(SEVERITY_LABELS):
            d_all = np.concatenate(by_lvl[lvl])
            a_all = np.concatenate(abs_lvl[lvl])
            res[lbl] = {
                "n_obs": int(len(d_all)),
                "bias_signed": float(d_all.mean()),
                "mae": float(a_all.mean()),
            }
        return res

    subgroups["sesgo_por_severidad_parcial"] = _bias_by_sev(scores_model, partial_scs)
    subgroups["sesgo_por_severidad_bloque_completo"] = _bias_by_sev(scores_model, block_scs)
    if scores_classical is not None:
        subgroups["sesgo_por_severidad_parcial_lightgbm"] = _bias_by_sev(scores_classical, partial_scs)
        subgroups["sesgo_por_severidad_bloque_completo_lightgbm"] = _bias_by_sev(scores_classical, block_scs)
    if scores_mlp is not None:
        subgroups["sesgo_por_severidad_parcial_mlp"] = _bias_by_sev(scores_mlp, partial_scs)
        subgroups["sesgo_por_severidad_bloque_completo_mlp"] = _bias_by_sev(scores_mlp, block_scs)
    if scores_tf1 is not None:
        subgroups["sesgo_por_severidad_parcial_tf1"] = _bias_by_sev(scores_tf1, partial_scs)
        subgroups["sesgo_por_severidad_bloque_completo_tf1"] = _bias_by_sev(scores_tf1, block_scs)
    return subgroups


def analyze_attention_5seeds(
    split_name: str,
    split_data: Dict[str, np.ndarray],
    model_run_dirs: Sequence[Path],
    max_rows: int = 2048,
    allow_test: bool = False,
) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    """Analiza mapas de atención promediados sobre las 5 semillas (solo inferencia).

    Advertencia: mayor peso de atención indica mayor peso en el cómputo de la red,
    NO una prueba de importancia causal ni una explicación clínica completa.
    """
    assert_split_allowed(split_name, allow_test=allow_test)
    import torch
    from .features import MASK_TOKEN, build_features
    from .masking import apply_mask_to_qa
    from .predict import features_to_device, load_run_model, make_batch

    masks = load_eval_masks(split_name)
    feats = build_features(split_data)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    aux = features_to_device(feats, device)
    n = min(len(feats["qa"]), max_rows)

    sub_idx = [np.array(DEP_IDX), np.array(ANX_IDX), np.array(STR_IDX)]
    sub_names = ["Depresión", "Ansiedad", "Estrés"]

    summary: Dict[str, Any] = {
        "advertencia": "Mayor peso de atención significa mayor peso en el cómputo de la red, no causalidad clínica.",
        "n_rows": n,
        "n_seeds": len(model_run_dirs),
        "scenarios": {},
    }
    arrays: Dict[str, np.ndarray] = {}

    for sc in ("mcar_40", "block_dep_100"):
        mask = masks[sc][:n]
        qa_in = apply_mask_to_qa(feats["qa"][:n], mask, fill_value=MASK_TOKEN)

        seed_layer_maps = []       # (n_seeds, n_layers, 59, 59)
        seed_layer0_heads = []     # (n_seeds, n_heads, 59, 59)
        seed_obs_vs_mask = []      # (n_seeds, n_layers, 2): peso dado a ítems observados vs ocultos desde consultas ocultas

        for rdir in model_run_dirs:
            mod, info = load_run_model(rdir, device=device)
            mcfg = info["model_config"]
            n_layers = int(mcfg["n_layers"])
            n_heads = int(mcfg["n_heads"])
            acc_layers = [None] * n_layers
            acc_l0_heads = None
            obs_w = np.zeros(n_layers, dtype=np.float64)
            msk_w = np.zeros(n_layers, dtype=np.float64)
            n_q_hidden = 0

            with torch.no_grad():
                for start in range(0, n, 512):
                    end = min(start + 512, n)
                    idx = torch.arange(start, end, device=device)
                    _, attns = mod(make_batch(aux, idx, qa_in[start:end], device), return_attn=True)
                    m_chunk = mask[start:end]  # (b, 42)
                    n_q_hidden += int(m_chunk.sum())
                    for l_idx, a in enumerate(attns):
                        # a: (b, H, 59, 59)
                        a_mean_h = a.mean(dim=1)  # (b, 59, 59)
                        s_map = a_mean_h.sum(dim=0).cpu().numpy()
                        acc_layers[l_idx] = s_map if acc_layers[l_idx] is None else acc_layers[l_idx] + s_map
                        if l_idx == 0:
                            lh = a.sum(dim=0).cpu().numpy()
                            acc_l0_heads = lh if acc_l0_heads is None else acc_l0_heads + lh
                        # Peso desde consultas DASS ocultas hacia claves DASS observadas vs ocultas
                        a_dass = a_mean_h[:, :42, :42].cpu().numpy()
                        for bi in range(end - start):
                            hid = m_chunk[bi]
                            if hid.any():
                                obs_b = ~hid
                                obs_w[l_idx] += a_dass[bi][hid][:, obs_b].sum()
                                msk_w[l_idx] += a_dass[bi][hid][:, hid].sum()

            seed_layer_maps.append(np.stack([x / n for x in acc_layers], axis=0))
            seed_layer0_heads.append(acc_l0_heads / n)
            seed_obs_vs_mask.append(np.stack([obs_w / max(n_q_hidden, 1), msk_w / max(n_q_hidden, 1)], axis=1))

        lm_arr = np.stack(seed_layer_maps, axis=0)      # (S, L, 59, 59)
        lh_arr = np.stack(seed_layer0_heads, axis=0)    # (S, H, 59, 59)
        om_arr = np.stack(seed_obs_vs_mask, axis=0)     # (S, L, 2)

        arrays[f"{sc}__layers_mean"] = lm_arr.mean(axis=0).astype(np.float32)
        arrays[f"{sc}__layers_sd"] = lm_arr.std(axis=0, ddof=1).astype(np.float32)
        arrays[f"{sc}__layer0_heads_mean"] = lh_arr.mean(axis=0).astype(np.float32)

        # Razón intra-subescala / entre-subescalas y peso total hacia TIPI y demografía por capa
        layer_stats = []
        for l_idx in range(lm_arr.shape[1]):
            ratios_by_sub = {sn: [] for sn in sub_names}
            tipi_w_seeds = []
            demo_w_seeds = []
            for s_idx in range(lm_arr.shape[0]):
                mat = lm_arr[s_idx, l_idx]
                for sn, idx_s in zip(sub_names, sub_idx):
                    other = np.setdiff1d(np.arange(42), idx_s)
                    # Promedio por par (excluyendo diagonal propia)
                    sub_block = mat[np.ix_(idx_s, idx_s)]
                    off_diag = sub_block[~np.eye(len(idx_s), dtype=bool)].mean()
                    cross = mat[np.ix_(idx_s, other)].mean()
                    ratios_by_sub[sn].append(float(off_diag / max(cross, 1e-12)))
                tipi_w_seeds.append(float(mat[:42, 42:52].sum(axis=1).mean()))
                demo_w_seeds.append(float(mat[:42, 52:59].sum(axis=1).mean()))

            layer_stats.append({
                "layer": l_idx + 1,
                "intra_vs_cross_ratio": {
                    sn: {
                        "mean": float(np.mean(v)),
                        "sd": float(np.std(v, ddof=1)),
                    }
                    for sn, v in ratios_by_sub.items()
                },
                "weight_to_tipi_mean": float(np.mean(tipi_w_seeds)),
                "weight_to_demo_mean": float(np.mean(demo_w_seeds)),
                "hidden_query_to_observed_dass": {
                    "mean": float(om_arr[:, l_idx, 0].mean()),
                    "sd": float(om_arr[:, l_idx, 0].std(ddof=1)),
                },
                "hidden_query_to_hidden_dass": {
                    "mean": float(om_arr[:, l_idx, 1].mean()),
                    "sd": float(om_arr[:, l_idx, 1].std(ddof=1)),
                },
            })

        # Especialización por cabeza en la Capa 1 (razón intra/cross promedio en las 3 subescalas)
        head_stats = []
        for h_idx in range(lh_arr.shape[1]):
            mat = lh_arr[:, h_idx].mean(axis=0)
            ratios = []
            for idx_s in sub_idx:
                other = np.setdiff1d(np.arange(42), idx_s)
                sb = mat[np.ix_(idx_s, idx_s)]
                ratios.append(float(sb[~np.eye(len(idx_s), dtype=bool)].mean() / max(mat[np.ix_(idx_s, other)].mean(), 1e-12)))
            head_stats.append({
                "head": h_idx + 1,
                "intra_vs_cross_mean": float(np.mean(ratios)),
                "weight_to_tipi": float(mat[:42, 42:52].sum(axis=1).mean()),
                "weight_to_demo": float(mat[:42, 52:59].sum(axis=1).mean()),
            })

        summary["scenarios"][sc] = {
            "layers": layer_stats,
            "layer1_heads": head_stats,
        }

    return summary, arrays


# --------------------------------------------------------------------------- #
# Orquestador principal de la evaluación
# --------------------------------------------------------------------------- #

def run_full_evaluation(
    split: str = "val",
    allow_test: bool = False,
    registry: Optional[Dict[str, Dict[str, Any]]] = None,
    n_bootstrap: int = 1000,
    include_curve: bool = True,
    include_attention: bool = True,
    out_dir: Path = EVAL_DIR,
) -> Dict[str, Any]:
    """Ejecuta el pipeline completo del Integrante 5 y guarda resultados en `runs/eval/`."""
    assert_split_allowed(split, allow_test=allow_test)
    out_dir.mkdir(parents=True, exist_ok=True)
    registry = registry or DEFAULT_MODEL_REGISTRY

    tr = load_processed_splits("train")
    sp_data = load_processed_splits(split)
    masks = load_eval_masks(split)
    train_subscale_means = tr["y_scores"].mean(axis=0).astype(np.float64)
    train_item_means = tr["qa"].mean(axis=0).astype(np.float64)

    # Precalcular en lote todos los baselines clásicos solicitados (carga única del joblib)
    baselines_bundle = None
    baselines_cache: Dict[str, Dict[str, Any]] = {}
    classical_names = [
        spec["baseline_name"]
        for spec in registry.values()
        if spec.get("kind") == "baselines_joblib"
    ]
    if classical_names:
        from .baselines_clasicos import load_baselines

        baselines_bundle = load_baselines()
        baselines_cache = _predict_classical_baselines_batch(
            classical_names,
            sp_data,
            masks,
            scenarios=MASK_SCENARIOS,
            bundle=baselines_bundle,
            batch_size=512,
        )

    loaded: Dict[str, Dict[str, Any]] = {}
    models_report: Dict[str, Any] = {}

    for mkey, spec in registry.items():
        data = load_model_scenario_predictions(
            spec,
            sp_data,
            masks,
            split,
            train_subscale_means,
            train_item_means,
            baselines_cache=baselines_cache,
            baselines_bundle=baselines_bundle,
        )
        loaded[mkey] = data

        # Métricas del comité (o modelo único)
        comm_agg = _aggregate_30_cells(data["committee_scores"], sp_data)
        sc_details = {
            sc: compute_scenario_metrics(
                data["committee_scores"][sc],
                data["committee_items"][sc],
                sp_data,
                masks[sc],
                sc,
            )
            for sc in MASK_SCENARIOS
        }

        # Media ± desv. entre semillas (si n_seeds > 1)
        seed_aggs = [_aggregate_30_cells(s_sc, sp_data) for s_sc in data["per_seed_scores"]]
        seed_mae_30 = [a["mae_30"] for a in seed_aggs]
        seed_cat_30 = [a["cat_change_pct_30"] for a in seed_aggs]
        seed_f1_30 = [a["sev_macro_f1_30"] for a in seed_aggs]
        seed_pr_30 = [a["hr_pr_auc_30"] for a in seed_aggs]

        def _msd(vals):
            arr = np.asarray(vals, dtype=float)
            return {
                "mean": float(arr.mean()),
                "sd": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
            }

        models_report[mkey] = {
            "label": spec["label"],
            "n_seeds": data["n_seeds"],
            "committee_summary": {
                k: v for k, v in comm_agg.items() if not k.startswith("per_person_")
            },
            "seeds_summary": {
                "mae_30": _msd(seed_mae_30),
                "cat_change_pct_30": _msd(seed_cat_30),
                "sev_macro_f1_30": _msd(seed_f1_30),
                "hr_pr_auc_30": _msd(seed_pr_30),
                "family_mae": {
                    fam: _msd([a["family_mae"][fam] for a in seed_aggs])
                    for fam in FAMILIES
                },
            },
            "scenarios": sc_details,
        }

    # Bootstrap pareado + Holm-Bonferroni entre modelos clave (diferencia = A - B; < 0 favorece a A)
    comparisons: Dict[str, Any] = {}
    comparison_pairs = [
        ("transformer_f2", "prorrateo_subescala"),
        ("transformer_f2", "lightgbm"),
        ("transformer_f2", "mlp_mascara"),
        ("transformer_f2", "transformer_f1"),
        ("transformer_f1", "prorrateo_subescala"),
        ("transformer_f1", "prorrateo_global"),
        ("transformer_f1", "mice"),
        ("transformer_f1", "ridge"),
        ("transformer_f1", "lightgbm"),
        ("transformer_f1", "mlp_mascara"),
        ("mlp_mascara", "lightgbm"),
        ("transformer_f1_solo_dass", "mice"),
        ("lightgbm", "prorrateo_subescala"),
    ]
    y_true = sp_data["y_scores"].astype(np.float64)
    sev_true = sp_data["y_sev"]
    agg_cache: Dict[str, Dict[str, Any]] = {}

    for a_key, b_key in comparison_pairs:
        if a_key not in loaded or b_key not in loaded:
            continue
        a_scores = loaded[a_key]["committee_scores"]
        b_scores = loaded[b_key]["committee_scores"]
        if a_key not in agg_cache:
            agg_cache[a_key] = _aggregate_30_cells(a_scores, sp_data)
        if b_key not in agg_cache:
            agg_cache[b_key] = _aggregate_30_cells(b_scores, sp_data)
        a_agg = agg_cache[a_key]
        b_agg = agg_cache[b_key]

        # Global (30 celdas)
        g_mae = paired_bootstrap_diff(
            a_agg["per_person_mae_30"], b_agg["per_person_mae_30"], n_resamples=n_bootstrap, seed=SEED
        )
        g_cat = paired_bootstrap_diff(
            a_agg["per_person_cat_30"], b_agg["per_person_cat_30"], n_resamples=n_bootstrap, seed=SEED + 1
        )

        # Por escenario (12 comparaciones -> ajuste Holm-Bonferroni)
        sc_boot_mae = {}
        sc_boot_cat = {}
        p_mae_list = []
        p_cat_list = []
        for idx_sc, sc in enumerate(MASK_SCENARIOS):
            ks = hidden_subscale_ids(sc)
            e_a = np.abs(a_scores[sc][:, ks] - y_true[:, ks]).mean(axis=1)
            e_b = np.abs(b_scores[sc][:, ks] - y_true[:, ks]).mean(axis=1)
            bm = paired_bootstrap_diff(e_a, e_b, n_resamples=n_bootstrap, seed=SEED + 100 + idx_sc)
            sc_boot_mae[sc] = bm
            p_mae_list.append(bm["p_value"])

            s_a, _ = classify_predicted_scores(a_scores[sc])
            s_b, _ = classify_predicted_scores(b_scores[sc])
            c_a = 100.0 * (s_a[:, ks] != sev_true[:, ks]).mean(axis=1)
            c_b = 100.0 * (s_b[:, ks] != sev_true[:, ks]).mean(axis=1)
            bc = paired_bootstrap_diff(c_a, c_b, n_resamples=n_bootstrap, seed=SEED + 200 + idx_sc)
            sc_boot_cat[sc] = bc
            p_cat_list.append(bc["p_value"])

        adj_mae, sig_mae = holm_bonferroni(p_mae_list)
        adj_cat, sig_cat = holm_bonferroni(p_cat_list)
        for sc, pa, sa, pc, sc_sig in zip(MASK_SCENARIOS, adj_mae, sig_mae, adj_cat, sig_cat):
            sc_boot_mae[sc]["p_holm"] = pa
            sc_boot_mae[sc]["significant_holm"] = sa
            sc_boot_cat[sc]["p_holm"] = pc
            sc_boot_cat[sc]["significant_holm"] = sc_sig

        comparisons[f"{a_key}_vs_{b_key}"] = {
            "global_mae_30": g_mae,
            "global_cat_change_pct_30": g_cat,
            "by_scenario_mae": sc_boot_mae,
            "by_scenario_cat_change_pct": sc_boot_cat,
        }

    # Subgrupos y sesgo por severidad (usa el modelo principal congelado: Fase 2 si está disponible)
    subgroups = {}
    champion_key = "transformer_f2" if "transformer_f2" in loaded else "transformer_f1"
    if champion_key in loaded and "prorrateo_subescala" in loaded:
        subgroups = evaluate_subgroups(
            loaded[champion_key]["committee_scores"],
            loaded["prorrateo_subescala"]["committee_scores"],
            sp_data,
            scores_classical=loaded["lightgbm"]["committee_scores"] if "lightgbm" in loaded else None,
            scores_mlp=loaded["mlp_mascara"]["committee_scores"] if "mlp_mascara" in loaded else None,
            scores_tf1=loaded["transformer_f1"]["committee_scores"] if "transformer_f1" in loaded else None,
        )
        subgroups["champion_model"] = champion_key

    # Curva densa de tolerancia (4..36 ítems) y atención sobre 5 semillas
    tf1_dirs = [PROJECT_ROOT / d for d in registry["transformer_f1"]["run_dirs"]]
    mlp_dirs = [PROJECT_ROOT / d for d in registry["mlp_mascara"]["run_dirs"]] if "mlp_mascara" in registry else None
    tf2_dirs = [PROJECT_ROOT / d for d in registry["transformer_f2"]["run_dirs"]] if "transformer_f2" in registry else None
    tolerance_curve = None
    if include_curve and "transformer_f1" in registry:
        tolerance_curve = evaluate_tolerance_curve(
            split,
            sp_data,
            train_subscale_means,
            tf1_dirs,
            allow_test=allow_test,
            baselines_bundle=baselines_bundle,
            mlp_run_dirs=mlp_dirs,
            tf2_run_dirs=tf2_dirs,
        )

    attention_summary = None
    if include_attention and "transformer_f1" in registry:
        attention_summary, attn_arrays = analyze_attention_5seeds(
            split, sp_data, tf1_dirs, allow_test=allow_test
        )
        np.savez_compressed(out_dir / f"attention_{split}.npz", **attn_arrays)

    report = {
        "split": split,
        "n_participants": int(len(sp_data["qa"])),
        "seed": SEED,
        "clinical_threshold_mae": CLINICAL_THRESHOLD,
        "n_bootstrap": n_bootstrap,
        "models": models_report,
        "paired_bootstrap": comparisons,
        "subgroups": subgroups,
        "tolerance_curve": tolerance_curve,
        "attention": attention_summary,
    }

    out_json = out_dir / f"{split}_summary.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    return report


def main():
    parser = argparse.ArgumentParser(description="Evaluador unificado del proyecto DASS-42 (Integrante 5).")
    parser.add_argument("--split", default="val", choices=["val", "test"], help="Conjunto a evaluar (por defecto: val).")
    parser.add_argument("--allow-test", action="store_true", help="Desbloquea explícitamente la evaluación única en test.")
    parser.add_argument("--n-bootstrap", type=int, default=1000, help="Réplicas de bootstrap pareado.")
    parser.add_argument("--skip-curve", action="store_true", help="Omitir curva densa en eval_masks_curve.npz.")
    parser.add_argument("--skip-attention", action="store_true", help="Omitir análisis de atención en 5 semillas.")
    args = parser.parse_args()

    rep = run_full_evaluation(
        split=args.split,
        allow_test=args.allow_test,
        n_bootstrap=args.n_bootstrap,
        include_curve=not args.skip_curve,
        include_attention=not args.skip_attention,
    )
    print(f"=== EVALUACIÓN UNIFICADA ({rep['split'].upper()}, n={rep['n_participants']:,}) ===")
    for k, m in rep["models"].items():
        cs = m["committee_summary"]
        ss = m["seeds_summary"]
        print(
            f"  {m['label']:42s} | MAE-30={cs['mae_30']:.3f} "
            f"(semillas {ss['mae_30']['mean']:.3f}±{ss['mae_30']['sd']:.3f}) | "
            f"<=2pts={cs['pct_within_2_30']:.1f}% | CambioCat={cs['cat_change_pct_30']:.1f}% | "
            f"F1-Sev={cs['sev_macro_f1_30']:.3f} | PR-AUC={cs['hr_pr_auc_30']:.3f}"
        )


if __name__ == "__main__":
    main()
