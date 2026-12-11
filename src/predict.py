"""Predicción, evaluación en validación, exportación y mapas de atención (Integrante 3).

Formato común de predicciones (propuesta para todo el equipo):
  archivo `.npz` con una matriz por escenario, de forma (N, 42), que contiene el
  valor esperado E[q] en [0, 3] en las celdas ocultas y 0 en las observadas, más
  `orig_row_id` (N,). El puntaje se ensambla siempre con
  `reconstruct_subscale_scores(qa_true, qa_pred_expected, mask)`.

Uso típico (Integrantes 4 y 5):
    >>> from src.predict import load_run_model, predict_expected_items
    >>> modelo, cfg = load_run_model("runs/pretrain/<run_id>")
    >>> esperado = predict_expected_items(modelo, feats, mask)   # (N, 42)

`test` no se usa en la Fase 1: `export_predictions(split="test")` exige
`allow_test=True`, que corresponde a la evaluación única final del Integrante 5.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from .data_pipeline import reconstruct_subscale_scores, prorate_subscale_scores
from .features import MASK_TOKEN, N_ITEMS, load_features
from .masking import MASK_SCENARIOS, apply_mask_to_qa, load_eval_masks
from .models.tabular_transformer import TabularTransformer, TransformerConfig, expected_items

_AUX_KEYS = ["tipi", "demo_cat", "demo_num", "demo_num_missing", "qi"]


def features_to_device(feats: Dict[str, np.ndarray], device: torch.device) -> Dict[str, torch.Tensor]:
    """Pasa a tensores en el dispositivo las entradas que no dependen de la máscara."""
    return {k: torch.as_tensor(feats[k], device=device) for k in _AUX_KEYS}


def make_batch(
    aux: Dict[str, torch.Tensor],
    idx: torch.Tensor,
    qa_in: np.ndarray,
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    """Arma el lote de entrada del modelo para las filas `idx`."""
    batch = {k: v[idx] for k, v in aux.items()}
    batch["qa_in"] = torch.as_tensor(qa_in, dtype=torch.long, device=device)
    return batch


@torch.no_grad()
def predict_logits(
    model: TabularTransformer,
    feats: Dict[str, np.ndarray],
    mask: np.ndarray,
    device: Optional[torch.device] = None,
    batch_size: int = 2048,
    aux: Optional[Dict[str, torch.Tensor]] = None,
) -> torch.Tensor:
    """Logits (N, 42, 4) del modelo cuando se ocultan las celdas `mask == True`."""
    device = device or next(model.parameters()).device
    aux = aux if aux is not None else features_to_device(feats, device)
    was_training = model.training
    model.eval()
    qa_in_all = apply_mask_to_qa(feats["qa"], mask, fill_value=MASK_TOKEN)
    out: List[torch.Tensor] = []
    n = len(qa_in_all)
    for start in range(0, n, batch_size):
        idx = torch.arange(start, min(start + batch_size, n), device=device)
        batch = make_batch(aux, idx, qa_in_all[start : start + batch_size], device)
        out.append(model(batch))
    model.train(was_training)
    return torch.cat(out, dim=0)


def predict_expected_items(
    model: TabularTransformer,
    feats: Dict[str, np.ndarray],
    mask: np.ndarray,
    device: Optional[torch.device] = None,
    batch_size: int = 2048,
) -> np.ndarray:
    """Valor esperado E[q] (N, 42) en [0, 3] para cada ítem."""
    logits = predict_logits(model, feats, mask, device, batch_size)
    return expected_items(logits).cpu().numpy().astype(np.float32)


def evaluate_scenarios(
    model: TabularTransformer,
    feats: Dict[str, np.ndarray],
    masks: Dict[str, np.ndarray],
    device: Optional[torch.device] = None,
    batch_size: int = 2048,
    train_subscale_means: Optional[np.ndarray] = None,
    return_predictions: bool = False,
    aux: Optional[Dict[str, torch.Tensor]] = None,
):
    """Evalúa el modelo en cada escenario de enmascaramiento.

    Por escenario devuelve:
      ce        entropía cruzada media en las celdas ocultas
      acc       exactitud de la respuesta más probable en las celdas ocultas
      item_mae  |E[q] - q| medio en las celdas ocultas
      mae       MAE del puntaje por subescala [dep, anx, str], ensamblado con
                `reconstruct_subscale_scores` (función canónica del proyecto)
      prorate_mae  la misma métrica para el prorrateo clínico (si se pasan las medias de train)
    """
    device = device or next(model.parameters()).device
    aux = aux if aux is not None else features_to_device(feats, device)
    qa_true_t = torch.as_tensor(feats["qa"], device=device)
    results: Dict[str, Dict] = {}
    predictions: Dict[str, np.ndarray] = {}
    for name in MASK_SCENARIOS:
        if name not in masks:
            continue
        mask = masks[name]
        mask_t = torch.as_tensor(mask, device=device)
        logits = predict_logits(model, feats, mask, device, batch_size, aux=aux)
        logits_m, target_m = logits[mask_t], qa_true_t[mask_t]
        ce = F.cross_entropy(logits_m, target_m).item()
        acc = (logits_m.argmax(dim=-1) == target_m).float().mean().item()
        expected_t = expected_items(logits)
        item_mae = (expected_t[mask_t] - target_m.float()).abs().mean().item()
        expected = expected_t.cpu().numpy().astype(np.float32)
        scores_hat = reconstruct_subscale_scores(feats["qa"], expected, mask)
        mae = np.abs(scores_hat - feats["y_scores"]).mean(axis=0)
        entry = {
            "ce": ce,
            "acc": acc,
            "item_mae": item_mae,
            "mae": [float(x) for x in mae],
            "hidden_per_row": float(mask.sum(axis=1).mean()),
        }
        if train_subscale_means is not None:
            pro = prorate_subscale_scores(feats["qa"], mask, train_subscale_means)
            entry["prorate_mae"] = [float(x) for x in np.abs(pro - feats["y_scores"]).mean(axis=0)]
        results[name] = entry
        if return_predictions:
            predictions[name] = np.where(mask, expected, 0.0).astype(np.float32)
    return (results, predictions) if return_predictions else results


def summarize_metrics(results: Dict[str, Dict]) -> Dict[str, float]:
    """Promedios sobre escenarios (y subescalas) para seguimiento y selección."""
    summary = {
        "ce_mean": float(np.mean([r["ce"] for r in results.values()])),
        "mae_mean": float(np.mean([r["mae"] for r in results.values()])),
        "acc_mean": float(np.mean([r["acc"] for r in results.values()])),
    }
    if all("prorate_mae" in r for r in results.values()):
        summary["prorate_mae_mean"] = float(np.mean([r["prorate_mae"] for r in results.values()]))
    return summary


# --------------------------------------------------------------------------- #
# Carga de un modelo guardado y exportación
# --------------------------------------------------------------------------- #

def load_run_model(run_dir, device: Optional[torch.device] = None) -> Tuple[TabularTransformer, Dict]:
    """Carga el mejor modelo de una corrida (`checkpoints/best.pt`) listo para inferencia.

    Devuelve `(modelo, info)`; `info` incluye la configuración, la época y la métrica.
    """
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(Path(run_dir) / "checkpoints" / "best.pt", map_location=device, weights_only=True)
    model = TabularTransformer(TransformerConfig(**ckpt["model_config"])).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    info = {k: v for k, v in ckpt.items() if k != "model_state"}
    return model, info


def save_predictions(path: Path, predictions: Dict[str, np.ndarray], orig_row_id: np.ndarray) -> None:
    """Guarda las predicciones en el formato común (float16 para limitar el tamaño).

    La precisión de float16 en [0, 3] es del orden de 1e-3 por ítem; las métricas
    oficiales de la corrida se calculan antes de esta conversión.
    """
    from .runs import atomic_savez

    payload = {name: arr.astype(np.float16) for name, arr in predictions.items()}
    payload["orig_row_id"] = orig_row_id.astype(np.int64)
    atomic_savez(Path(path), **payload)


def export_predictions(run_dir, split: str = "val", out_path: Optional[Path] = None, allow_test: bool = False) -> Path:
    """Regenera las predicciones de una corrida guardada, sin reentrenar."""
    if split == "test" and not allow_test:
        raise PermissionError(
            "La exportación sobre `test` está bloqueada en la Fase 1. Corresponde a la evaluación "
            "única final (Integrante 5) y exige allow_test=True de forma explícita."
        )
    assert split in ("val", "test")
    model, _ = load_run_model(run_dir)
    feats = load_features(split)
    masks = load_eval_masks(split)
    _, predictions = evaluate_scenarios(model, feats, masks, return_predictions=True)
    out_path = Path(out_path) if out_path else Path(run_dir) / f"preds_{split}.npz"
    save_predictions(out_path, predictions, feats["orig_row_id"])
    return out_path


# --------------------------------------------------------------------------- #
# Mapas de atención (para el análisis del Integrante 5)
# --------------------------------------------------------------------------- #

@torch.no_grad()
def attention_map(
    model: TabularTransformer,
    feats: Dict[str, np.ndarray],
    mask: np.ndarray,
    layer: int = -1,
    max_rows: int = 2048,
    device: Optional[torch.device] = None,
) -> np.ndarray:
    """Mapa de atención medio (n_tokens, n_tokens) de una capa.

    Promedia las cabezas de la capa indicada (por defecto la última) y las filas
    evaluadas, como en el Mini-ViT de la Sesión 6. La fila i indica cuánto peso
    da la ficha i a cada una de las demás al actualizar su representación.

    Advertencia: mayor atención significa mayor peso en esa operación, no una
    prueba de importancia causal.
    """
    device = device or next(model.parameters()).device
    aux = features_to_device(feats, device)
    model.eval()
    n = min(len(feats["qa"]), max_rows)
    qa_in = apply_mask_to_qa(feats["qa"][:n], mask[:n], fill_value=MASK_TOKEN)
    total = None
    for start in range(0, n, 512):
        idx = torch.arange(start, min(start + 512, n), device=device)
        _, attns = model(make_batch(aux, idx, qa_in[start : start + 512], device), return_attn=True)
        a = attns[layer].mean(dim=1).sum(dim=0)   # promedio de cabezas, suma de filas
        total = a if total is None else total + a
    return (total / n).cpu().numpy()
