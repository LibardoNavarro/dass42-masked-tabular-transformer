"""Fase 2: Ajuste fino del Tabular Transformer orientado al puntaje (Integrante 4).

Carga los 5 checkpoints preentrenados en Fase 1 por el Integrante 3
(`runs/pretrain/d64_L3_H4_aux1_pos0_blk0_ord0_seed<S>/checkpoints/best.pt`)
y continúa el entrenamiento optimizando conjuntamente Cross-Entropy en celdas
ocultas y pérdida directa sobre el puntaje reconstruido por subescala `S_c`
(`assemble_scores`).

Ejemplos:
    python -m src.finetune_transformer --seeds 42 43 44 45 46
"""

from __future__ import annotations

import argparse
import json
import os
import random
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F

from .data_pipeline import load_processed_splits
from .features import MASK_TOKEN, build_features
from .masking import apply_mask_to_qa, load_eval_masks, sample_training_masks
from .models.tabular_transformer import (
    TabularTransformer,
    TransformerConfig,
    assemble_scores,
    expected_items,
    masked_reconstruction_loss,
)
from .predict import evaluate_scenarios, features_to_device, make_batch, summarize_metrics


@dataclass
class FinetuneConfig:
    pretrain_prefix: str = "d64_L3_H4_aux1_pos0_blk0_ord0"
    score_weight: float = 0.25       # peso de HuberLoss sobre puntajes S_c (0..42)
    huber_delta: float = 2.0         # alineado con el umbral clínico de 2 puntos
    lr: float = 3e-4
    weight_decay: float = 1e-4
    batch_size: int = 256
    max_epochs: int = 40
    patience: int = 10
    seed: int = 42

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def make_finetune_run_id(cfg: FinetuneConfig) -> str:
    w_str = str(cfg.score_weight).replace(".", "p")
    return f"ft_{cfg.pretrain_prefix}_sw{w_str}_seed{cfg.seed}"


def safe_write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=2, ensure_ascii=False)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            os.remove(tmp_name)


def safe_save_npz(path: Path, **arrays: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, suffix=".tmp.npz")
    os.close(fd)
    try:
        np.savez_compressed(tmp_name, **arrays)
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            os.remove(tmp_name)


def active_cells_mae(results: Dict[str, Dict]) -> float:
    """MAE promedio únicamente en las 30 celdas escenario x subescala con ítems ocultos."""
    vals: List[float] = []
    for scen, r in results.items():
        if scen == "block_dep_100":
            vals.append(r["mae"][0])
        elif scen == "block_anx_100":
            vals.append(r["mae"][1])
        elif scen == "block_str_100":
            vals.append(r["mae"][2])
        else:
            vals.extend(r["mae"])
    return float(np.mean(vals))


def finetune_one_seed(
    cfg: FinetuneConfig,
    pretrain_root: Path = Path("runs/pretrain"),
    runs_root: Path = Path("runs/finetune"),
    force_retrain: bool = False,
    device: Optional[str] = None,
) -> Dict[str, Any]:
    run_id = make_finetune_run_id(cfg)
    run_dir = runs_root / run_id
    metrics_path = run_dir / "val_metrics.json"
    best_path = run_dir / "checkpoints" / "best.pt"
    preds_path = run_dir / "preds_val.npz"

    if metrics_path.exists() and best_path.exists() and not force_retrain:
        with open(metrics_path, encoding="utf-8") as f:
            metrics = json.load(f)
        print(
            f"[{run_id}] ya completado -> CE val: {metrics['summary']['ce_mean']:.4f} | "
            f"MAE (30 celdas): {metrics['summary']['mae_active_30']:.4f}"
        )
        return metrics

    src_run_dir = pretrain_root / f"{cfg.pretrain_prefix}_seed{cfg.seed}"
    src_ckpt_path = src_run_dir / "checkpoints" / "best.pt"
    src_metrics_path = src_run_dir / "val_metrics.json"

    if not src_ckpt_path.exists():
        raise FileNotFoundError(
            f"No se encontró el checkpoint preentrenado en {src_ckpt_path}. "
            f"Verifica que la carpeta runs/pretrain/ esté descargada en tu repositorio."
        )

    dispositivo = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)

    # Semillas desplazadas respecto a Fase 1 para no repetir exactamente las mismas máscaras
    rng_masks = np.random.default_rng(cfg.seed + 101)
    gen_order = torch.Generator().manual_seed(cfg.seed + 102)

    split_train = load_processed_splits("train")
    feats_train = build_features(split_train)
    feats_val = build_features(load_processed_splits("val"))
    masks_val = load_eval_masks("val")
    train_means = split_train["y_scores"].mean(axis=0)

    n_train = len(feats_train["qa"])
    aux_train = features_to_device(feats_train, dispositivo)
    aux_val = features_to_device(feats_val, dispositivo)

    # Cargar pesos preentrenados de Fase 1
    ckpt = torch.load(src_ckpt_path, map_location=dispositivo, weights_only=True)
    t_cfg = TransformerConfig(**ckpt["model_config"])
    model = TabularTransformer(t_cfg).to(dispositivo)
    model.load_state_dict(ckpt["model_state"])

    pretrain_budget = {}
    if src_metrics_path.exists():
        with open(src_metrics_path, encoding="utf-8") as f:
            pretrain_budget = json.load(f).get("budget", {})

    # Evaluación inicial (época 0 = punto de partida Fase 1)
    init_res = evaluate_scenarios(model, feats_val, masks_val, dispositivo, train_subscale_means=train_means, aux=aux_val)
    init_sum = summarize_metrics(init_res)
    init_mae30 = active_cells_mae(init_res)

    print(
        f"[{run_id}] inicio desde Fase 1 (ep {ckpt.get('epoch', '?')}) | "
        f"CE val={init_sum['ce_mean']:.4f} | MAE30={init_mae30:.4f}"
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    best_mae30 = init_mae30
    best_epoch = 0
    best_state: Dict[str, torch.Tensor] = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    epochs_no_improve = 0
    total_steps = 0
    samples_seen = 0
    t_start = time.time()
    history: List[Dict[str, Any]] = [
        {
            "epoch": 0,
            "train_loss": None,
            "val_ce": round(init_sum["ce_mean"], 5),
            "val_mae_30": round(init_mae30, 4),
            "seconds": 0.0,
        }
    ]

    for epoch in range(1, cfg.max_epochs + 1):
        ep_t0 = time.time()
        model.train()
        order = torch.randperm(n_train, generator=gen_order)
        loss_sum = 0.0
        n_batches = 0

        for start in range(0, n_train, cfg.batch_size):
            idx = order[start : start + cfg.batch_size]
            idx_np = idx.numpy()
            qa_batch = feats_train["qa"][idx_np]
            y_scores_batch = feats_train["y_scores"][idx_np]

            mask = sample_training_masks(len(idx_np), rng=rng_masks, qi_batch=feats_train["qi"][idx_np])
            qa_in = apply_mask_to_qa(qa_batch, mask, fill_value=MASK_TOKEN)

            batch = make_batch(aux_train, idx.to(dispositivo), qa_in, dispositivo)
            logits = model(batch)

            qa_true_t = torch.as_tensor(qa_batch, device=dispositivo)
            mask_t = torch.as_tensor(mask, device=dispositivo)
            y_true_t = torch.as_tensor(y_scores_batch, device=dispositivo)

            ce_loss, _ = masked_reconstruction_loss(logits, qa_true_t, mask_t, ordinal_lambda=0.0)
            exp_q = expected_items(logits)
            scores_hat = assemble_scores(qa_true_t, exp_q, mask_t)
            score_loss = F.huber_loss(scores_hat, y_true_t, delta=cfg.huber_delta)

            loss = ce_loss + cfg.score_weight * score_loss

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            loss_sum += loss.item()
            n_batches += 1
            total_steps += 1
            samples_seen += len(idx_np)

        val_res = evaluate_scenarios(model, feats_val, masks_val, dispositivo, train_subscale_means=train_means, aux=aux_val)
        val_sum = summarize_metrics(val_res)
        val_ce = val_sum["ce_mean"]
        val_mae30 = active_cells_mae(val_res)
        train_loss = loss_sum / max(n_batches, 1)

        history.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 5),
                "val_ce": round(val_ce, 5),
                "val_mae_30": round(val_mae30, 4),
                "seconds": round(time.time() - ep_t0, 2),
            }
        )

        if val_mae30 < best_mae30 - 1e-4:
            best_mae30 = val_mae30
            best_epoch = epoch
            epochs_no_improve = 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            epochs_no_improve += 1

        print(
            f"  ep {epoch:02d} | train_loss={train_loss:.4f} | val_ce={val_ce:.4f} | "
            f"val_mae30={val_mae30:.4f} | best_mae30={best_mae30:.4f} (ep {best_epoch})"
        )

        if epochs_no_improve >= cfg.patience:
            print(f"[{run_id}] parada temprana en época {epoch} (mejor época: {best_epoch})")
            break

    train_seconds = time.time() - t_start
    model.load_state_dict(best_state)
    model.eval()

    final_res, preds_val = evaluate_scenarios(
        model,
        feats_val,
        masks_val,
        dispositivo,
        train_subscale_means=train_means,
        return_predictions=True,
        aux=aux_val,
    )
    final_summary = summarize_metrics(final_res)
    final_summary["mae_active_30"] = active_cells_mae(final_res)

    best_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "run_id": run_id,
            "epoch": best_epoch,
            "val_mae_30": best_mae30,
            "model_config": t_cfg.to_dict(),
            "finetune_config": cfg.to_dict(),
            "model_state": best_state,
        },
        best_path,
    )

    payload_npz = {name: arr.astype(np.float16) for name, arr in preds_val.items()}
    payload_npz["orig_row_id"] = feats_val["orig_row_id"].astype(np.int64)
    safe_save_npz(preds_path, **payload_npz)

    metrics_out = {
        "run_id": run_id,
        "model_type": "TabularTransformer_Phase2_Finetuned",
        "source_pretrain_run": f"{cfg.pretrain_prefix}_seed{cfg.seed}",
        "model_config": t_cfg.to_dict(),
        "finetune_config": cfg.to_dict(),
        "pretrain_budget": pretrain_budget,
        "finetune_budget": {
            "best_epoch": best_epoch,
            "epochs_run": len(history) - 1,
            "optimizer_steps": total_steps,
            "samples_seen": samples_seen,
            "train_seconds": round(train_seconds, 2),
            "n_parameters": model.n_parameters(),
        },
        "summary": final_summary,
        "scenarios": final_res,
    }
    safe_write_json(metrics_path, metrics_out)
    safe_write_json(run_dir / "history.json", history)

    print(
        f"[{run_id}] FINAL -> CE val={final_summary['ce_mean']:.4f} | "
        f"MAE (30 celdas)={final_summary['mae_active_30']:.4f} (inicio Fase 1: {init_mae30:.4f})"
    )
    return metrics_out


def main() -> None:
    parser = argparse.ArgumentParser(description="Ajuste fino Fase 2 orientado al puntaje (Integrante 4).")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    parser.add_argument("--score-weight", type=float, default=0.25)
    parser.add_argument("--huber-delta", type=float, default=2.0)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--max-epochs", type=int, default=40)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--force-retrain", action="store_true")
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    all_runs: List[Dict[str, Any]] = []
    for seed in args.seeds:
        cfg = FinetuneConfig(
            score_weight=args.score_weight,
            huber_delta=args.huber_delta,
            lr=args.lr,
            weight_decay=args.weight_decay,
            batch_size=args.batch_size,
            max_epochs=args.max_epochs,
            patience=args.patience,
            seed=seed,
        )
        all_runs.append(finetune_one_seed(cfg, force_retrain=args.force_retrain, device=args.device))

    if len(all_runs) > 1:
        ces = [r["summary"]["ce_mean"] for r in all_runs]
        maes = [r["summary"]["mae_active_30"] for r in all_runs]
        print("\n=== RESUMEN MULTI-SEMILLA TRANSFORMER FASE 2 (FINE-TUNED) ===")
        print(f"Semillas: {[r['finetune_config']['seed'] for r in all_runs]}")
        print(f"CE val     : {np.mean(ces):.4f} ± {np.std(ces, ddof=1):.4f}")
        print(f"MAE (30 c.): {np.mean(maes):.4f} ± {np.std(maes, ddof=1):.4f}")


if __name__ == "__main__":
    main()