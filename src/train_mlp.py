"""Entrenamiento del Baseline MLP con máscara (`[x, mask]`) (Integrante 4).

Entrena `MaskedMLP` sobre `train` usando `sample_training_masks`, selecciona
la mejor época en `val` (CE media sobre los 12 escenarios congelados) y guarda
`checkpoints/best.pt`, `val_metrics.json` y `preds_val.npz` en `runs/mlp/<run_id>/`.

Ejemplos:
    python -m src.train_mlp --seeds 42 43 44 45 46
    python -m src.train_mlp --seeds 42 --no-aux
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

from .data_pipeline import load_processed_splits
from .features import MASK_TOKEN, build_features
from .masking import apply_mask_to_qa, load_eval_masks, sample_training_masks
from .models.mlp_masked import MLPConfig, MaskedMLP
from .models.tabular_transformer import masked_reconstruction_loss
from .predict import evaluate_scenarios, features_to_device, make_batch, summarize_metrics


@dataclass
class MLPTrainConfig:
    hidden_dims: tuple[int, ...] = (256, 256, 128)
    dropout: float = 0.2
    use_aux: bool = True
    lr: float = 1e-3
    weight_decay: float = 1e-4
    batch_size: int = 256
    max_epochs: int = 120
    patience: int = 12
    seed: int = 42

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["hidden_dims"] = list(self.hidden_dims)
        return d


def make_mlp_run_id(cfg: MLPTrainConfig) -> str:
    h_str = "x".join(str(h) for h in cfg.hidden_dims)
    aux_flag = 1 if cfg.use_aux else 0
    return f"mlp_{h_str}_aux{aux_flag}_seed{cfg.seed}"


def safe_write_json(path: Path, obj: Any) -> None:
    """Escritura atómica compatible con Windows y Linux."""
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
    """Guardado atómico de `.npz`"""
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


def train_one_mlp(
    cfg: MLPTrainConfig,
    runs_root: Path = Path("runs/mlp"),
    force_retrain: bool = False,
    device: Optional[str] = None,
) -> Dict[str, Any]:
    run_id = make_mlp_run_id(cfg)
    run_dir = runs_root / run_id
    metrics_path = run_dir / "val_metrics.json"
    best_path = run_dir / "checkpoints" / "best.pt"
    preds_path = run_dir / "preds_val.npz"

    if metrics_path.exists() and best_path.exists() and not force_retrain:
        with open(metrics_path, encoding="utf-8") as f:
            metrics = json.load(f)
        print(
            f"[{run_id}] ya completado -> CE val: {metrics['summary']['ce_mean']:.4f} | "
            f"MAE (30 celdas): {metrics['summary']['mae_active_30']:.3f}"
        )
        return metrics

    dispositivo = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)

    rng_masks = np.random.default_rng(cfg.seed + 1)
    gen_order = torch.Generator().manual_seed(cfg.seed + 2)

    # Carga de splits congelados
    split_train = load_processed_splits("train")
    feats_train = build_features(split_train)
    feats_val = build_features(load_processed_splits("val"))
    masks_val = load_eval_masks("val")
    train_means = split_train["y_scores"].mean(axis=0)

    n_train = len(feats_train["qa"])
    aux_train = features_to_device(feats_train, dispositivo)
    aux_val = features_to_device(feats_val, dispositivo)

    m_cfg = MLPConfig(hidden_dims=cfg.hidden_dims, dropout=cfg.dropout, use_aux=cfg.use_aux)
    model = MaskedMLP(m_cfg).to(dispositivo)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    print(
        f"[{run_id}] entrenando en {dispositivo} | params={model.n_parameters():,} | "
        f"in_dim={model.in_dim}"
    )

    best_ce = float("inf")
    best_epoch = 0
    best_state: Optional[Dict[str, torch.Tensor]] = None
    epochs_no_improve = 0
    total_steps = 0
    samples_seen = 0
    t_start = time.time()
    history: List[Dict[str, Any]] = []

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
            mask = sample_training_masks(len(idx_np), rng=rng_masks, qi_batch=feats_train["qi"][idx_np])
            qa_in = apply_mask_to_qa(qa_batch, mask, fill_value=MASK_TOKEN)

            batch = make_batch(aux_train, idx.to(dispositivo), qa_in, dispositivo)
            logits = model(batch)
            loss, _ = masked_reconstruction_loss(
                logits,
                torch.as_tensor(qa_batch, device=dispositivo),
                torch.as_tensor(mask, device=dispositivo),
                ordinal_lambda=0.0,
            )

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
        train_ce = loss_sum / max(n_batches, 1)

        history.append(
            {
                "epoch": epoch,
                "train_ce": round(train_ce, 5),
                "val_ce": round(val_ce, 5),
                "val_mae_30": round(val_mae30, 4),
                "seconds": round(time.time() - ep_t0, 2),
            }
        )

        if val_ce < best_ce - 1e-5:
            best_ce = val_ce
            best_epoch = epoch
            epochs_no_improve = 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            epochs_no_improve += 1

        if epoch == 1 or epoch % 5 == 0 or epochs_no_improve == 0:
            print(
                f"  ep {epoch:03d} | train_ce={train_ce:.4f} | val_ce={val_ce:.4f} | "
                f"val_mae30={val_mae30:.3f} | best={best_ce:.4f} (ep {best_epoch})"
            )

        if epochs_no_improve >= cfg.patience:
            print(f"[{run_id}] parada temprana en época {epoch} (mejor época: {best_epoch})")
            break

    train_seconds = time.time() - t_start
    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()

    # Evaluación final y exportación de predicciones del mejor checkpoint en val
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
            "val_ce": best_ce,
            "model_config": m_cfg.to_dict(),
            "train_config": cfg.to_dict(),
            "model_state": best_state,
        },
        best_path,
    )

    payload_npz = {name: arr.astype(np.float16) for name, arr in preds_val.items()}
    payload_npz["orig_row_id"] = feats_val["orig_row_id"].astype(np.int64)
    safe_save_npz(preds_path, **payload_npz)

    metrics_out = {
        "run_id": run_id,
        "model_type": "MaskedMLP",
        "model_config": m_cfg.to_dict(),
        "train_config": cfg.to_dict(),
        "budget": {
            "best_epoch": best_epoch,
            "epochs_run": len(history),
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
        f"MAE (30 celdas)={final_summary['mae_active_30']:.3f} | "
        f"Prorrateo={final_summary['prorate_mae_mean']:.3f}"
    )
    return metrics_out


def main() -> None:
    parser = argparse.ArgumentParser(description="Entrena el Baseline MLP con máscara (Integrante 4).")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    parser.add_argument("--hidden-dims", type=int, nargs="+", default=[256, 256, 128])
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--no-aux", action="store_true", help="Entrena variante solo-DASS sin TIPI ni demografía")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--max-epochs", type=int, default=120)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--force-retrain", action="store_true")
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    all_runs: List[Dict[str, Any]] = []
    for seed in args.seeds:
        cfg = MLPTrainConfig(
            hidden_dims=tuple(args.hidden_dims),
            dropout=args.dropout,
            use_aux=not args.no_aux,
            lr=args.lr,
            weight_decay=args.weight_decay,
            batch_size=args.batch_size,
            max_epochs=args.max_epochs,
            patience=args.patience,
            seed=seed,
        )
        all_runs.append(train_one_mlp(cfg, force_retrain=args.force_retrain, device=args.device))

    if len(all_runs) > 1:
        ces = [r["summary"]["ce_mean"] for r in all_runs]
        maes = [r["summary"]["mae_active_30"] for r in all_runs]
        print("\n=== RESUMEN MULTI-SEMILLA MLP ===")
        print(f"Semillas: {[r['train_config']['seed'] for r in all_runs]}")
        print(f"CE val     : {np.mean(ces):.4f} ± {np.std(ces, ddof=1):.4f}")
        print(f"MAE (30 c.): {np.mean(maes):.4f} ± {np.std(maes, ddof=1):.4f}")


if __name__ == "__main__":
    main()