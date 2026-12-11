"""Fase 1: preentrenamiento autosupervisado por enmascaramiento (Integrante 3).

En cada lote se ocultan respuestas con el muestreador del contrato
(`sample_training_masks`, mezcla de omisión aleatoria, abandono y bloque) y el
modelo aprende a reconstruirlas. La pérdida es la entropía cruzada calculada
solo en las celdas ocultas.

Criterio de parada (fijado antes de entrenar): entropía cruzada en celdas
ocultas, promediada sobre las 12 máscaras congeladas de `val`. `test` no se usa.

Recuperación: si la corrida ya está completa se carga sin entrenar; si quedó
incompleta se reanuda desde `checkpoints/last.pt`; solo se entrena desde cero
cuando no existe. Ver `src/runs.py`.

Ejemplos:
    python3 -m src.pretrain                              # corrida base (d=64, L=3, semilla 42)
    python3 -m src.pretrain --d-model 128 --n-layers 4
    python3 -m src.pretrain --no-aux                     # variante solo-DASS
    python3 -m src.pretrain --use-position               # variante declarada con posición Q#I
"""

from __future__ import annotations

import argparse
import logging
import random
import time
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch

from .constants import DEP_IDX, ANX_IDX, STR_IDX
from .data_pipeline import load_processed_splits
from .features import MASK_TOKEN, build_features
from .masking import apply_mask_to_qa, load_eval_masks, sample_training_masks
from .models.tabular_transformer import TabularTransformer, TransformerConfig, masked_reconstruction_loss
from .predict import evaluate_scenarios, features_to_device, make_batch, save_predictions, summarize_metrics
from .runs import (
    RUNS_ROOT,
    PretrainConfig,
    RunDir,
    acquire_lock,
    archive_run,
    atomic_torch_save,
    atomic_write_json,
    atomic_write_text,
    collect_environment,
    config_fingerprint,
    data_fingerprint,
    decide_action,
    git_commit,
    make_run_id,
    read_json,
    release_lock,
    write_index,
    live_lock_owner,
)

_SUBSCALES = [np.array(DEP_IDX), np.array(ANX_IDX), np.array(STR_IDX)]


def sample_masks(
    batch_size: int,
    rng: np.random.Generator,
    qi_batch: np.ndarray,
    p_full_block: float = 0.0,
) -> np.ndarray:
    """Máscaras de entrenamiento (`True` = oculto).

    Con `p_full_block == 0` es exactamente el muestreador del contrato del
    Integrante 1 con sus valores por defecto. Con `p_full_block > 0` (variante
    declarada) una fracción de las filas se reemplaza por una subescala oculta
    completa, patrón que el muestreador original produce en cerca del 2 % de las filas.
    """
    mask = sample_training_masks(batch_size, rng=rng, qi_batch=qi_batch)
    if p_full_block > 0:
        replace = rng.random(batch_size) < p_full_block
        which = rng.integers(0, 3, size=batch_size)
        for i in np.where(replace)[0]:
            mask[i] = False
            mask[i, _SUBSCALES[which[i]]] = True
    return mask


def model_config_from(cfg: PretrainConfig) -> TransformerConfig:
    return TransformerConfig(
        d_model=cfg.d_model,
        n_layers=cfg.n_layers,
        n_heads=cfg.n_heads,
        ff_mult=cfg.ff_mult,
        dropout=cfg.dropout,
        use_aux=cfg.use_aux,
        use_position=cfg.use_position,
    )


def _get_logger(run: RunDir) -> logging.Logger:
    logger = logging.getLogger(f"pretrain.{run.run_id}.{id(run)}")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    handler = logging.FileHandler(run.log, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s | %(message)s"))
    logger.addHandler(handler)
    return logger


def _write_history(run: RunDir, history: list) -> None:
    import json

    atomic_write_text(run.history, "".join(json.dumps(h, ensure_ascii=False) + "\n" for h in history))


def run_pretraining(
    cfg: PretrainConfig,
    runs_root: Path = RUNS_ROOT,
    force_retrain: bool = False,
    device: Optional[str] = None,
    session_epochs: Optional[int] = None,
    print_every: int = 1,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Ejecuta (o recupera) una corrida de preentrenamiento.

    Devuelve un diccionario con `run_id`, `action` ('load', 'resume' o 'train'),
    `state` y, si la corrida está completa, sus métricas de validación.

    `session_epochs` limita el número de épocas de esta invocación (la corrida
    queda incompleta y se reanuda en la siguiente); se usa para pruebas y para
    repartir un entrenamiento largo en varios bloques.
    """
    def say(msg: str) -> None:
        if verbose:
            print(msg, flush=True)

    run_id = make_run_id(cfg)
    run = RunDir(run_id, runs_root)
    data_hashes = data_fingerprint()
    fingerprint = config_fingerprint(cfg, data_hashes)

    if force_retrain and run.root.exists():
        owner = live_lock_owner(run)
        if owner is not None:
            raise RuntimeError(f"La corrida {run_id} está siendo escrita por otro proceso (pid {owner}); no se archiva.")
        archived = archive_run(run)
        say(f"[{run_id}] force_retrain: corrida anterior archivada en {archived}")

    action = decide_action(run, fingerprint)
    if action == "load":
        metrics = read_json(run.val_metrics)
        say(f"[{run_id}] corrida completa encontrada: se carga sin entrenar "
            f"(CE val {metrics['summary']['ce_mean']:.4f}, MAE val {metrics['summary']['mae_mean']:.3f})")
        return {"run_id": run_id, "action": "load", "state": "completed", "metrics": metrics, "run_dir": str(run.root)}

    # ------------------------------------------------------------------ #
    # Preparación
    # ------------------------------------------------------------------ #
    dispositivo = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    acquire_lock(run)
    logger = _get_logger(run)
    try:
        SEMILLA = cfg.seed
        random.seed(SEMILLA)
        np.random.seed(SEMILLA)
        torch.manual_seed(SEMILLA)
        rng_mascaras = np.random.default_rng(SEMILLA + 1)       # máscaras dinámicas
        gen_orden = torch.Generator().manual_seed(SEMILLA + 2)  # orden de los lotes

        # Datos: solo train y val (test no se carga en esta fase).
        split_train = load_processed_splits("train")
        feats_train = build_features(split_train)
        feats_val = build_features(load_processed_splits("val"))
        masks_val = load_eval_masks("val")
        train_means = split_train["y_scores"].mean(axis=0)
        if cfg.limit_train > 0:
            feats_train = {k: v[: cfg.limit_train] for k, v in feats_train.items()}
        n_train = len(feats_train["qa"])
        aux_train = features_to_device(feats_train, dispositivo)
        aux_val = features_to_device(feats_val, dispositivo)

        model = TabularTransformer(model_config_from(cfg)).to(dispositivo)
        optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

        state: Dict[str, Any] = {
            "epoch": 0,
            "step": 0,
            "samples_seen": 0,
            "train_seconds": 0.0,
            "best_metric": float("inf"),
            "best_epoch": 0,
            "epochs_without_improvement": 0,
            "finished_training": False,
            "stop_reason": None,
            "history": [],
        }

        # Copia del mejor modelo (en CPU). Se guarda también dentro de `last.pt`, de modo que
        # `last.pt` sea por sí solo un estado recuperable completo y `best.pt` se pueda rehacer.
        best_payload: Optional[Dict[str, Any]] = None

        if action == "resume":
            # Siempre a CPU: los estados aleatorios deben restaurarse desde tensores en CPU, y
            # `load_state_dict` copia los pesos y el estado del optimizador al dispositivo del modelo.
            ckpt = torch.load(run.last, map_location="cpu", weights_only=True)
            assert ckpt["fingerprint"] == fingerprint, "last.pt no corresponde a esta configuración"
            model.load_state_dict(ckpt["model_state"])
            optimizer.load_state_dict(ckpt["optimizer_state"])
            state = ckpt["state"]
            best_payload = ckpt.get("best")
            if state["best_epoch"] > 0:
                try:
                    best_epoch_on_disk = torch.load(run.best, map_location="cpu", weights_only=True)["epoch"]
                except FileNotFoundError:
                    best_epoch_on_disk = None
                if best_epoch_on_disk != state["best_epoch"]:
                    # Ocurre si la sesión anterior se cortó entre la escritura de best.pt y la de last.pt.
                    assert best_payload is not None and best_payload["epoch"] == state["best_epoch"], (
                        f"best.pt (época {best_epoch_on_disk}) no corresponde a last.pt "
                        f"(mejor época {state['best_epoch']}) y last.pt no trae copia del mejor modelo"
                    )
                    atomic_torch_save(best_payload, run.best)
                    logger.info("best.pt rehecho desde last.pt (mejor época %d)", state["best_epoch"])
                elif best_payload is None:
                    best_payload = torch.load(run.best, map_location="cpu", weights_only=True)
            random.setstate(_to_tuple(ckpt["rng"]["python"]))
            np.random.set_state(_numpy_legacy_state(ckpt["rng"]["numpy_legacy"]))
            torch.set_rng_state(ckpt["rng"]["torch_cpu"])
            if torch.cuda.is_available() and ckpt["rng"].get("torch_cuda") is not None:
                torch.cuda.set_rng_state_all(ckpt["rng"]["torch_cuda"])
            rng_mascaras.bit_generator.state = ckpt["rng"]["mask_rng"]
            gen_orden.set_state(ckpt["rng"]["order_generator"])
            say(f"[{run_id}] corrida incompleta encontrada: se reanuda desde la época {state['epoch']}")
            logger.info("Reanudación desde la época %d", state["epoch"])
        else:
            atomic_write_json(
                run.config,
                {
                    "run_id": run_id,
                    "phase": "pretrain",
                    "fingerprint": fingerprint,
                    "config": cfg.to_dict(),
                    "model_config": model_config_from(cfg).to_dict(),
                    "data_sha256": data_hashes,
                    "code_commit": git_commit(),
                    "created": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "n_parameters": model.n_parameters(),
                    "n_train_rows": n_train,
                    "stopping_criterion": "CE en celdas ocultas, media de los 12 escenarios congelados de val",
                },
            )
            say(f"[{run_id}] no existe una corrida compatible: se entrena desde cero "
                f"({model.n_parameters():,} parámetros, {n_train:,} filas, dispositivo {dispositivo})")
            logger.info("Inicio desde cero en %s", dispositivo)

        atomic_write_json(run.environment, collect_environment(str(dispositivo)))

        def write_status(state_name: str) -> None:
            atomic_write_json(
                run.status,
                {
                    "state": state_name,
                    "epoch": state["epoch"],
                    "max_epochs": cfg.max_epochs,
                    "best_epoch": state["best_epoch"],
                    "best_metric": state["best_metric"] if np.isfinite(state["best_metric"]) else None,
                    "stop_reason": state["stop_reason"],
                    "optimizer_steps": state["step"],
                    "train_seconds": round(state["train_seconds"], 2),
                    "updated": time.strftime("%Y-%m-%d %H:%M:%S"),
                },
            )

        def save_last() -> None:
            atomic_torch_save(
                {
                    "fingerprint": fingerprint,
                    "run_id": run_id,
                    "model_state": model.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "state": state,
                    "best": best_payload,
                    "rng": {
                        "python": random.getstate(),
                        "numpy_legacy": _numpy_legacy_to_plain(np.random.get_state()),
                        "torch_cpu": torch.get_rng_state(),
                        "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                        "mask_rng": rng_mascaras.bit_generator.state,
                        "order_generator": gen_orden.get_state(),
                    },
                },
                run.last,
            )

        write_status("running")

        # ------------------------------------------------------------------ #
        # Bucle de entrenamiento
        # ------------------------------------------------------------------ #
        epochs_this_session = 0
        while not state["finished_training"]:
            if state["epoch"] >= cfg.max_epochs:
                state["finished_training"], state["stop_reason"] = True, "max_epochs"
                break
            if session_epochs is not None and epochs_this_session >= session_epochs:
                say(f"[{run_id}] límite de épocas de esta sesión alcanzado; la corrida queda incompleta y reanudable")
                logger.info("Sesión interrumpida en la época %d", state["epoch"])
                write_status("running")
                return {"run_id": run_id, "action": action, "state": "running", "epoch": state["epoch"], "run_dir": str(run.root)}

            epoca = state["epoch"] + 1
            t0 = time.time()
            model.train()
            orden = torch.randperm(n_train, generator=gen_orden)
            suma_perdida, suma_ce, n_lotes = 0.0, 0.0, 0
            for inicio in range(0, n_train, cfg.batch_size):
                idx = orden[inicio : inicio + cfg.batch_size]
                idx_np = idx.numpy()
                qa_lote = feats_train["qa"][idx_np]
                mask = sample_masks(len(idx_np), rng_mascaras, feats_train["qi"][idx_np], cfg.p_full_block)
                qa_in = apply_mask_to_qa(qa_lote, mask, fill_value=MASK_TOKEN)

                lote = make_batch(aux_train, idx.to(dispositivo), qa_in, dispositivo)
                logits = model(lote)
                perdida, partes = masked_reconstruction_loss(
                    logits,
                    torch.as_tensor(qa_lote, device=dispositivo),
                    torch.as_tensor(mask, device=dispositivo),
                    cfg.ordinal_lambda,
                )
                optimizer.zero_grad(set_to_none=True)
                perdida.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                optimizer.step()

                suma_perdida += perdida.item()
                suma_ce += partes["ce"].item()
                n_lotes += 1
                state["step"] += 1
                state["samples_seen"] += len(idx_np)
            t_train = time.time() - t0

            # Validación con las 12 máscaras congeladas (sin tocar test).
            t1 = time.time()
            val = evaluate_scenarios(model, feats_val, masks_val, dispositivo, aux=aux_val)
            resumen = summarize_metrics(val)
            t_eval = time.time() - t1

            state["epoch"] = epoca
            state["train_seconds"] += t_train
            metric = resumen["ce_mean"]
            mejoro = metric < state["best_metric"] - cfg.min_delta
            if mejoro:
                state["best_metric"], state["best_epoch"] = metric, epoca
                state["epochs_without_improvement"] = 0
                best_payload = {
                    "model_state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                    "model_config": model_config_from(cfg).to_dict(),
                    "run_id": run_id,
                    "fingerprint": fingerprint,
                    "epoch": epoca,
                    "best_metric": metric,
                }
                atomic_torch_save(best_payload, run.best)
            else:
                state["epochs_without_improvement"] += 1

            state["history"].append(
                {
                    "epoch": epoca,
                    "train_loss": suma_perdida / n_lotes,
                    "train_ce": suma_ce / n_lotes,
                    "val_ce_mean": resumen["ce_mean"],
                    "val_mae_mean": resumen["mae_mean"],
                    "val_acc_mean": resumen["acc_mean"],
                    "val_ce": {k: v["ce"] for k, v in val.items()},
                    "val_mae": {k: v["mae"] for k, v in val.items()},
                    "is_best": bool(mejoro),
                    "lr": cfg.lr,
                    "optimizer_steps": state["step"],
                    "seconds_train": round(t_train, 3),
                    "seconds_eval": round(t_eval, 3),
                }
            )
            if state["epochs_without_improvement"] >= cfg.patience:
                state["finished_training"], state["stop_reason"] = True, "early_stopping"
            elif epoca >= cfg.max_epochs:
                state["finished_training"], state["stop_reason"] = True, "max_epochs"

            # Persistencia al final de cada época: primero el checkpoint, luego los textos.
            save_last()
            _write_history(run, state["history"])
            write_status("running")
            epochs_this_session += 1

            linea = (
                f"Época {epoca}/{cfg.max_epochs} | pérdida {suma_perdida / n_lotes:.4f} | "
                f"val CE {resumen['ce_mean']:.4f} | val MAE {resumen['mae_mean']:.3f} | "
                f"tiempo {t_train + t_eval:.1f}s{' | mejor' if mejoro else ''}"
            )
            logger.info(linea)
            if epoca % print_every == 0 or state["finished_training"] or epoca == 1:
                say(f"[{run_id}] {linea}")

        # ------------------------------------------------------------------ #
        # Cierre: métricas finales con el mejor modelo y predicciones en val
        # ------------------------------------------------------------------ #
        best = torch.load(run.best, map_location=dispositivo, weights_only=True)
        model.load_state_dict(best["model_state"])
        final, predicciones = evaluate_scenarios(
            model, feats_val, masks_val, dispositivo,
            train_subscale_means=train_means, return_predictions=True, aux=aux_val,
        )
        metrics = {
            "run_id": run_id,
            "split": "val",
            "best_epoch": state["best_epoch"],
            "summary": summarize_metrics(final),
            "scenarios": final,
            "budget": {
                "epochs_run": state["epoch"],
                "best_epoch": state["best_epoch"],
                "optimizer_steps": state["step"],
                "samples_seen": state["samples_seen"],
                "train_seconds": round(state["train_seconds"], 2),
                "n_parameters": model.n_parameters(),
                "batch_size": cfg.batch_size,
                "stop_reason": state["stop_reason"],
            },
            "subscale_order": ["depression", "anxiety", "stress"],
        }
        save_predictions(run.preds_val, predicciones, feats_val["orig_row_id"])
        atomic_write_json(run.val_metrics, metrics)
        # `last.pt` no se vuelve a escribir aquí: el de la última época ya registra el fin del
        # entrenamiento y conserva los pesos de esa época. (Hasta el commit 809c6d1 se reescribía
        # tras recargar el mejor modelo, por lo que en las corridas guardadas hasta entonces
        # `last.pt` de una corrida completa tiene los mismos pesos que `best.pt`.)
        write_status("completed")
        try:
            write_index(runs_root)      # el índice es derivado: un fallo aquí no invalida la corrida
        except Exception:
            logger.exception("No se pudo actualizar runs/INDEX.md")
        say(f"[{run_id}] completada: {state['epoch']} épocas ({state['stop_reason']}), mejor época "
            f"{state['best_epoch']}, CE val {metrics['summary']['ce_mean']:.4f}, MAE val "
            f"{metrics['summary']['mae_mean']:.3f} (prorrateo {metrics['summary']['prorate_mae_mean']:.3f}), "
            f"{state['train_seconds']:.0f}s de entrenamiento")
        logger.info("Corrida completada")
        return {"run_id": run_id, "action": action, "state": "completed", "metrics": metrics, "run_dir": str(run.root)}
    except Exception as exc:
        logger.exception("Fallo en la corrida")
        try:
            prev = run.read_status() or {}
            prev.update({"state": "failed", "error": repr(exc), "updated": time.strftime("%Y-%m-%d %H:%M:%S")})
            atomic_write_json(run.status, prev)
        except Exception:
            pass
        raise
    finally:
        for h in list(logger.handlers):
            h.close()
            logger.removeHandler(h)
        release_lock(run)


# --------------------------------------------------------------------------- #
# Utilidades para guardar estados aleatorios con tipos simples (carga segura)
# --------------------------------------------------------------------------- #

def _to_tuple(obj):
    """Convierte listas anidadas en tuplas (formato que exige `random.setstate`)."""
    if isinstance(obj, (list, tuple)):
        return tuple(_to_tuple(x) for x in obj)
    return obj


def _numpy_legacy_to_plain(state) -> Dict[str, Any]:
    name, keys, pos, has_gauss, cached = state
    return {"name": name, "keys": torch.as_tensor(keys.astype(np.int64)), "pos": int(pos),
            "has_gauss": int(has_gauss), "cached_gaussian": float(cached)}


def _numpy_legacy_state(plain: Dict[str, Any]):
    return (plain["name"], plain["keys"].cpu().numpy().astype(np.uint32), plain["pos"],
            plain["has_gauss"], plain["cached_gaussian"])


# --------------------------------------------------------------------------- #
# Línea de comandos
# --------------------------------------------------------------------------- #

def build_parser() -> argparse.ArgumentParser:
    d = PretrainConfig()
    p = argparse.ArgumentParser(description="Fase 1: preentrenamiento por enmascaramiento (Integrante 3)")
    p.add_argument("--d-model", type=int, default=d.d_model)
    p.add_argument("--n-layers", type=int, default=d.n_layers)
    p.add_argument("--n-heads", type=int, default=d.n_heads)
    p.add_argument("--ff-mult", type=int, default=d.ff_mult)
    p.add_argument("--dropout", type=float, default=d.dropout)
    p.add_argument("--no-aux", action="store_true", help="variante solo-DASS (sin TIPI ni demografía)")
    p.add_argument("--use-position", action="store_true", help="variante declarada con posición Q#I")
    p.add_argument("--p-full-block", type=float, default=d.p_full_block, help="variante declarada con bloques completos")
    p.add_argument("--ordinal-lambda", type=float, default=d.ordinal_lambda)
    p.add_argument("--lr", type=float, default=d.lr)
    p.add_argument("--weight-decay", type=float, default=d.weight_decay)
    p.add_argument("--batch-size", type=int, default=d.batch_size)
    p.add_argument("--max-epochs", type=int, default=d.max_epochs)
    p.add_argument("--patience", type=int, default=d.patience)
    p.add_argument("--min-delta", type=float, default=d.min_delta)
    p.add_argument("--grad-clip", type=float, default=d.grad_clip)
    p.add_argument("--seed", type=int, default=d.seed)
    p.add_argument("--limit-train", type=int, default=d.limit_train, help="primeras N filas de train (pruebas y curva de aprendizaje por tamaño de datos; el orden de train está barajado)")
    p.add_argument("--tag", type=str, default=d.tag)
    p.add_argument("--runs-root", type=Path, default=RUNS_ROOT)
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--session-epochs", type=int, default=None, help="máximo de épocas en esta invocación")
    p.add_argument("--print-every", type=int, default=1)
    p.add_argument("--force-retrain", action="store_true", help="archiva la corrida existente y la repite")
    return p


def config_from_args(args: argparse.Namespace) -> PretrainConfig:
    return PretrainConfig(
        d_model=args.d_model, n_layers=args.n_layers, n_heads=args.n_heads, ff_mult=args.ff_mult,
        dropout=args.dropout, use_aux=not args.no_aux, use_position=args.use_position,
        p_full_block=args.p_full_block, ordinal_lambda=args.ordinal_lambda, lr=args.lr,
        weight_decay=args.weight_decay, batch_size=args.batch_size, max_epochs=args.max_epochs,
        patience=args.patience, min_delta=args.min_delta, grad_clip=args.grad_clip, seed=args.seed,
        limit_train=args.limit_train, tag=args.tag,
    )


def main(argv=None) -> None:
    args = build_parser().parse_args(argv)
    run_pretraining(
        config_from_args(args),
        runs_root=args.runs_root,
        force_retrain=args.force_retrain,
        device=args.device,
        session_epochs=args.session_epochs,
        print_every=args.print_every,
    )


if __name__ == "__main__":
    main()
