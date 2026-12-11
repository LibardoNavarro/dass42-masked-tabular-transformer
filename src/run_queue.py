"""Ejecuta en orden las corridas solicitadas en `experiments/queue/` (Integrante 3).

Cada archivo `experiments/queue/<nombre>.json` describe una corrida:

    {"stage": "base", "note": "texto libre", "config": {"d_model": 64, "n_layers": 3, "seed": 42}}

Los campos de `config` son los de `PretrainConfig` (`src/runs.py`); los que no se
indican toman su valor por defecto. Las corridas ya completas se cargan sin
entrenar y las incompletas se reanudan, de modo que el mismo comando puede
repetirse sin riesgo tras una interrupción.

Ejemplos:
    python3 -m src.run_queue --list
    python3 -m src.run_queue --stage base
    python3 -m src.run_queue --only 01_base_d64_L3 --print-every 5
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List

from .constants import PROJECT_ROOT
from .runs import RUNS_ROOT, PretrainConfig, RunDir, make_run_id, write_index

QUEUE_DIR = PROJECT_ROOT / "experiments" / "queue"


def load_queue(queue_dir: Path = QUEUE_DIR) -> List[Dict[str, Any]]:
    """Lee la cola en orden alfabético de nombre de archivo."""
    entries = []
    for path in sorted(Path(queue_dir).glob("*.json")):
        with open(path, encoding="utf-8") as f:
            spec = json.load(f)
        cfg = PretrainConfig.from_dict(spec.get("config", {}))
        entries.append(
            {"name": path.stem, "stage": spec.get("stage", ""), "note": spec.get("note", ""),
             "config": cfg, "run_id": make_run_id(cfg)}
        )
    ids = [e["run_id"] for e in entries]
    assert len(ids) == len(set(ids)), "Hay dos entradas de la cola con la misma configuración"
    return entries


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Cola de corridas de preentrenamiento")
    p.add_argument("--queue-dir", type=Path, default=QUEUE_DIR)
    p.add_argument("--runs-root", type=Path, default=RUNS_ROOT)
    p.add_argument("--stage", type=str, default=None, help="ejecutar solo las entradas de esta etapa")
    p.add_argument("--only", type=str, nargs="*", default=None, help="nombres de entradas a ejecutar")
    p.add_argument("--list", action="store_true", help="mostrar la cola y su estado sin ejecutar nada")
    p.add_argument("--print-every", type=int, default=5)
    p.add_argument("--session-epochs", type=int, default=None)
    p.add_argument("--device", type=str, default=None)
    args = p.parse_args(argv)

    entries = load_queue(args.queue_dir)
    if args.stage:
        entries = [e for e in entries if e["stage"] == args.stage]
    if args.only:
        entries = [e for e in entries if e["name"] in set(args.only)]

    if args.list:
        for e in entries:
            run = RunDir(e["run_id"], args.runs_root)
            st = run.read_status() or {}
            estado = "completed" if run.is_complete() else st.get("state", "pendiente")
            print(f"{e['name']:28s} | {e['stage']:9s} | {estado:10s} | {e['run_id']}")
        return

    # Importación diferida: listar la cola no requiere PyTorch.
    from .pretrain import run_pretraining

    print(f"COLA: {len(entries)} corrida(s)", flush=True)
    resumen = []
    t0 = time.time()
    for i, e in enumerate(entries, 1):
        print(f"\n=== [{i}/{len(entries)}] {e['name']} -> {e['run_id']} ===", flush=True)
        res = run_pretraining(
            e["config"], runs_root=args.runs_root, device=args.device,
            session_epochs=args.session_epochs, print_every=args.print_every,
        )
        resumen.append((e["name"], res))

    try:
        write_index(args.runs_root)
    except Exception as exc:      # el índice es derivado; no debe abortar la cola
        print(f"AVISO: no se pudo actualizar INDEX.md ({exc!r})", flush=True)
    print(f"\nRESUMEN ({time.time() - t0:.0f} s)")
    for name, res in resumen:
        if res["state"] == "completed":
            s, b = res["metrics"]["summary"], res["metrics"]["budget"]
            print(f"{name:28s} | {res['action']:6s} | completed | época {b['best_epoch']}/{b['epochs_run']} | "
                  f"CE {s['ce_mean']:.4f} | MAE {s['mae_mean']:.3f} | prorrateo {s['prorate_mae_mean']:.3f} | "
                  f"{b['train_seconds']:.0f}s")
        else:
            print(f"{name:28s} | {res['action']:6s} | {res['state']} | época {res.get('epoch')}")
    print("COLA_TERMINADA", flush=True)


if __name__ == "__main__":
    main()
