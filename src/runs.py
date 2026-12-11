"""Persistencia y recuperación de corridas de entrenamiento (Integrante 3).

Objetivo: que ningún entrenamiento tenga que repetirse sin necesidad.

Cada corrida vive en `runs/pretrain/<run_id>/` y contiene:
  config.json           configuración completa, huella, commit del código y huella de los datos
  status.json           estado (running | completed | failed), época, motivo de parada
  environment.json      versiones y hardware
  history.jsonl         una línea por época
  train.log             registro técnico
  checkpoints/last.pt   estado recuperable completo (modelo, optimizador, generadores aleatorios)
  checkpoints/best.pt   pesos del mejor modelo en validación (inferencia)
  val_metrics.json      métricas finales por escenario
  preds_val.npz         predicciones en validación (formato común del equipo)

Reglas:
  - `run_id` se deriva de la configuración; cambiar una condición crea otra corrida.
  - Toda escritura es atómica (archivo temporal + renombrado).
  - Corrida completa con la misma huella -> se carga; incompleta -> se reanuda;
    inexistente -> se entrena. Reentrenar exige `force_retrain` y la corrida previa
    se mueve a `runs/_archive/`; nunca se borra.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import socket
import subprocess
import sys
import time
from dataclasses import dataclass, asdict, fields
from pathlib import Path
from typing import Any, Dict, List, Optional

from .constants import PROJECT_ROOT, PROCESSED_DIR

RUNS_ROOT = PROJECT_ROOT / "runs"

# Versión del procedimiento de entrenamiento. Se incrementa a mano si cambia algo
# que altere los resultados (pérdida, muestreo, criterio de parada), para que las
# corridas anteriores no se confundan con las nuevas.
ALGO_VERSION = 1

DATA_FILES = ["dass42_splits.npz", "eval_masks.npz", "dataset_metadata.json"]


# --------------------------------------------------------------------------- #
# Configuración de una corrida
# --------------------------------------------------------------------------- #

@dataclass
class PretrainConfig:
    """Condiciones experimentales completas de una corrida de la Fase 1."""

    # Arquitectura
    d_model: int = 64
    n_layers: int = 3
    n_heads: int = 4
    ff_mult: int = 2
    dropout: float = 0.1
    use_aux: bool = True           # False = variante solo-DASS
    use_position: bool = False     # True = variante declarada con posición Q#I
    # Enmascaramiento y pérdida
    p_full_block: float = 0.0      # > 0 = variante declarada con bloques completos
    ordinal_lambda: float = 0.0    # > 0 = variante con término ordinal
    # Optimización
    lr: float = 5e-4
    weight_decay: float = 1e-2
    batch_size: int = 256
    max_epochs: int = 150
    patience: int = 12
    min_delta: float = 1e-4
    grad_clip: float = 1.0
    seed: int = 42
    # Solo para pruebas rápidas: usar las primeras N filas de train (0 = todas)
    limit_train: int = 0
    # Etiqueta libre opcional que se añade al identificador
    tag: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "PretrainConfig":
        known = {f.name for f in fields(cls)}
        unknown = set(d) - known
        if unknown:
            raise ValueError(f"Campos desconocidos en la configuración: {sorted(unknown)}")
        return cls(**d)


# Campos que aparecen de forma legible en el identificador de la corrida.
_ID_FIELDS = {"d_model", "n_layers", "n_heads", "use_aux", "use_position", "p_full_block", "ordinal_lambda", "seed", "tag"}


def _fmt_number(x: float) -> str:
    return f"{x:g}".replace(".", "p").replace("-", "m")


def make_run_id(cfg: PretrainConfig) -> str:
    """Identificador legible y determinista, p. ej. `d64_L3_H4_aux1_pos0_blk0_ord0_seed42`.

    Si algún hiperparámetro que no aparece en el nombre difiere de su valor por
    defecto, se añade un sufijo `_cfgXXXXXX` para que sea otra corrida.
    """
    rid = (
        f"d{cfg.d_model}_L{cfg.n_layers}_H{cfg.n_heads}"
        f"_aux{int(cfg.use_aux)}_pos{int(cfg.use_position)}"
        f"_blk{_fmt_number(round(cfg.p_full_block * 100, 4))}"
        f"_ord{_fmt_number(cfg.ordinal_lambda)}_seed{cfg.seed}"
    )
    default = PretrainConfig()
    other = {
        f.name: getattr(cfg, f.name)
        for f in fields(cfg)
        if f.name not in _ID_FIELDS and getattr(cfg, f.name) != getattr(default, f.name)
    }
    if other:
        digest = hashlib.sha256(json.dumps(other, sort_keys=True).encode()).hexdigest()[:6]
        rid += f"_cfg{digest}"
    if cfg.tag:
        rid += f"_{cfg.tag}"
    return rid


# --------------------------------------------------------------------------- #
# Huellas
# --------------------------------------------------------------------------- #

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def data_fingerprint(processed_dir: Path = PROCESSED_DIR) -> Dict[str, str]:
    """Huella de los artefactos congelados del Integrante 1 que usa la corrida."""
    return {name: sha256_file(processed_dir / name) for name in DATA_FILES}


def config_fingerprint(cfg: PretrainConfig, data_hashes: Dict[str, str]) -> str:
    """Huella de las condiciones experimentales: configuración + datos + versión del procedimiento."""
    payload = {"config": cfg.to_dict(), "data": data_hashes, "algo_version": ALGO_VERSION}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def git_commit() -> str:
    """Commit del código en uso.

    En un clon de git se consulta directamente. En una copia sin `.git` (la que
    `tools/colab_sync.py push` sube al entorno de Colab) se lee del archivo
    `CODE_COMMIT`, que ese mismo comando escribe al empaquetar.
    """
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, capture_output=True, text=True, timeout=10
        )
        if out.returncode == 0 and out.stdout.strip():
            return out.stdout.strip()
    except Exception:
        pass
    try:
        return (PROJECT_ROOT / "CODE_COMMIT").read_text(encoding="utf-8").strip() or "desconocido"
    except Exception:
        return "desconocido"


def collect_environment(device: str) -> Dict[str, Any]:
    import numpy as np
    import torch

    env = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": np.__version__,
        "torch": torch.__version__,
        "device": device,
        "cuda_available": bool(torch.cuda.is_available()),
        "cpu_count": os.cpu_count(),
    }
    if torch.cuda.is_available():
        env["cuda_version"] = torch.version.cuda
        env["gpu_name"] = torch.cuda.get_device_name(0)
        env["gpu_memory_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2)
    return env


# --------------------------------------------------------------------------- #
# Escritura atómica
# --------------------------------------------------------------------------- #

def _fsync_replace(tmp: Path, final: Path) -> None:
    with open(tmp, "rb") as f:
        os.fsync(f.fileno())
    os.replace(tmp, final)


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Nombre único por proceso: `runs/INDEX.md` lo pueden escribir varias colas a la vez.
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
        f.flush()
    _fsync_replace(tmp, path)


def atomic_write_json(path: Path, obj: Any) -> None:
    atomic_write_text(path, json.dumps(obj, indent=2, ensure_ascii=False) + "\n")


def atomic_torch_save(obj: Any, path: Path) -> None:
    import torch

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    _fsync_replace(tmp, path)


def atomic_savez(path: Path, **arrays) -> None:
    import numpy as np

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    _fsync_replace(tmp, path)


def read_json(path: Path) -> Any:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# --------------------------------------------------------------------------- #
# Directorio de una corrida
# --------------------------------------------------------------------------- #

class RunDir:
    """Rutas de los artefactos de una corrida."""

    def __init__(self, run_id: str, runs_root: Path = RUNS_ROOT, phase: str = "pretrain"):
        self.run_id = run_id
        self.runs_root = Path(runs_root)
        self.root = self.runs_root / phase / run_id
        self.config = self.root / "config.json"
        self.status = self.root / "status.json"
        self.environment = self.root / "environment.json"
        self.history = self.root / "history.jsonl"
        self.log = self.root / "train.log"
        self.ckpt_dir = self.root / "checkpoints"
        self.last = self.ckpt_dir / "last.pt"
        self.best = self.ckpt_dir / "best.pt"
        self.val_metrics = self.root / "val_metrics.json"
        self.preds_val = self.root / "preds_val.npz"
        self.lock = self.root / ".lock"

    def read_status(self) -> Optional[Dict[str, Any]]:
        return read_json(self.status) if self.status.exists() else None

    def is_complete(self) -> bool:
        st = self.read_status()
        return bool(
            st
            and st.get("state") == "completed"
            and self.best.exists()
            and self.val_metrics.exists()
            and self.config.exists()
        )


def decide_action(run: RunDir, fingerprint: str) -> str:
    """Decide qué hacer con una corrida: 'load', 'resume' o 'train'.

    Lanza un error si en el mismo directorio hay una corrida con otra huella:
    eso indicaría condiciones experimentales distintas bajo el mismo nombre.
    """
    if not run.root.exists() or not run.config.exists():
        return "train"
    stored = read_json(run.config).get("fingerprint")
    if stored != fingerprint:
        raise RuntimeError(
            f"La corrida {run.run_id} ya existe con otra huella de configuración o de datos "
            f"({str(stored)[:12]}… frente a {fingerprint[:12]}…). No se sobrescribe. "
            "Usa una etiqueta distinta (tag) o force_retrain para archivarla y repetirla."
        )
    if run.is_complete():
        return "load"
    if run.last.exists():
        return "resume"
    return "train"


def archive_run(run: RunDir) -> Path:
    """Mueve una corrida existente a `runs/_archive/` (nunca se borra)."""
    dest_dir = run.runs_root / "_archive"
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / f"{run.run_id}__{time.strftime('%Y%m%d_%H%M%S')}"
    shutil.move(str(run.root), str(dest))
    return dest


# --------------------------------------------------------------------------- #
# Bloqueo simple contra corridas concurrentes sobre los mismos artefactos
# --------------------------------------------------------------------------- #

def live_lock_owner(run: RunDir) -> Optional[int]:
    """PID de otro proceso vivo de esta máquina que tiene bloqueada la corrida, o None.

    Un bloqueo de otra máquina, o de un proceso que ya no existe, se considera
    caducado: quedó de una sesión interrumpida y no debe impedir la reanudación.
    """
    if not run.lock.exists():
        return None
    try:
        info = read_json(run.lock)
    except Exception:
        return None
    pid = info.get("pid")
    if info.get("host") != socket.gethostname() or not isinstance(pid, int) or pid == os.getpid():
        return None
    try:
        os.kill(pid, 0)
    except PermissionError:
        return pid          # existe, pero pertenece a otro usuario
    except OSError:
        return None
    return pid


def acquire_lock(run: RunDir) -> None:
    run.root.mkdir(parents=True, exist_ok=True)
    payload = json.dumps({"pid": os.getpid(), "host": socket.gethostname(), "time": time.time()})
    for _ in range(2):
        try:
            fd = os.open(run.lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)   # creación exclusiva
        except FileExistsError:
            owner = live_lock_owner(run)
            if owner is not None:
                raise RuntimeError(f"La corrida {run.run_id} está siendo escrita por otro proceso (pid {owner}).")
            try:
                run.lock.unlink()        # bloqueo caducado
            except FileNotFoundError:
                pass
            continue
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(payload)
        return
    raise RuntimeError(f"No se pudo bloquear la corrida {run.run_id}: otro proceso la tomó a la vez.")


def release_lock(run: RunDir) -> None:
    try:
        run.lock.unlink()
    except FileNotFoundError:
        pass


# --------------------------------------------------------------------------- #
# Índice de corridas
# --------------------------------------------------------------------------- #

_BLOCK_SUBSCALE = {"block_dep_100": 0, "block_anx_100": 1, "block_str_100": 2}


def mae_hidden_mean(scenarios: Dict[str, Any], key: str = "mae") -> Optional[float]:
    """MAE medio sobre las celdas escenario × subescala que tienen ítems ocultos.

    En los escenarios de subescala completa (`block_*_100`) solo una subescala
    tiene ítems ocultos; las otras dos tienen error cero por construcción y no
    se promedian. Con los 12 escenarios del contrato son 30 celdas, no 36.
    """
    vals: List[float] = []
    for name, sc in scenarios.items():
        if key not in sc:
            return None
        v = list(sc[key])
        vals += [v[_BLOCK_SUBSCALE[name]]] if name in _BLOCK_SUBSCALE else v
    return float(sum(vals) / len(vals)) if vals else None


def list_runs(runs_root: Path = RUNS_ROOT, phase: str = "pretrain") -> List[Dict[str, Any]]:
    """Resumen de todas las corridas guardadas (sin cargar pesos)."""
    base = Path(runs_root) / phase
    rows: List[Dict[str, Any]] = []
    if not base.exists():
        return rows
    for d in sorted(p for p in base.iterdir() if p.is_dir()):
        run = RunDir(d.name, runs_root, phase)
        if not run.config.exists():
            continue
        cfg = read_json(run.config)
        st = run.read_status() or {}
        env = read_json(run.environment) if run.environment.exists() else {}
        row = {
            "run_id": d.name,
            "state": st.get("state", "desconocido"),
            "epochs_run": st.get("epoch"),
            "best_epoch": st.get("best_epoch"),
            "best_val_ce": st.get("best_metric"),
            "stop_reason": st.get("stop_reason"),
            "gpu": env.get("gpu_name", env.get("device", "")),
            "config": cfg.get("config", {}),
        }
        if run.val_metrics.exists():
            vm = read_json(run.val_metrics)
            # Solo celdas con ítems ocultos (el `summary.mae_mean` guardado promedia también 6 ceros triviales).
            row["val_mae_mean"] = mae_hidden_mean(vm.get("scenarios", {}), "mae")
            row["prorate_mae_mean"] = mae_hidden_mean(vm.get("scenarios", {}), "prorate_mae")
            row["train_seconds"] = vm.get("budget", {}).get("train_seconds")
            row["n_parameters"] = vm.get("budget", {}).get("n_parameters")
        rows.append(row)
    return rows


def write_index(runs_root: Path = RUNS_ROOT, phase: str = "pretrain") -> Path:
    """Genera `runs/INDEX.md` con una tabla de todas las corridas."""
    rows = list_runs(runs_root, phase)

    def fmt(x, nd=4):
        return "" if x is None else (f"{x:.{nd}f}" if isinstance(x, float) else str(x))

    lines = [
        "# Índice de corridas (generado automáticamente; no editar a mano)",
        "",
        "Fase 1: preentrenamiento por enmascaramiento. Métricas calculadas solo en `val`.",
        "",
        "| Corrida | Estado | Épocas | Mejor época | CE val (oculto) | MAE val medio | MAE prorrateo | Parámetros | Tiempo (s) | Equipo |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| `{r['run_id']}` | {r['state']} | {fmt(r['epochs_run'])} | {fmt(r['best_epoch'])} "
            f"| {fmt(r['best_val_ce'])} | {fmt(r.get('val_mae_mean'), 3)} | {fmt(r.get('prorate_mae_mean'), 3)} "
            f"| {fmt(r.get('n_parameters'))} | {fmt(r.get('train_seconds'), 0)} | {r['gpu']} |"
        )
    lines += [
        "",
        "- CE val (oculto): entropía cruzada en las celdas ocultas, promediada sobre los 12 escenarios congelados de `val` (criterio de parada).",
        "- MAE val medio: error absoluto medio del puntaje por subescala, promediado sobre los 12 escenarios y las subescalas "
        "con ítems ocultos (30 celdas; en los escenarios de subescala completa solo cuenta la subescala oculta).",
        "- MAE prorrateo: la misma cantidad para el prorrateo clínico por subescala (referencia).",
    ]
    out = Path(runs_root) / "INDEX.md"
    atomic_write_text(out, "\n".join(lines) + "\n")
    return out
