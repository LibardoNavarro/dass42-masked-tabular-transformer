"""Transferencia de archivos entre este repositorio y un entorno de Colab creado por API.

Usa la interfaz HTTP del entorno (servidor Jupyter) descrita por la herramienta
`get_runtime` del conector de Colab:
  - Subir:    PUT {url}/api/contents/{ruta}   (JSON con el contenido en base64, < 50 MB)
  - Bajar:    GET {url}/files/{ruta}

La dirección y el token del entorno son credenciales temporales (caducan en una
hora aproximadamente) y NO se guardan en el repositorio: se leen de las variables
de entorno `COLAB_RUNTIME_URL` y `COLAB_RUNTIME_TOKEN`.

Uso:
    python3 tools/colab_sync.py push                      # sube el repositorio (HEAD + runs/) a /content/dass42.tar.gz
    python3 tools/colab_sync.py pull content/salida.tar.gz salida.tar.gz
    python3 tools/colab_sync.py pull-runs                 # baja /content/runs_out.tar.gz y lo extrae en runs/
    python3 tools/colab_sync.py pull-live                 # copia en vivo runs/pretrain/ (corridas completas y en curso)

Las rutas remotas son absolutas sin la barra inicial (`content/x` es `/content/x`).
"""

from __future__ import annotations

import base64
import json
import os
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MAX_UPLOAD_BYTES = 45 * 1024 * 1024


def _credentials() -> tuple[str, str]:
    url = os.environ.get("COLAB_RUNTIME_URL", "").rstrip("/")
    token = os.environ.get("COLAB_RUNTIME_TOKEN", "")
    if not url or not token:
        sys.exit("Define COLAB_RUNTIME_URL y COLAB_RUNTIME_TOKEN (credenciales temporales del entorno).")
    return url, token


def _curl(args: list[str]) -> str:
    out = subprocess.run(["curl", "-sS", "--fail-with-body", "-m", "600", *args], capture_output=True, text=True)
    if out.returncode != 0:
        sys.exit(f"Fallo de transferencia: {out.stderr.strip()[:400]} {out.stdout.strip()[:400]}")
    return out.stdout


def upload(local: Path, remote: str) -> None:
    url, token = _credentials()
    data = Path(local).read_bytes()
    if len(data) > MAX_UPLOAD_BYTES:
        sys.exit(f"{local} pesa {len(data) / 1e6:.1f} MB; supera el límite por solicitud.")
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump({"type": "file", "format": "base64", "content": base64.b64encode(data).decode()}, f)
        body = f.name
    try:
        _curl(["-X", "PUT", "-H", f"X-Colab-Runtime-Proxy-Token: {token}", "-H", "Content-Type: application/json",
               "--data-binary", f"@{body}", "-o", os.devnull, f"{url}/api/contents/{remote}"])
    finally:
        os.unlink(body)
    print(f"subido {local} -> /{remote} ({len(data) / 1e6:.2f} MB)")


def download(remote: str, local: Path) -> None:
    url, token = _credentials()
    local = Path(local)
    local.parent.mkdir(parents=True, exist_ok=True)
    tmp = local.with_name(local.name + ".part")
    _curl(["-H", f"X-Colab-Runtime-Proxy-Token: {token}", "-o", str(tmp), f"{url}/files/{remote}"])
    os.replace(tmp, local)
    print(f"bajado /{remote} -> {local} ({local.stat().st_size / 1e6:.2f} MB)")


def push_repo() -> None:
    """Empaqueta el código y los datos versionados (HEAD) más una copia ligera de `runs/`.

    De las corridas completas solo se suben los archivos que permiten reconocerlas
    y cargarlas sin reentrenar (configuración, estado, métricas y `best.pt`); de las
    incompletas se sube todo, para poder reanudarlas desde `last.pt`.
    """
    light = {"config.json", "status.json", "environment.json", "history.jsonl", "val_metrics.json", "best.pt"}
    with tempfile.TemporaryDirectory() as d:
        tar_path = Path(d) / "dass42.tar"
        subprocess.run(["git", "archive", "--format=tar", "-o", str(tar_path), "HEAD", "--", ".", ":!runs"],
                       cwd=PROJECT_ROOT, check=True)
        runs = PROJECT_ROOT / "runs"
        if runs.exists():
            with tarfile.open(tar_path, "a") as tar:
                for p in sorted(runs.rglob("*")):
                    if not p.is_file() or p.name.endswith((".lock", ".tmp", ".part")):
                        continue
                    rel = p.relative_to(PROJECT_ROOT)
                    parts = rel.parts
                    if len(parts) >= 3 and parts[1] == "_archive":
                        continue
                    if len(parts) >= 4 and parts[1] == "pretrain":
                        if _local_complete(runs / "pretrain" / parts[2]) and p.name not in light:
                            continue
                    tar.add(p, arcname=rel.as_posix())
        gz = Path(d) / "dass42.tar.gz"
        subprocess.run(f"gzip -c {tar_path} > {gz}", shell=True, check=True)
        upload(gz, "content/dass42.tar.gz")


def pull_runs(remote: str = "content/runs_out.tar.gz") -> None:
    """Baja un tar.gz con rutas `runs/...` y lo extrae sin sobrescribir corridas completas."""
    with tempfile.TemporaryDirectory() as d:
        local = Path(d) / "runs_out.tar.gz"
        download(remote, local)
        with tarfile.open(local) as tar:
            members = [m for m in tar.getmembers() if m.name.startswith("runs/") and ".." not in m.name]
            tar.extractall(PROJECT_ROOT, members=members, filter="data")
        print(f"extraídos {len(members)} elementos en runs/")

def _curl_try(args: list[str]) -> tuple[bool, str]:
    """Como `_curl`, pero devuelve (ok, salida) en lugar de terminar el programa."""
    out = subprocess.run(["curl", "-sS", "--fail", "-m", "300", *args], capture_output=True, text=True)
    return out.returncode == 0, out.stdout


RUN_FILES_ALWAYS = ["config.json", "environment.json", "history.jsonl", "train.log"]
RUN_FILES_FINAL = ["val_metrics.json", "preds_val.npz"]


def _local_complete(run_dir: Path) -> bool:
    try:
        status = json.loads((run_dir / "status.json").read_text(encoding="utf-8"))
    except Exception:
        return False
    return (status.get("state") == "completed" and (run_dir / "checkpoints" / "best.pt").exists()
            and (run_dir / "val_metrics.json").exists())


def pull_live(remote_root: str = "content/dass42/runs/pretrain") -> dict:
    """Copia en vivo de las corridas del entorno, sin usar el núcleo de Colab.

    - Corridas completas en el entorno y no completas aquí: se bajan todos sus archivos.
    - Corridas en curso: se bajan `last.pt`, `best.pt` y los textos, para poder
      reanudarlas en otro entorno si este se pierde.
    Una corrida solo se instala en `runs/` si lo bajado es coherente entre sí
    (`best.pt` corresponde a la mejor época registrada en `last.pt`); si no, se
    reintenta en la siguiente pasada. Nunca sobrescribe una corrida completa local.
    """
    import torch

    url, token = _credentials()
    header = ["-H", f"X-Colab-Runtime-Proxy-Token: {token}"]
    ok, listing = _curl_try([*header, f"{url}/api/contents/{remote_root}"])
    if not ok:
        print("pull-live: no se pudo listar el entorno")
        return {"ok": False}
    names = sorted(e["name"] for e in json.loads(listing).get("content", []) if e.get("type") == "directory")
    summary = {"ok": True, "completed": [], "partial": [], "skipped": [], "pending": []}
    for rid in names:
        local = PROJECT_ROOT / "runs" / "pretrain" / rid
        if _local_complete(local):
            summary["skipped"].append(rid)
            continue
        base = f"{url}/files/{remote_root}/{rid}"
        ok, status_txt = _curl_try([*header, f"{base}/status.json"])
        if not ok:
            summary["pending"].append(rid)
            continue
        try:
            remote_state = json.loads(status_txt).get("state")
        except Exception:
            summary["pending"].append(rid)
            continue
        wanted = ["checkpoints/last.pt", "checkpoints/best.pt", *RUN_FILES_ALWAYS]
        if remote_state == "completed":
            wanted += RUN_FILES_FINAL
        with tempfile.TemporaryDirectory() as d:
            stage = Path(d)
            got = True
            for rel in wanted:
                (stage / rel).parent.mkdir(parents=True, exist_ok=True)
                ok, _ = _curl_try([*header, "-o", str(stage / rel), f"{base}/{rel}"])
                if not ok:
                    got = False
                    break
            if not got:
                summary["pending"].append(rid)
                continue
            # Coherencia: best.pt debe ser el de la mejor época que registra last.pt.
            try:
                last = torch.load(stage / "checkpoints/last.pt", map_location="cpu", weights_only=True)
                best = torch.load(stage / "checkpoints/best.pt", map_location="cpu", weights_only=True)
                coherent = best["epoch"] == last["state"]["best_epoch"]
                epoch = last["state"]["epoch"]
            except Exception:
                coherent, epoch = False, None
            ok2, status_txt2 = _curl_try([*header, f"{base}/status.json"])
            if remote_state == "completed" and (not ok2 or json.loads(status_txt2).get("state") != "completed"):
                coherent = False
            if not coherent:
                summary["pending"].append(rid)
                continue
            for rel in wanted:
                dest = local / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                os.replace(stage / rel, dest)
            final_status = status_txt if remote_state == "completed" else json.dumps(
                {**json.loads(status_txt), "state": "running", "epoch": epoch, "note": "copia en vivo"}, indent=2)
            tmp = local / "status.json.part"
            tmp.write_text(final_status, encoding="utf-8")
            os.replace(tmp, local / "status.json")
            (summary["completed"] if remote_state == "completed" else summary["partial"]).append(
                rid if remote_state == "completed" else f"{rid}@{epoch}")
    print(f"pull-live: {len(summary['completed'])} completas nuevas, {len(summary['partial'])} en curso "
          f"{summary['partial']}, {len(summary['skipped'])} ya locales, {len(summary['pending'])} pendientes")
    return summary


def main() -> None:
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    cmd = sys.argv[1]
    if cmd == "push":
        push_repo()
    elif cmd == "pull" and len(sys.argv) == 4:
        download(sys.argv[2], Path(sys.argv[3]))
    elif cmd == "pull-runs":
        pull_runs(*sys.argv[2:3])
    elif cmd == "pull-live":
        pull_live(*sys.argv[2:3])
    elif cmd == "upload" and len(sys.argv) == 4:
        upload(Path(sys.argv[2]), sys.argv[3])
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
