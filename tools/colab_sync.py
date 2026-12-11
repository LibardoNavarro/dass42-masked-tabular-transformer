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
    """Empaqueta los archivos versionados (HEAD) más `runs/` y los sube al entorno."""
    with tempfile.TemporaryDirectory() as d:
        tar_path = Path(d) / "dass42.tar"
        subprocess.run(["git", "archive", "--format=tar", "-o", str(tar_path), "HEAD"], cwd=PROJECT_ROOT, check=True)
        runs = PROJECT_ROOT / "runs"
        if runs.exists():
            with tarfile.open(tar_path, "a") as tar:
                tracked = set(subprocess.run(["git", "ls-files", "runs"], cwd=PROJECT_ROOT, capture_output=True,
                                             text=True).stdout.split("\n"))
                for p in sorted(runs.rglob("*")):
                    rel = p.relative_to(PROJECT_ROOT).as_posix()
                    if p.is_file() and rel not in tracked and not p.name.endswith((".lock", ".tmp", ".part")):
                        tar.add(p, arcname=rel)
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
    elif cmd == "upload" and len(sys.argv) == 4:
        upload(Path(sys.argv[2]), sys.argv[3])
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
