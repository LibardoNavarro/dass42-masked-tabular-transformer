"""Tablas y figuras de la Fase 1 a partir de las corridas guardadas en `runs/`.

Este módulo solo lee artefactos ya generados (`history.jsonl`, `val_metrics.json`,
`preds_val.npz`, `config.json`, `status.json`). No entrena, no reentrena y no carga
pesos. La única excepción conceptual es `plot_attention`, que recibe una matriz de
atención ya calculada (por ejemplo, con `src.predict.attention_map`).

Dependencias: `numpy`, `matplotlib` y la biblioteca estándar.

No se fija el backend de matplotlib al importar el módulo, para no interferir con
los cuadernos. Las funciones de graficación devuelven la figura y, si se indica
`out_path`, la guardan en 150 DPI con `bbox_inches="tight"`.

Uso típico:
    >>> from src.pretrain_plots import run_dir_of, scenario_table, format_markdown_table
    >>> rd = run_dir_of("d64_L3_H4_aux1_pos0_blk0_ord0_seed42")
    >>> filas = scenario_table(rd)
    >>> print(format_markdown_table(filas, ["escenario", "mae_dep", "prorrateo_dep"]))

Línea de comandos:
    python3 -m src.pretrain_plots --run-id <run_id> --out-dir figures/
"""

from __future__ import annotations

import argparse
import json
import math
import re
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from .constants import ANX_IDX, DEP_IDX, FIGURES_DIR, STR_IDX
from .masking import MASK_SCENARIOS
from .runs import RUNS_ROOT

# --------------------------------------------------------------------------- #
# Constantes de presentación
# --------------------------------------------------------------------------- #

SUBSCALE_KEYS = ["dep", "anx", "str"]
SUBSCALE_LABELS = {"dep": "Depresión", "anx": "Ansiedad", "str": "Estrés"}

# Paleta apta para daltonismo (Okabe-Ito)
COLOR_MODEL = "#0072B2"      # azul: modelo
COLOR_PRORATE = "#E69F00"    # naranja: prorrateo
COLOR_THIRD = "#009E73"      # verde
COLOR_GRAY = "#666666"       # gris: referencias y anotaciones
SUBSCALE_COLORS = {"dep": COLOR_MODEL, "anx": COLOR_PRORATE, "str": COLOR_THIRD}
RUN_COLORS = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#D55E00", "#F0E442", "#000000"]

CLINICAL_THRESHOLD = 2.0     # puntos de la subescala (0..42)
SAVE_DPI = 150

# Escenarios en los que solo una subescala está oculta. En los demás, las tres.
_BLOCK_ONLY = {"block_dep_100": ["dep"], "block_anx_100": ["anx"], "block_str_100": ["str"]}

_STYLE = {
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "axes.grid": True,
    "grid.color": "#dddddd",
    "grid.linewidth": 0.6,
    "axes.axisbelow": True,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "legend.fontsize": 8.5,
    "legend.frameon": False,
}


def hidden_subscales(scenario: str) -> List[str]:
    """Subescalas con ítems ocultos en un escenario (`dep`, `anx`, `str`)."""
    return list(_BLOCK_ONLY.get(scenario, SUBSCALE_KEYS))


def _plt():
    """Importa `matplotlib.pyplot` de forma diferida (sin fijar el backend)."""
    import matplotlib.pyplot as plt

    return plt


def _save(fig, out_path) -> None:
    """Guarda la figura si se indicó una ruta."""
    if out_path is not None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=SAVE_DPI, bbox_inches="tight")


# --------------------------------------------------------------------------- #
# Lectura de artefactos
# --------------------------------------------------------------------------- #

def run_dir_of(run_id: str, runs_root=RUNS_ROOT, phase: str = "pretrain") -> Path:
    """Ruta de la carpeta de una corrida: `<runs_root>/<phase>/<run_id>`."""
    return Path(runs_root) / phase / run_id


def load_history(run_dir) -> List[Dict[str, Any]]:
    """Lee `history.jsonl` (una línea JSON por época) y la devuelve como lista de dicts.

    Las líneas vacías se ignoran. Si el archivo no existe, devuelve una lista vacía.
    """
    path = Path(run_dir) / "history.jsonl"
    if not path.exists():
        return []
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_metrics(run_dir) -> Dict[str, Any]:
    """Lee `val_metrics.json` de una corrida (métricas finales en `val`)."""
    path = Path(run_dir) / "val_metrics.json"
    if not path.exists():
        raise FileNotFoundError(f"No existe {path}: la corrida no ha terminado o no es válida.")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _load_json_or_none(path: Path) -> Optional[Dict[str, Any]]:
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def short_label(run_dir) -> str:
    """Etiqueta corta de una corrida: el `run_id` sin el fragmento `_cfg<huella>`."""
    name = Path(run_dir).name
    return re.sub(r"_cfg[0-9a-f]+", "", name)


def _labels(run_dirs: Sequence, labels: Optional[Sequence[str]]) -> List[str]:
    if labels is None:
        return [short_label(rd) for rd in run_dirs]
    if len(labels) != len(run_dirs):
        raise ValueError("`labels` debe tener la misma longitud que `run_dirs`.")
    return list(labels)


def _best_epoch(run_dir, history: List[Dict[str, Any]]) -> Optional[int]:
    """Mejor época: la de `val_metrics.json`; si no existe, la de menor `val_ce_mean`."""
    vm = _load_json_or_none(Path(run_dir) / "val_metrics.json")
    if vm and vm.get("best_epoch") is not None:
        return int(vm["best_epoch"])
    valid = [h for h in history if h.get("val_ce_mean") is not None]
    if not valid:
        return None
    return int(min(valid, key=lambda h: h["val_ce_mean"])["epoch"])


# --------------------------------------------------------------------------- #
# Tablas
# --------------------------------------------------------------------------- #

def scenario_table(run_dir) -> List[Dict[str, Any]]:
    """Una fila por escenario (orden de `MASK_SCENARIOS`) con las métricas de `val`.

    Claves de cada fila:
      escenario, ocultos_por_fila, subescalas_ocultas,
      mae_dep, mae_anx, mae_str               (modelo)
      prorrateo_dep, prorrateo_anx, prorrateo_str   (prorrateo clínico)
      exactitud, ce

    En `block_*_100` solo una subescala está oculta: las otras dos tienen MAE 0 por
    construcción (sus ítems se observan completos). `subescalas_ocultas` lo indica.
    """
    metrics = load_metrics(run_dir)
    scen = metrics["scenarios"]
    rows = []
    for name in MASK_SCENARIOS:
        if name not in scen:
            continue
        s = scen[name]
        mae = s.get("mae", [math.nan] * 3)
        pro = s.get("prorate_mae", [math.nan] * 3)
        row: Dict[str, Any] = {
            "escenario": name,
            "ocultos_por_fila": s.get("hidden_per_row"),
            "subescalas_ocultas": ", ".join(hidden_subscales(name)),
        }
        for k, sk in enumerate(SUBSCALE_KEYS):
            row[f"mae_{sk}"] = float(mae[k])
        for k, sk in enumerate(SUBSCALE_KEYS):
            row[f"prorrateo_{sk}"] = float(pro[k])
        row["exactitud"] = s.get("acc")
        row["ce"] = s.get("ce")
        rows.append(row)
    return rows


def _fmt_cell(v: Any, decimals: int) -> str:
    if v is None:
        return "—"
    if isinstance(v, bool):
        return str(v)
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    if isinstance(v, (float, np.floating)):
        if math.isnan(float(v)):
            return "—"
        if float(v).is_integer() and abs(v) >= 1000:
            return str(int(v))
        return f"{float(v):.{decimals}f}"
    if isinstance(v, (list, tuple, np.ndarray)):
        return ", ".join(_fmt_cell(x, decimals) for x in v)
    return str(v).replace("|", "\\|")


def format_markdown_table(rows: Sequence[Dict[str, Any]], columns: Sequence, decimals: int = 2) -> str:
    """Convierte una lista de dicts en una tabla Markdown.

    `columns` es una lista de claves, o de pares `(clave, encabezado)` para
    cambiar el rótulo. Los números reales se muestran con `decimals` decimales;
    `None` y `NaN` se muestran como "—".
    """
    cols = [(c, c) if isinstance(c, str) else (c[0], c[1]) for c in columns]
    lines = [
        "| " + " | ".join(h for _, h in cols) + " |",
        "|" + "|".join("---" for _ in cols) + "|",
    ]
    for r in rows:
        lines.append("| " + " | ".join(_fmt_cell(r.get(k), decimals) for k, _ in cols) + " |")
    return "\n".join(lines)


def comparison_table(run_dirs: Sequence, labels: Optional[Sequence[str]] = None) -> List[Dict[str, Any]]:
    """Una fila por corrida con sus datos globales (de `summary` y `budget`).

    Claves: etiqueta, run_id, parametros, epocas, mejor_epoca, ce_val_media,
    mae_val_medio, mae_prorrateo_medio, segundos_entrenamiento.
    Las corridas sin `val_metrics.json` (incompletas) aparecen con valores `None`.
    """
    run_dirs = [Path(rd) for rd in run_dirs]
    labs = _labels(run_dirs, labels)
    rows = []
    for rd, lab in zip(run_dirs, labs):
        vm = _load_json_or_none(rd / "val_metrics.json") or {}
        summ = vm.get("summary", {})
        budget = vm.get("budget", {})
        rows.append({
            "etiqueta": lab,
            "run_id": rd.name,
            "parametros": budget.get("n_parameters"),
            "epocas": budget.get("epochs_run"),
            "mejor_epoca": vm.get("best_epoch", budget.get("best_epoch")),
            "ce_val_media": summ.get("ce_mean"),
            "mae_val_medio": summ.get("mae_mean"),
            "mae_prorrateo_medio": summ.get("prorate_mae_mean"),
            "segundos_entrenamiento": budget.get("train_seconds"),
        })
    return rows


def _mean_sd(values: Sequence[float]):
    arr = np.asarray(values, dtype=float)
    mean = float(arr.mean()) if arr.size else math.nan
    sd = float(arr.std(ddof=1)) if arr.size >= 2 else math.nan
    return mean, sd


def seed_summary(run_dirs: Sequence) -> Dict[str, Any]:
    """Media y desviación estándar (ddof=1) entre semillas de corridas equivalentes.

    Pensado para corridas que solo difieren en la semilla. Si las configuraciones
    difieren en algo más que `seed` (o `tag`), emite una advertencia.

    Devuelve:
      {
        "run_ids": [...], "semillas": [...], "n": int,
        "ce_media": {"media": float, "de": float},
        "escenarios": {escenario: {
            "subescalas_ocultas": [...],
            "mae_media": [dep, anx, str], "mae_de": [dep, anx, str],
            "prorrateo": [dep, anx, str],   # determinista: igual en todas las semillas
            "ce_media": float, "ce_de": float}}
      }
    Con una sola corrida, las desviaciones son `NaN`.
    """
    run_dirs = [Path(rd) for rd in run_dirs]
    if not run_dirs:
        raise ValueError("Se necesita al menos una corrida.")
    metrics = [load_metrics(rd) for rd in run_dirs]

    seeds, cfgs = [], []
    for rd in run_dirs:
        cfg = (_load_json_or_none(rd / "config.json") or {}).get("config", {})
        seeds.append(cfg.get("seed"))
        cfgs.append({k: v for k, v in cfg.items() if k not in ("seed", "tag")})
    if any(c != cfgs[0] for c in cfgs[1:]):
        warnings.warn("Las corridas difieren en algo más que la semilla; la dispersión mezcla condiciones.")

    out: Dict[str, Any] = {
        "run_ids": [rd.name for rd in run_dirs],
        "semillas": seeds,
        "n": len(run_dirs),
        "escenarios": {},
    }
    m, sd = _mean_sd([vm["summary"]["ce_mean"] for vm in metrics])
    out["ce_media"] = {"media": m, "de": sd}

    for name in MASK_SCENARIOS:
        if not all(name in vm["scenarios"] for vm in metrics):
            continue
        maes = np.array([vm["scenarios"][name]["mae"] for vm in metrics], dtype=float)  # (S, 3)
        stats = [_mean_sd(maes[:, k]) for k in range(3)]
        ce_m, ce_sd = _mean_sd([vm["scenarios"][name]["ce"] for vm in metrics])
        pro = metrics[0]["scenarios"][name].get("prorate_mae", [math.nan] * 3)
        out["escenarios"][name] = {
            "subescalas_ocultas": hidden_subscales(name),
            "mae_media": [s[0] for s in stats],
            "mae_de": [s[1] for s in stats],
            "prorrateo": [float(x) for x in pro],
            "ce_media": ce_m,
            "ce_de": ce_sd,
        }
    return out


# --------------------------------------------------------------------------- #
# Figuras
# --------------------------------------------------------------------------- #

def plot_training_curves(run_dirs: Sequence, labels: Optional[Sequence[str]] = None, out_path=None):
    """Curvas por época: CE de entrenamiento (`train_ce`) y CE de validación (`val_ce_mean`).

    En entrenamiento se dibuja `train_ce` (sin término ordinal); si una corrida
    antigua no lo registra, se usa `train_loss` como respaldo.

    Cada corrida es una línea; la mejor época se marca con un punto relleno y una
    línea vertical punteada. Acepta una sola carpeta o una lista.
    """
    plt = _plt()
    if isinstance(run_dirs, (str, Path)):
        run_dirs = [run_dirs]
    run_dirs = [Path(rd) for rd in run_dirs]
    labs = _labels(run_dirs, labels)

    with plt.rc_context(_STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
        for i, (rd, lab) in enumerate(zip(run_dirs, labs)):
            hist = load_history(rd)
            if not hist:
                continue
            color = RUN_COLORS[i % len(RUN_COLORS)]
            ep = [h["epoch"] for h in hist]
            # `train_ce` es solo la entropía cruzada en celdas ocultas; `train_loss`
            # incluye el término ordinal cuando existe, por eso es solo el respaldo.
            tr = [h.get("train_ce", h.get("train_loss", math.nan)) for h in hist]
            va = [h.get("val_ce_mean", math.nan) for h in hist]
            axes[0].plot(ep, tr, marker="o", ms=3, lw=1.6, color=color, label=lab)
            axes[1].plot(ep, va, marker="o", ms=3, lw=1.6, color=color, label=lab)
            best = _best_epoch(rd, hist)
            if best is not None and best in ep:
                j = ep.index(best)
                for ax, ys in ((axes[0], tr), (axes[1], va)):
                    ax.axvline(best, color=color, ls=":", lw=1, alpha=0.8)
                    ax.plot([best], [ys[j]], marker="o", ms=8, mfc="white", mec=color, mew=2, zorder=5)

        axes[0].set_title("Pérdida de entrenamiento")
        axes[0].set_ylabel("Entropía cruzada (celdas ocultas)")
        axes[1].set_title("Entropía cruzada en validación (media de 12 escenarios)")
        axes[1].set_ylabel("Entropía cruzada (celdas ocultas)")
        for ax in axes:
            ax.set_xlabel("Época")
            ax.xaxis.get_major_locator().set_params(integer=True)
        handles, lbls = axes[1].get_legend_handles_labels()
        if handles:
            from matplotlib.lines import Line2D

            handles.append(Line2D([], [], marker="o", ms=8, mfc="white", mec=COLOR_GRAY, mew=2, ls=":",
                                  color=COLOR_GRAY))
            lbls.append("Mejor época (criterio de parada)")
            fig.legend(handles, lbls, loc="lower center", ncol=min(len(lbls), 3),
                       bbox_to_anchor=(0.5, -0.02 - 0.045 * ((len(lbls) - 1) // 3)))
        fig.tight_layout(rect=(0, 0.08 + 0.045 * ((len(labs)) // 3), 1, 1))
    _save(fig, out_path)
    return fig


def _curve_series(run_dir):
    """Épocas, CE de entrenamiento, CE de validación y mejor época de una corrida."""
    hist = load_history(run_dir)
    ep = [h["epoch"] for h in hist]
    tr = [h.get("train_ce", h.get("train_loss", math.nan)) for h in hist]
    va = [h.get("val_ce_mean", math.nan) for h in hist]
    return ep, tr, va, _best_epoch(run_dir, hist)


def plot_training_curve_single(run_dir, label: Optional[str] = None, out_path=None, zoom_from: int = 10):
    """Curvas de una sola corrida.

    Izquierda: entropía cruzada de entrenamiento y de validación en todas las
    épocas. Derecha: las mismas curvas desde la época `zoom_from`, donde la escala
    permite ver la meseta; se marca la mejor época y se sombrean las épocas de
    paciencia posteriores, que la parada temprana descarta.
    """
    plt = _plt()
    run_dir = Path(run_dir)
    ep, tr, va, best = _curve_series(run_dir)
    lab = label or short_label(run_dir)
    with plt.rc_context(_STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
        for ax, desde in ((axes[0], 1), (axes[1], zoom_from)):
            sel = [i for i, e in enumerate(ep) if e >= desde]
            xs = [ep[i] for i in sel]
            ax.plot(xs, [tr[i] for i in sel], lw=1.6, color=COLOR_MODEL, label="Entrenamiento (con dropout y máscaras nuevas)")
            ax.plot(xs, [va[i] for i in sel], lw=1.6, color=COLOR_PRORATE, label="Validación (12 escenarios congelados)")
            if best is not None and best in ep:
                j = ep.index(best)
                if ep[-1] > best:
                    ax.axvspan(best, ep[-1], color=COLOR_GRAY, alpha=0.10, lw=0, label="Épocas de paciencia (descartadas)")
                ax.axvline(best, color=COLOR_GRAY, ls=":", lw=1)
                if best >= desde:
                    ax.plot([best], [va[j]], marker="o", ms=8, mfc="white", mec=COLOR_PRORATE, mew=2, zorder=5,
                            label="Mejor época (modelo guardado)")
            ax.set_xlabel("Época")
            ax.set_ylabel("Entropía cruzada (celdas ocultas)")
            ax.xaxis.get_major_locator().set_params(integer=True)
        axes[0].set_title(f"{lab}: todas las épocas")
        axes[1].set_title(f"{lab}: ampliación desde la época {zoom_from}")
        handles, lbls = axes[1].get_legend_handles_labels()
        fig.legend(handles, lbls, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.06))
        fig.tight_layout(rect=(0, 0.10, 1, 1))
    _save(fig, out_path)
    return fig


def plot_validation_overlay(run_dirs: Sequence, labels: Optional[Sequence[str]] = None, out_path=None,
                            zoom_from: int = 10):
    """Entropía cruzada de validación de varias corridas en una misma figura.

    Izquierda: todas las épocas. Derecha: ampliación desde la época `zoom_from`,
    con la mejor época de cada corrida marcada con un círculo.
    """
    plt = _plt()
    run_dirs = [Path(rd) for rd in run_dirs]
    labs = _labels(run_dirs, labels)
    with plt.rc_context(_STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.0))
        for i, (rd, lab) in enumerate(zip(run_dirs, labs)):
            ep, _, va, best = _curve_series(rd)
            color = RUN_COLORS[i % len(RUN_COLORS)]
            for ax, desde in ((axes[0], 1), (axes[1], zoom_from)):
                sel = [k for k, e in enumerate(ep) if e >= desde]
                ax.plot([ep[k] for k in sel], [va[k] for k in sel], lw=1.5, color=color, label=lab)
                if best is not None and best in ep and best >= desde:
                    ax.plot([best], [va[ep.index(best)]], marker="o", ms=8, mfc="white", mec=color, mew=2, zorder=5)
        axes[0].set_title("Validación: todas las épocas")
        axes[1].set_title(f"Validación: ampliación desde la época {zoom_from}")
        for ax in axes:
            ax.set_xlabel("Época")
            ax.set_ylabel("Entropía cruzada (media de 12 escenarios)")
            ax.xaxis.get_major_locator().set_params(integer=True)
        handles, lbls = axes[1].get_legend_handles_labels()
        from matplotlib.lines import Line2D

        handles.append(Line2D([], [], marker="o", ms=8, mfc="white", mec=COLOR_GRAY, mew=2, ls="", color=COLOR_GRAY))
        lbls.append("Mejor época de cada semilla")
        fig.legend(handles, lbls, loc="lower center", ncol=min(len(lbls), 6), bbox_to_anchor=(0.5, -0.03))
        fig.tight_layout(rect=(0, 0.07, 1, 1))
    _save(fig, out_path)
    return fig


def _scenario_axis(ax, names: Sequence[str]) -> None:
    ax.set_xticks(np.arange(len(names)))
    ax.set_xticklabels(names, rotation=35, ha="right")
    ax.set_xlim(-0.6, len(names) - 0.4)


def _threshold_line(ax) -> None:
    ax.axhline(CLINICAL_THRESHOLD, color=COLOR_GRAY, ls="--", lw=1, zorder=1)
    # Rótulo fuera del área de datos, a la derecha, para no tapar barras ni puntos
    ax.annotate("Umbral clínico\n(2 puntos)", xy=(1.0, CLINICAL_THRESHOLD), xycoords=("axes fraction", "data"),
                xytext=(4, 0), textcoords="offset points", ha="left", va="center",
                fontsize=8, color=COLOR_GRAY, annotation_clip=False)


def plot_scenario_mae(run_dir, out_path=None):
    """MAE del puntaje por escenario: modelo frente a prorrateo, un panel por subescala.

    Barras agrupadas (modelo en azul, prorrateo en naranja) y una línea horizontal en
    2 puntos (umbral clínico). En cada panel se omiten los escenarios en los que esa
    subescala no está oculta (MAE 0 por construcción); su lugar se marca con "n/o".
    """
    plt = _plt()
    rows = scenario_table(run_dir)
    names = [r["escenario"] for r in rows]
    x = np.arange(len(names))
    w = 0.38

    with plt.rc_context(_STYLE):
        fig, axes = plt.subplots(3, 1, figsize=(11, 9.5), sharex=True)
        ymax = max(max(r[f"mae_{sk}"], r[f"prorrateo_{sk}"]) for r in rows for sk in SUBSCALE_KEYS)
        for ax, sk in zip(axes, SUBSCALE_KEYS):
            hidden = np.array([sk in hidden_subscales(n) for n in names])
            mae = np.array([r[f"mae_{sk}"] for r in rows])
            pro = np.array([r[f"prorrateo_{sk}"] for r in rows])
            ax.bar(x[hidden] - w / 2, mae[hidden], w, color=COLOR_MODEL, label="Modelo (Transformer)")
            ax.bar(x[hidden] + w / 2, pro[hidden], w, color=COLOR_PRORATE, label="Prorrateo clínico")
            for xi in x[~hidden]:
                ax.text(xi, 0.15, "n/o", ha="center", va="bottom", fontsize=8, color=COLOR_GRAY)
            _threshold_line(ax)
            ax.set_ylim(0, ymax * 1.12)
            ax.set_title(SUBSCALE_LABELS[sk], loc="left")
            ax.set_ylabel("MAE (puntos, 0–42)")
            ax.grid(axis="x", visible=False)
        _scenario_axis(axes[-1], names)
        axes[-1].set_xlabel("Escenario de enmascaramiento")
        axes[0].legend(loc="upper left", ncol=2)
        fig.suptitle("Error absoluto medio del puntaje por subescala en validación", fontweight="bold", y=0.995)
        fig.tight_layout(rect=(0, 0.03, 1, 1))
        fig.text(0.01, 0.005, "n/o: la subescala no tiene ítems ocultos en ese escenario (MAE 0 por construcción).",
                 fontsize=8, color=COLOR_GRAY, ha="left", va="bottom")
    _save(fig, out_path)
    return fig


def plot_seed_dispersion(run_dirs: Sequence, out_path=None):
    """Media ± desviación estándar entre semillas del MAE por escenario (un panel por subescala).

    El prorrateo (determinista) se dibuja como referencia con marcadores naranjas.
    Se omiten los escenarios en los que la subescala no está oculta.
    """
    plt = _plt()
    summ = seed_summary(run_dirs)
    names = list(summ["escenarios"].keys())
    x = np.arange(len(names))

    with plt.rc_context(_STYLE):
        fig, axes = plt.subplots(3, 1, figsize=(11, 9.5), sharex=True)
        ymax = 0.0
        for k, (ax, sk) in enumerate(zip(axes, SUBSCALE_KEYS)):
            hidden = np.array([sk in summ["escenarios"][n]["subescalas_ocultas"] for n in names])
            mean = np.array([summ["escenarios"][n]["mae_media"][k] for n in names])
            sd = np.array([summ["escenarios"][n]["mae_de"][k] for n in names])
            pro = np.array([summ["escenarios"][n]["prorrateo"][k] for n in names])
            sd_plot = np.nan_to_num(sd, nan=0.0)
            ax.errorbar(x[hidden] - 0.12, mean[hidden], yerr=sd_plot[hidden], fmt="o", color=COLOR_MODEL,
                        ms=5, capsize=3, lw=1.3, label=f"Modelo: media ± DE ({summ['n']} semillas)")
            ax.plot(x[hidden] + 0.12, pro[hidden], "D", color=COLOR_PRORATE, ms=5, label="Prorrateo clínico")
            for xi in x[~hidden]:
                ax.text(xi, 0.15, "n/o", ha="center", va="bottom", fontsize=8, color=COLOR_GRAY)
            _threshold_line(ax)
            ymax = max(ymax, np.nanmax(np.r_[mean[hidden] + sd_plot[hidden], pro[hidden]]))
            ax.set_title(SUBSCALE_LABELS[sk], loc="left")
            ax.set_ylabel("MAE (puntos, 0–42)")
            ax.grid(axis="x", visible=False)
        for ax in axes:
            ax.set_ylim(0, ymax * 1.12)
        _scenario_axis(axes[-1], names)
        axes[-1].set_xlabel("Escenario de enmascaramiento")
        axes[0].legend(loc="upper left", ncol=2)
        fig.suptitle("Variabilidad entre semillas del MAE por subescala en validación", fontweight="bold", y=0.995)
        fig.tight_layout(rect=(0, 0.03, 1, 1))
        fig.text(0.01, 0.005, "n/o: la subescala no tiene ítems ocultos en ese escenario (MAE 0 por construcción). "
                 "DE con ddof=1.", fontsize=8, color=COLOR_GRAY, ha="left", va="bottom")
    _save(fig, out_path)
    return fig


def item_difficulty(run_dir, scenario: str = "mcar_40") -> np.ndarray:
    """Error absoluto medio por ítem |E[q] − q| en las celdas ocultas de `val`.

    Usa `preds_val.npz` de la corrida y los datos congelados de `val`; no carga
    pesos. Devuelve un arreglo (42,) en el orden Q1..Q42 (NaN si un ítem nunca
    quedó oculto en el escenario).
    """
    from .features import load_features
    from .masking import load_eval_masks

    with np.load(Path(run_dir) / "preds_val.npz") as z:
        pred = z[scenario].astype(np.float32)
        row_id = z["orig_row_id"]
    val = load_features("val")
    if not np.array_equal(row_id, val["orig_row_id"]):
        raise ValueError("Las filas de preds_val.npz no coinciden con el orden de `val`.")
    mask = load_eval_masks("val")[scenario]
    err = np.abs(pred - val["qa"].astype(np.float32))
    n_hidden = mask.sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        mae_item = np.where(n_hidden > 0, (err * mask).sum(axis=0) / n_hidden, np.nan)
    return mae_item.astype(float)


def plot_item_difficulty(run_dir, out_path=None, scenario: str = "mcar_40"):
    """Error absoluto medio por ítem en las celdas ocultas (escenario `mcar_40` por defecto).

    Dibuja los 42 ítems ordenados de mayor a menor error, coloreados por subescala.
    Devuelve `(figura, arreglo)`, donde el arreglo (42,) está en el orden Q1..Q42.
    """
    plt = _plt()
    mae_item = item_difficulty(run_dir, scenario)
    sub_of = {}
    for sk, idx in zip(SUBSCALE_KEYS, (DEP_IDX, ANX_IDX, STR_IDX)):
        for j in idx:
            sub_of[j] = sk
    order = np.argsort(-np.nan_to_num(mae_item, nan=-1.0))

    with plt.rc_context(_STYLE):
        fig, ax = plt.subplots(figsize=(12, 4.6))
        colors = [SUBSCALE_COLORS[sub_of[j]] for j in order]
        ax.bar(np.arange(len(order)), mae_item[order], color=colors, width=0.75)
        ax.set_xticks(np.arange(len(order)))
        ax.set_xticklabels([f"Q{j + 1}" for j in order], rotation=90, fontsize=8)
        ax.set_xlim(-0.6, len(order) - 0.4)
        ax.set_xlabel("Ítem (ordenado por error)")
        ax.set_ylabel("|E[q] − q| medio (escala 0–3)")
        ax.set_title(f"Error por ítem en celdas ocultas de validación (escenario {scenario})", loc="left")
        ax.grid(axis="x", visible=False)
        from matplotlib.patches import Patch

        ax.legend(handles=[Patch(color=SUBSCALE_COLORS[sk], label=SUBSCALE_LABELS[sk]) for sk in SUBSCALE_KEYS],
                  loc="upper right", ncol=3)
        top = np.nanmax(mae_item)
        ax.set_ylim(0, top * 1.15)
        fig.tight_layout()
    _save(fig, out_path)
    return fig, mae_item


def plot_attention(att, out_path=None, n_items: int = 42, title: str = "Pesos de atención entre ítems DASS"):
    """Mapa de calor de la atención ítem-ítem, reordenado por subescala.

    `att` es una matriz ya calculada (por ejemplo, (59, 59) de
    `src.predict.attention_map`, cuyas 42 primeras filas y columnas son Q1..Q42).
    Se toma la submatriz `n_items × n_items` y se reordena en bloques Depresión,
    Ansiedad y Estrés. Filas: ítem que consulta; columnas: ítem atendido.
    """
    plt = _plt()
    if hasattr(att, "detach"):
        att = att.detach().cpu().numpy()
    att = np.asarray(att, dtype=float)[:n_items, :n_items]
    order = list(DEP_IDX) + list(ANX_IDX) + list(STR_IDX)
    if n_items != 42:
        raise ValueError("El reordenamiento por subescala requiere los 42 ítems DASS.")
    sub = att[np.ix_(order, order)]
    sizes = [len(DEP_IDX), len(ANX_IDX), len(STR_IDX)]
    bounds = np.cumsum(sizes)[:-1]
    centers = np.cumsum(sizes) - np.array(sizes) / 2 - 0.5
    names = [SUBSCALE_LABELS[sk] for sk in SUBSCALE_KEYS]
    tick_labels = [f"Q{j + 1}" for j in order]

    with plt.rc_context({**_STYLE, "axes.grid": False}):
        fig, ax = plt.subplots(figsize=(8.6, 8.0))
        im = ax.imshow(sub, cmap="Blues", interpolation="nearest", aspect="equal")
        for b in bounds:
            ax.axhline(b - 0.5, color="black", lw=1.2)
            ax.axvline(b - 0.5, color="black", lw=1.2)
        ax.set_xticks(np.arange(42))
        ax.set_yticks(np.arange(42))
        ax.set_xticklabels(tick_labels, rotation=90, fontsize=5.5)
        ax.set_yticklabels(tick_labels, fontsize=5.5)
        # Rótulos de bloque arriba y a la derecha
        for c, nm in zip(centers, names):
            ax.text(c, -1.2, nm, ha="center", va="bottom", fontsize=9.5, fontweight="bold")
            ax.text(42.0 + 0.8, c, nm, ha="left", va="center", rotation=270, fontsize=9.5, fontweight="bold")
        ax.set_xlabel("Ítem atendido (clave)")
        ax.set_ylabel("Ítem que consulta")
        ax.set_title(title, pad=34)
        cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.07)
        cb.set_label("Peso de atención medio")
        fig.tight_layout(rect=(0, 0.04, 1, 1))
        fig.text(0.01, 0.005, "Mayor atención significa mayor peso en esa operación, "
                 "no una prueba de importancia causal.", fontsize=8, color=COLOR_GRAY, ha="left", va="bottom")
    _save(fig, out_path)
    return fig


# --------------------------------------------------------------------------- #
# Línea de comandos
# --------------------------------------------------------------------------- #

def plot_generalization_gap(rows: Sequence[Dict[str, Any]], out_path=None):
    """Mismo modelo evaluado sobre filas de `train` y sobre `val` (entropía cruzada y MAE).

    `rows` es una lista de diccionarios con `label`, `train_ce`, `train_ce_sd`,
    `val_ce`, `train_mae`, `train_mae_sd` y `val_mae`. La barra de `train` es la
    desviación entre subconjuntos disjuntos de `train` del tamaño de `val`.
    """
    plt = _plt()
    x = np.arange(len(rows))
    with plt.rc_context(_STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.0))
        for ax, key, title, ylabel in (
            (axes[0], "ce", "Entropía cruzada en celdas ocultas", "Entropía cruzada (media de 12 escenarios)"),
            (axes[1], "mae", "Error absoluto medio del puntaje", "MAE (puntos de la subescala)"),
        ):
            tr = [r[f"train_{key}"] for r in rows]
            sd = [r.get(f"train_{key}_sd") or 0.0 for r in rows]
            va = [r[f"val_{key}"] for r in rows]
            ax.errorbar(x - 0.08, tr, yerr=sd, fmt="o", ms=6, color=COLOR_MODEL, capsize=3, lw=1.4,
                        label="Filas de train (media ± desviación entre subconjuntos)")
            ax.plot(x + 0.08, va, "s", ms=6, color=COLOR_PRORATE, label="Validación")
            ax.set_xticks(x)
            ax.set_xticklabels([r["label"] for r in rows])
            ax.set_title(title)
            ax.set_ylabel(ylabel)
        handles, lbls = axes[0].get_legend_handles_labels()
        fig.legend(handles, lbls, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.02))
        fig.tight_layout(rect=(0, 0.07, 1, 1))
    _save(fig, out_path)
    return fig


def plot_data_learning_curve(points: Sequence[Dict[str, Any]], out_path=None, prorate_mae: Optional[float] = None):
    """Curva de aprendizaje por tamaño del conjunto de entrenamiento.

    `points` es una lista ordenada por `n` (filas de `train` usadas) con la media
    y la desviación entre semillas de `train_ce`, `val_ce`, `train_mae` y `val_mae`
    (claves `<nombre>` y `<nombre>_sd`).
    """
    plt = _plt()
    n = [p["n"] for p in points]
    with plt.rc_context(_STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.0))
        for ax, key, title, ylabel in (
            (axes[0], "ce", "Entropía cruzada en celdas ocultas", "Entropía cruzada (media de 12 escenarios)"),
            (axes[1], "mae", "Error absoluto medio del puntaje", "MAE (puntos de la subescala)"),
        ):
            for name, color, marker, lab in (("train", COLOR_MODEL, "o", "Filas de train usadas"),
                                             ("val", COLOR_PRORATE, "s", "Validación")):
                y = [p[f"{name}_{key}"] for p in points]
                sd = [p.get(f"{name}_{key}_sd") or 0.0 for p in points]
                ax.errorbar(n, y, yerr=sd, marker=marker, ms=5, lw=1.6, color=color, capsize=3, label=lab)
            ax.set_xscale("log")
            ax.set_xticks(n)
            ax.set_xticklabels([f"{v:,}".replace(",", " ") for v in n])
            ax.minorticks_off()
            ax.set_xlabel("Filas de train usadas para entrenar (escala logarítmica)")
            ax.set_title(title)
            ax.set_ylabel(ylabel)
        if prorate_mae is not None:
            axes[1].axhline(prorate_mae, color=COLOR_GRAY, ls="--", lw=1.2, label="Prorrateo en validación")
        handles, lbls = axes[1].get_legend_handles_labels()
        fig.legend(handles, lbls, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.02))
        fig.tight_layout(rect=(0, 0.07, 1, 1))
    _save(fig, out_path)
    return fig


# --------------------------------------------------------------------------- #
# Figuras de análisis (reciben cantidades ya calculadas)
# --------------------------------------------------------------------------- #

COLOR_PRORATE_GLOBAL = "#8C8C8C"   # gris medio: prorrateo global (referencia adicional)
COLOR_SOLO_DASS = "#56B4E9"        # azul claro: modelo sin fichas auxiliares
VARIANT_COLORS = ["#009E73", "#CC79A7", "#D55E00", "#56B4E9"]   # variantes: sin azul ni naranja
_SUBSCALE_KEY_OF = {v: k for k, v in SUBSCALE_LABELS.items()}


def _num(v: float, decimals: int = 2, signed: bool = False) -> str:
    """Número con punto decimal y signo menos tipográfico (como los ejes de matplotlib)."""
    v = float(v)
    if round(v, decimals) == 0:
        v = 0.0                                  # evita "−0.000"
        return f"{v:.{decimals}f}"
    s = f"{v:+.{decimals}f}" if signed else f"{v:.{decimals}f}"
    return s.replace("-", "−")


def _thousands(n) -> str:
    """Entero con separador de miles por espacio."""
    return f"{int(n):,}".replace(",", " ")


def _text_color_on(rgba) -> str:
    """Negro o blanco según la luminancia del fondo, para que el texto contraste."""
    r, g, b = [float(c) for c in rgba[:3]]
    lum = 0.2126 * r + 0.7152 * g + 0.0722 * b
    return "black" if lum > 0.5 else "white"


def _footnote(fig, text: str) -> None:
    """Nota al pie en gris, abajo a la izquierda (mismo formato que las figuras anteriores)."""
    fig.text(0.01, 0.005, text, fontsize=8, color=COLOR_GRAY, ha="left", va="bottom")


def _spread(values: Sequence[float], min_gap: float) -> np.ndarray:
    """Separa posiciones verticales de rótulos para que no se solapen (conserva el orden)."""
    vals = np.asarray(values, dtype=float)
    order = np.argsort(vals)
    pos = vals[order].copy()
    for i in range(1, len(pos)):
        pos[i] = max(pos[i], pos[i - 1] + min_gap)
    shift = (pos - vals[order]).mean()          # recentra el grupo alrededor de los valores reales
    pos -= shift
    for i in range(1, len(pos)):
        pos[i] = max(pos[i], pos[i - 1] + min_gap)
    out = np.empty_like(pos)
    out[order] = pos
    return out


def _mean_and_sd(values):
    """Media y desviación (ddof=1) por columna si `values` es 2D; si es 1D, la desviación es `None`."""
    arr = np.asarray(values, dtype=float)
    if arr.ndim == 2:
        sd = arr.std(axis=0, ddof=1) if arr.shape[0] > 1 else np.zeros(arr.shape[1])
        return arr.mean(axis=0), sd
    return arr, None


def plot_mask_histogram(n_hidden, eval_hidden: Optional[Dict[str, float]] = None,
                        notes: Optional[Sequence[str]] = None, out_path=None):
    """Histograma de ítems ocultos por fila en las máscaras de entrenamiento.

    Un intervalo por entero (0 a 42), con la media (línea continua) y los percentiles
    5 y 95 (líneas discontinuas). `eval_hidden` marca con triángulos los ítems
    ocultos de los escenarios de validación; `notes` se muestra en un recuadro.
    """
    plt = _plt()
    from matplotlib.lines import Line2D

    n_hidden = np.asarray(n_hidden)
    mean = float(n_hidden.mean())
    p5, p95 = np.percentile(n_hidden, [5, 95])
    with plt.rc_context(_STYLE):
        fig, ax = plt.subplots(figsize=(11, 4.6))
        ax.hist(n_hidden, bins=np.arange(-0.5, 43.5, 1.0), color=COLOR_MODEL, edgecolor="white", lw=0.6,
                label="filas simuladas")
        ax.axvline(mean, color="#222222", lw=1.6, label=f"media ({_num(mean, 1)})")
        ax.axvline(p5, color="#222222", lw=1.2, ls="--",
                   label=f"percentiles 5 y 95 ({_num(p5, 0)} y {_num(p95, 0)})")
        ax.axvline(p95, color="#222222", lw=1.2, ls="--")
        handles, labels = ax.get_legend_handles_labels()
        if eval_hidden:
            vals = sorted({float(v) for v in eval_hidden.values()})
            ax.plot(vals, [1.0] * len(vals), marker="v", ls="", ms=8, color=COLOR_PRORATE, mec="white", mew=0.6,
                    transform=ax.get_xaxis_transform(), clip_on=False, zorder=6)
            handles.append(Line2D([], [], marker="v", ls="", ms=8, color=COLOR_PRORATE))
            labels.append("ítems ocultos en los escenarios de validación")
        ax.set_xlim(-0.5, 42.5)
        ax.set_xticks(np.arange(0, 43, 3))
        ax.set_xlabel("ítems ocultos por fila (de 42)")
        ax.set_ylabel("filas")
        ax.grid(axis="x", visible=False)
        ax.set_title("Ítems ocultos por fila en las máscaras de entrenamiento", loc="left", pad=12)
        fig.legend(handles, labels, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.01))
        if notes:
            ax.text(0.99, 0.96, "\n".join(notes), transform=ax.transAxes, ha="right", va="top", fontsize=8.5,
                    bbox=dict(boxstyle="round,pad=0.5", fc="white", ec="#cccccc", alpha=0.95), zorder=7)
        fig.tight_layout(rect=(0, 0.07, 1, 1))
    _save(fig, out_path)
    return fig


def plot_mae_heatmap(model_mae, prorate_mae, scenarios: Sequence[str], out_path=None):
    """Mapas de calor del MAE por escenario y subescala: modelo, prorrateo y reducción del error.

    `model_mae` y `prorate_mae` son matrices (12, 3) con NaN donde la subescala no
    tiene ítems ocultos. Modelo y prorrateo comparten escala de color (puntos); la
    reducción, 100·(1 − modelo/prorrateo), tiene la suya.
    """
    plt = _plt()
    import matplotlib as mpl
    from matplotlib.colors import TwoSlopeNorm

    model_mae = np.asarray(model_mae, dtype=float)
    prorate_mae = np.asarray(prorate_mae, dtype=float)
    with np.errstate(invalid="ignore", divide="ignore"):
        red = 100.0 * (1.0 - model_mae / prorate_mae)
    vmax = float(np.nanmax(np.r_[model_mae.ravel(), prorate_mae.ravel()]))
    cmap_mae = mpl.colormaps["Blues"].copy()
    cmap_mae.set_bad("#eeeeee")
    norm_mae = mpl.colors.Normalize(vmin=0.0, vmax=vmax)
    if np.nanmin(red) >= 0:
        cmap_red = mpl.colormaps["Greens"].copy()
        norm_red = mpl.colors.Normalize(vmin=0.0, vmax=max(float(np.nanmax(red)), 1.0))
    else:   # reducciones negativas: escala divergente centrada en 0
        cmap_red = mpl.colormaps["BrBG"].copy()
        lim = float(np.nanmax(np.abs(red)))
        norm_red = TwoSlopeNorm(vmin=-lim, vcenter=0.0, vmax=lim)
    cmap_red.set_bad("#eeeeee")
    cols = [SUBSCALE_LABELS[sk] for sk in SUBSCALE_KEYS]
    n = len(scenarios)

    with plt.rc_context({**_STYLE, "axes.grid": False}):
        fig, axes = plt.subplots(1, 5, figsize=(12.5, 0.42 * n + 2.0),
                                 gridspec_kw={"width_ratios": [1, 1, 0.07, 1, 0.07], "wspace": 0.08})
        ax_m, ax_p, cax_mae, ax_r, cax_red = axes
        panels = ((ax_m, model_mae, cmap_mae, norm_mae, "Modelo", lambda v: _num(v, 2)),
                  (ax_p, prorate_mae, cmap_mae, norm_mae, "Prorrateo", lambda v: _num(v, 2)),
                  (ax_r, red, cmap_red, norm_red, "Reducción del error (%)", lambda v: f"{_num(v, 0)} %"))
        for ax, mat, cmap, norm, title, fmt in panels:
            im = ax.imshow(np.ma.masked_invalid(mat), cmap=cmap, norm=norm, aspect="auto", interpolation="nearest")
            for i in range(mat.shape[0]):
                for j in range(mat.shape[1]):
                    v = mat[i, j]
                    if np.isnan(v):
                        ax.text(j, i, "—", ha="center", va="center", fontsize=8.5, color=COLOR_GRAY)
                    else:
                        ax.text(j, i, fmt(v), ha="center", va="center", fontsize=8.5,
                                color=_text_color_on(cmap(norm(v))))
            ax.set_xticks(np.arange(3))
            ax.set_xticklabels(cols)
            ax.xaxis.tick_top()
            ax.set_yticks(np.arange(n))
            ax.set_title(title, pad=24)
            ax.tick_params(length=0)
            for s in ax.spines.values():
                s.set_visible(False)
            if ax is ax_m:
                ax.set_yticklabels(scenarios)
            else:
                ax.set_yticklabels([])
            if ax is ax_p:
                cb = fig.colorbar(im, cax=cax_mae)
                cb.set_label("MAE (puntos)")
            if ax is ax_r:
                cb = fig.colorbar(im, cax=cax_red)
                cb.set_label("reducción del error (%)")
        fig.suptitle("MAE del puntaje por escenario y subescala en validación", fontweight="bold", y=0.995)
        fig.subplots_adjust(left=0.13, right=0.94, top=0.86, bottom=0.07)
        # Separación extra antes del panel de reducción, que tiene su propia escala
        pos = ax_r.get_position()
        ax_r.set_position([pos.x0 + 0.035, pos.y0, pos.width - 0.01, pos.height])
        cpos = cax_red.get_position()
        cax_red.set_position([cpos.x0 + 0.02, cpos.y0, cpos.width, cpos.height])
        _footnote(fig, "—: la subescala no tiene ítems ocultos en ese escenario. "
                  "Reducción = 100·(1 − modelo / prorrateo).")
    _save(fig, out_path)
    return fig


def plot_family_bars(labels: Sequence[str], model_mean, model_sd, prorate, out_path=None):
    """MAE por familia de escenarios: modelo (media ± sd entre semillas) frente al prorrateo.

    Sobre cada pareja de barras se indica la reducción del error del modelo
    respecto del prorrateo; la línea discontinua es el umbral clínico de 2 puntos.
    """
    plt = _plt()
    model_mean = np.asarray(model_mean, dtype=float)
    model_sd = np.nan_to_num(np.asarray(model_sd, dtype=float), nan=0.0)
    prorate = np.asarray(prorate, dtype=float)
    x = np.arange(len(labels))
    w = 0.36
    with plt.rc_context(_STYLE):
        fig, ax = plt.subplots(figsize=(11, 4.8))
        ax.bar(x - w / 2, model_mean, w, yerr=model_sd, capsize=3, color=COLOR_MODEL,
               error_kw={"lw": 1.1, "ecolor": "#333333"}, label="Modelo (media ± DE entre semillas)")
        ax.bar(x + w / 2, prorate, w, color=COLOR_PRORATE, label="Prorrateo clínico")
        top = float(np.max(np.r_[model_mean + model_sd, prorate]))
        pad = 0.015 * top
        for xi, m, sd, p in zip(x, model_mean, model_sd, prorate):
            for xv, yv, v in ((xi - w / 2, m + sd, m), (xi + w / 2, p, p)):
                ax.text(xv, yv + pad, _num(v, 2), ha="center", va="bottom", fontsize=8.5, zorder=4,
                        bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none"))
            ax.text(xi, max(m + sd, p) + 0.09 * top, f"{_num(-100 * (1 - m / p), 0)} %", ha="center",
                    va="bottom", fontsize=9.5, fontweight="bold", color="#222222")
        _threshold_line(ax)
        ax.set_ylim(0, top * 1.25)
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_xlim(-0.6, len(labels) - 0.4)
        ax.set_ylabel("MAE (puntos)")
        ax.set_xlabel("Familia de escenarios")
        ax.grid(axis="x", visible=False)
        ax.set_title("MAE por familia de escenarios: modelo frente a prorrateo", loc="left")
        ax.legend(loc="upper left", ncol=2)
        fig.tight_layout(rect=(0, 0.04, 1, 1))
        _footnote(fig, "En negrita, cambio del error del modelo respecto del prorrateo.")
    _save(fig, out_path)
    return fig


def plot_threshold(scenarios: Sequence[str], pct_model, pct_model_sd, pct_prorate, pct_prorate_global,
                   block_labels: Sequence[str], gt10_model, gt10_prorate_global, gt10_prorate, out_path=None):
    """Estimaciones dentro del umbral clínico y errores grandes cuando falta una subescala.

    Izquierda: % de estimaciones con error ≤ 2 puntos por escenario (modelo con
    ± sd, prorrateo y prorrateo global). Derecha: % de personas con error > 10
    puntos en los escenarios de subescala completa. `gt10_model` puede ser un
    arreglo (semillas, 3); entonces se dibuja la media con su desviación.
    """
    plt = _plt()
    x = np.arange(len(scenarios))
    pct_model_sd = np.nan_to_num(np.asarray(pct_model_sd, dtype=float), nan=0.0)
    g_model, g_model_sd = _mean_and_sd(gt10_model)
    g_glob = np.asarray(gt10_prorate_global, dtype=float)
    g_pro = np.asarray(gt10_prorate, dtype=float)
    with plt.rc_context(_STYLE):
        fig, (ax, ax2) = plt.subplots(1, 2, figsize=(13, 5.0), gridspec_kw={"width_ratios": [2.2, 1]})
        ax.errorbar(x - 0.2, pct_model, yerr=pct_model_sd, fmt="o", ms=6, color=COLOR_MODEL, capsize=3, lw=1.3,
                    label="Modelo (media ± DE entre semillas)")
        ax.plot(x, pct_prorate, "D", ms=5.5, color=COLOR_PRORATE, label="Prorrateo clínico")
        ax.plot(x + 0.2, pct_prorate_global, "s", ms=5.5, color=COLOR_PRORATE_GLOBAL, label="Prorrateo global")
        ax.set_ylim(0, 100)
        ax.set_ylabel("estimaciones con error ≤ 2 puntos (%)")
        _scenario_axis(ax, scenarios)
        ax.set_xlabel("Escenario de enmascaramiento")
        ax.grid(axis="x", visible=False)
        ax.set_title("Estimaciones dentro del umbral de 2 puntos", loc="left")

        xb = np.arange(len(block_labels))
        w = 0.26
        ax2.bar(xb - w, g_model, w, color=COLOR_MODEL,
                yerr=g_model_sd, capsize=3 if g_model_sd is not None else 0, error_kw={"lw": 1.1, "ecolor": "#333333"})
        ax2.bar(xb, g_glob, w, color=COLOR_PRORATE_GLOBAL)
        ax2.bar(xb + w, g_pro, w, color=COLOR_PRORATE)
        sd_plot = g_model_sd if g_model_sd is not None else np.zeros_like(g_model)
        top = float(np.max(np.r_[g_model + sd_plot, g_glob, g_pro]))
        for xs, vals, extra in ((xb - w, g_model, sd_plot), (xb, g_glob, 0 * g_glob), (xb + w, g_pro, 0 * g_pro)):
            for xi, v, e in zip(xs, vals, extra):
                ax2.text(xi, v + e + 0.015 * top, _num(v, 1), ha="center", va="bottom", fontsize=8)
        ax2.set_ylim(0, top * 1.15)
        ax2.set_xticks(xb)
        ax2.set_xticklabels(block_labels, rotation=35, ha="right")
        ax2.set_xlim(-0.6, len(block_labels) - 0.4)
        ax2.set_ylabel("personas con error > 10 puntos (%)")
        ax2.grid(axis="x", visible=False)
        ax2.set_title("Errores de más de 10 puntos\ncuando falta una subescala", loc="left")

        handles, lbls = ax.get_legend_handles_labels()
        first = lbls.index("Modelo (media ± DE entre semillas)")
        order = [first] + [i for i in range(len(lbls)) if i != first]
        fig.legend([handles[i] for i in order], [lbls[i] for i in order], loc="lower center", ncol=3,
                   bbox_to_anchor=(0.5, -0.01))
        fig.tight_layout(rect=(0, 0.07, 1, 1))
    _save(fig, out_path)
    return fig


def plot_capacity(configs: Sequence[Dict[str, Any]], base_band: Optional[Dict[str, Any]] = None, out_path=None):
    """Entropía cruzada de validación y MAE medio por configuración de capacidad.

    Cada configuración muestra un punto pequeño por semilla y un rombo con la media.
    `base_band` añade la franja media ± desviación de la configuración base.
    """
    plt = _plt()
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    x = np.arange(len(configs))
    ticks = [f"{c['label'].replace(' · ', chr(10))}\n({_thousands(c['n_parameters'])})" for c in configs]
    with plt.rc_context(_STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
        for ax, key, title, ylabel, dec in (
            (axes[0], "ce", "Entropía cruzada de validación", "entropía cruzada (media de 12 escenarios)", 4),
            (axes[1], "mae", "MAE medio del puntaje en validación", "MAE (puntos)", 3),
        ):
            if base_band is not None and key in base_band:
                m, sd = base_band[key]
                ax.axhspan(m - sd, m + sd, color=COLOR_GRAY, alpha=0.15, lw=0, zorder=0)
                ax.axhline(m, color=COLOR_GRAY, lw=1, ls=":", zorder=1)
            for i, c in enumerate(configs):
                vals = np.asarray(c[key], dtype=float)
                offs = np.linspace(-0.08, 0.08, len(vals)) if len(vals) > 1 else np.zeros(1)
                ax.plot(i + offs, vals, "o", ms=4.5, color=COLOR_MODEL, alpha=0.55, mec="none", zorder=3)
                ax.plot([i + 0.2], [vals.mean()], "D", ms=8, color=COLOR_MODEL, mec="white", mew=1, zorder=4)
                ax.annotate(_num(vals.mean(), dec), xy=(i + 0.2, vals.mean()), xytext=(7, 0),
                            textcoords="offset points", ha="left", va="center", fontsize=8.5)
            ax.set_xticks(x)
            ax.set_xticklabels(ticks)
            ax.set_xlim(-0.5, len(configs) - 0.3)
            ax.set_xlabel("configuración (entre paréntesis, número de parámetros)")
            ax.set_title(title, loc="left")
            ax.set_ylabel(ylabel)
            ax.grid(axis="x", visible=False)
        handles = [Line2D([], [], marker="o", ls="", ms=4.5, color=COLOR_MODEL, alpha=0.55, mec="none"),
                   Line2D([], [], marker="D", ls="", ms=8, color=COLOR_MODEL, mec="white")]
        lbls = ["una semilla", "media de las semillas"]
        if base_band is not None:
            handles.append(Patch(color=COLOR_GRAY, alpha=0.25))
            lbls.append("base: media ± desviación entre 5 semillas")
        fig.legend(handles, lbls, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.01))
        fig.tight_layout(rect=(0, 0.07, 1, 1))
    _save(fig, out_path)
    return fig


def plot_aux_contribution(families: Sequence[str], prorate, solo_dass, base, out_path=None):
    """MAE por familia del prorrateo, del modelo solo con los 42 ítems y del modelo base.

    Sobre la barra del modelo solo con los ítems DASS se indica qué parte de la
    ventaja del modelo base sobre el prorrateo conserva:
    100·(prorrateo − solo_dass)/(prorrateo − base).
    """
    plt = _plt()
    prorate = np.asarray(prorate, dtype=float)
    solo, solo_sd = _mean_and_sd(solo_dass)
    base_m, base_sd = _mean_and_sd(base)
    x = np.arange(len(families))
    w = 0.27
    series = ((x - w, prorate, None, COLOR_PRORATE, "Prorrateo"),
              (x, solo, solo_sd, COLOR_SOLO_DASS, "Modelo solo con los 42 ítems"),
              (x + w, base_m, base_sd, COLOR_MODEL, "Modelo base (con TIPI y demografía)"))
    top = float(np.max(np.r_[prorate, solo, base_m]))
    with plt.rc_context(_STYLE):
        fig, ax = plt.subplots(figsize=(11.5, 4.9))
        for xs, vals, sd, color, lab in series:
            ax.bar(xs, vals, w, color=color, label=lab, yerr=sd, capsize=3 if sd is not None else 0,
                   error_kw={"lw": 1.0, "ecolor": "#333333"})
            for xi, v, e in zip(xs, vals, sd if sd is not None else np.zeros_like(vals)):
                ax.text(xi, v + e + 0.012 * top, _num(v, 2), ha="center", va="bottom", fontsize=8.5)
        for xi, p, s, b in zip(x, prorate, solo, base_m):
            kept = 100.0 * (p - s) / (p - b)
            ax.text(xi, s + 0.075 * top, f"conserva\n{_num(kept, 0)} %", ha="center", va="bottom", fontsize=8,
                    color="#222222", linespacing=1.0)
        ax.set_ylim(0, top * 1.18)
        ax.set_xticks(x)
        ax.set_xticklabels(families)
        ax.set_xlim(-0.6, len(families) - 0.4)
        ax.set_ylabel("MAE (puntos)")
        ax.set_xlabel("Familia de escenarios")
        ax.grid(axis="x", visible=False)
        ax.set_title("Aporte de las fichas auxiliares (TIPI y demografía) al MAE", loc="left")
        ax.legend(loc="upper left", ncol=3)
        fig.tight_layout(rect=(0, 0.04, 1, 1))
        _footnote(fig, "“Conserva”: parte de la ventaja del modelo base sobre el prorrateo que mantiene "
                  "el modelo solo con los 42 ítems.")
    _save(fig, out_path)
    return fig


def plot_variant_differences(families: Sequence[str], diffs: Dict[str, Any], noise, out_path=None):
    """Diferencia de MAE de cada variante frente a la base, por familia de escenarios.

    `diffs` es {variante: arreglo (semillas, familias)} con la diferencia por
    semilla (negativo = menor error que la base); `noise` (familias,) es el doble
    del ruido de época, que se dibuja como franja sombreada alrededor de cero.
    """
    plt = _plt()
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    names = list(diffs.keys())
    noise = np.asarray(noise, dtype=float)
    y = np.arange(len(names))
    with plt.rc_context(_STYLE):
        fig, axes = plt.subplots(1, len(families), figsize=(13, 0.55 * len(names) + 2.6), sharex=True, sharey=True)
        axes = np.atleast_1d(axes)
        for f, (ax, fam) in enumerate(zip(axes, families)):
            ax.axvspan(-noise[f], noise[f], color=COLOR_GRAY, alpha=0.18, lw=0, zorder=0)
            ax.axvline(0, color="#222222", lw=1, zorder=1)
            for i, nm in enumerate(names):
                vals = np.asarray(diffs[nm], dtype=float)[:, f]
                ax.plot(vals, np.full(len(vals), i), "o", ms=4.5, color=COLOR_MODEL, alpha=0.5, mec="none", zorder=3)
                ax.plot([vals.mean()], [i], "D", ms=8, color=COLOR_MODEL, mec="white", mew=1, zorder=4)
            ax.set_title(f"{fam}\nruido: ±{_num(noise[f], 3)}", fontsize=10)
            ax.grid(axis="y", visible=False)
        axes[0].set_yticks(y)
        axes[0].set_yticklabels(names)
        axes[0].set_ylim(len(names) - 0.5, -0.5)
        for ax in axes[1:]:
            ax.tick_params(axis="y", left=False)
        fig.supxlabel("diferencia de MAE frente a la base (puntos)", fontsize=9.5, y=0.13)
        handles = [Line2D([], [], marker="o", ls="", ms=4.5, color=COLOR_MODEL, alpha=0.5, mec="none"),
                   Line2D([], [], marker="D", ls="", ms=8, color=COLOR_MODEL, mec="white"),
                   Patch(color=COLOR_GRAY, alpha=0.3)]
        fig.legend(handles, ["una semilla", "media de 3 semillas", "franja de ruido de época (±2 desviaciones)"],
                   loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.03))
        fig.suptitle("Variantes frente a la base: diferencia de MAE por familia", fontweight="bold", y=0.995)
        fig.tight_layout(rect=(0, 0.15, 1, 1))
        _footnote(fig, "A la izquierda de cero, menor error que la base.")
    _save(fig, out_path)
    return fig


def plot_scenario_differences(scenarios: Sequence[str], diffs: Dict[str, Any], out_path=None):
    """Diferencia de MAE frente a la base por escenario, para cada variante.

    `diffs` es {variante: arreglo (semillas, 12)}. Barras con la media de cada
    variante, puntos por semilla y la media anotada con signo.
    """
    plt = _plt()
    from matplotlib.lines import Line2D

    names = list(diffs.keys())
    x = np.arange(len(scenarios))
    k = len(names)
    w = 0.8 / k
    all_vals = np.concatenate([np.asarray(v, dtype=float).ravel() for v in diffs.values()])
    span = float(np.max(np.abs(all_vals)))
    with plt.rc_context(_STYLE):
        fig, ax = plt.subplots(figsize=(12, 5.2))
        ax.axhline(0, color="#222222", lw=1, zorder=2)
        for i, nm in enumerate(names):
            vals = np.asarray(diffs[nm], dtype=float)
            mean = vals.mean(axis=0)
            xs = x + (i - (k - 1) / 2) * w
            color = VARIANT_COLORS[i % len(VARIANT_COLORS)]
            ax.bar(xs, mean, w * 0.92, color=color, label=f"{nm} (media)", zorder=1)
            for s in range(vals.shape[0]):
                ax.plot(xs, vals[s], "o", ms=3.5, color="#222222", mec="white", mew=0.4, zorder=3)
            for xi, m, col in zip(xs, mean, vals.T):
                edge = col.max() if m >= 0 else col.min()
                edge = max(edge, m) if m >= 0 else min(edge, m)
                ax.text(xi, edge + (0.04 if m >= 0 else -0.04) * span, _num(m, 3, signed=True), ha="center",
                        va="bottom" if m >= 0 else "top", rotation=90, fontsize=7.5)
        ax.set_ylim(-span * 1.45, span * 1.45)
        _scenario_axis(ax, scenarios)
        ax.set_xlabel("Escenario de enmascaramiento")
        ax.set_ylabel("diferencia de MAE frente a la base (puntos)")
        ax.grid(axis="x", visible=False)
        ax.set_title("Diferencia de MAE frente a la base por escenario", loc="left")
        handles, lbls = ax.get_legend_handles_labels()
        handles.append(Line2D([], [], marker="o", ls="", ms=3.5, color="#222222"))
        lbls.append("una semilla")
        ax.legend(handles, lbls, loc="upper left", ncol=len(lbls))
        fig.tight_layout(rect=(0, 0.04, 1, 1))
        _footnote(fig, "Valores negativos: menor error que la base. Diferencias calculadas semilla a semilla.")
    _save(fig, out_path)
    return fig


def plot_before_after(seeds: Sequence, before: Dict[str, Any], after: Dict[str, Any], out_path=None):
    """Medias de las 12 épocas antes y después de la mejor época, una línea por semilla.

    Tres paneles: CE de entrenamiento, CE de validación y MAE de validación. El
    título de cada panel da el cambio medio (después − antes).
    """
    plt = _plt()
    panels = (("train_ce", "CE de entrenamiento", "entropía cruzada", 4),
              ("val_ce", "CE de validación", "entropía cruzada", 4),
              ("val_mae", "MAE de validación", "MAE (puntos)", 3))
    with plt.rc_context(_STYLE):
        fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.4))
        for ax, (key, title, ylabel, dec) in zip(axes, panels):
            b = np.asarray(before[key], dtype=float)
            a = np.asarray(after[key], dtype=float)
            for i, (bv, av) in enumerate(zip(b, a)):
                ax.plot([0, 1], [bv, av], "-o", ms=5, lw=1.5, color=RUN_COLORS[i % len(RUN_COLORS)])
            lo, hi = float(np.min(np.r_[a, b])), float(np.max(np.r_[a, b]))
            rng = (hi - lo) or abs(hi) * 0.01 or 1.0
            ax.set_ylim(lo - 0.08 * rng, hi + 0.08 * rng)
            ylab = _spread(a, 0.075 * rng * 1.16)
            for i, (av, yl) in enumerate(zip(a, ylab)):
                ax.annotate(f"{seeds[i]}", xy=(1, av), xytext=(1.1, yl), textcoords="data", ha="left",
                            va="center", fontsize=8.5, color=RUN_COLORS[i % len(RUN_COLORS)],
                            arrowprops=dict(arrowstyle="-", color="#bbbbbb", lw=0.6, shrinkA=0, shrinkB=3))
            ax.set_xticks([0, 1])
            ax.set_xticklabels(["12 épocas antes", "12 épocas después"])
            ax.set_xlim(-0.2, 1.4)
            ax.grid(axis="x", visible=False)
            ax.set_ylabel(ylabel)
            ax.set_title(f"{title}\ncambio medio: {_num((a - b).mean(), dec, signed=True)}")
        fig.suptitle("Antes y después de la mejor época (rótulo: semilla)", fontweight="bold", y=0.995)
        fig.tight_layout()
    _save(fig, out_path)
    return fig


def plot_capacity_gap(configs: Sequence[Dict[str, Any]], out_path=None):
    """Brecha de entropía cruzada entre `train` y `val` por configuración, y cambio tras la mejor época.

    Izquierda: CE en `train` (círculos) y en `val` (cuadrados) de cada semilla y sus
    medias, con la brecha media anotada. Derecha: cambio de la CE de validación
    tras la mejor época, un punto por corrida.
    """
    plt = _plt()
    from matplotlib.lines import Line2D

    x = np.arange(len(configs))
    ticks = [c["label"].replace(" · ", "\n") for c in configs]
    gaps = [float(np.mean(c["ce_val"]) - np.mean(c["ce_train"])) for c in configs]
    with plt.rc_context(_STYLE):
        fig, (ax, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8), gridspec_kw={"width_ratios": [1.5, 1]})
        for i, c in enumerate(configs):
            tr = np.asarray(c["ce_train"], dtype=float)
            va = np.asarray(c["ce_val"], dtype=float)
            ax.plot(np.full(len(tr), i - 0.15), tr, "o", ms=4.5, color=COLOR_MODEL, alpha=0.45, mec="none")
            ax.plot(np.full(len(va), i + 0.15), va, "s", ms=4.5, color=COLOR_PRORATE, alpha=0.45, mec="none")
            ax.plot([i - 0.15], [tr.mean()], "o", ms=9, color=COLOR_MODEL, mec="white", mew=1, zorder=4)
            ax.plot([i + 0.15], [va.mean()], "s", ms=9, color=COLOR_PRORATE, mec="white", mew=1, zorder=4)
            ax.plot([i - 0.15, i + 0.15], [tr.mean(), va.mean()], color="#999999", lw=1, zorder=2)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{t}\nbrecha {_num(g, 4, signed=True)}" for t, g in zip(ticks, gaps)])
        ax.set_xlim(-0.5, len(configs) - 0.5)
        ax.set_ylabel("entropía cruzada (celdas ocultas)")
        ax.grid(axis="x", visible=False)
        ax.set_title("Entropía cruzada en train y en validación", loc="left")
        ax.legend([Line2D([], [], marker="o", ls="", ms=8, color=COLOR_MODEL),
                   Line2D([], [], marker="s", ls="", ms=8, color=COLOR_PRORATE)],
                  ["train", "validación"], loc="upper left", ncol=2)
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo, hi + 0.12 * (hi - lo))

        for i, c in enumerate(configs):
            d = np.asarray(c["d_val_after"], dtype=float)
            offs = np.linspace(-0.08, 0.08, len(d)) if len(d) > 1 else np.zeros(1)
            ax2.plot(i + offs, d, "o", ms=6, color=COLOR_MODEL, mec="white", mew=0.6, zorder=3)
        ax2.axhline(0, color="#222222", lw=1, zorder=2)
        lim = float(np.max(np.abs(np.concatenate([np.asarray(c["d_val_after"], dtype=float) for c in configs]))))
        ax2.set_ylim(-lim * 1.3, lim * 1.3)
        ax2.set_xticks(x)
        ax2.set_xticklabels(ticks)
        ax2.set_xlim(-0.5, len(configs) - 0.5)
        ax2.set_ylabel("cambio de CE de validación (después − antes)")
        ax2.grid(axis="x", visible=False)
        ax2.set_title("Cambio de la validación tras la mejor época", loc="left")
        fig.tight_layout(rect=(0, 0.04, 1, 1))
        _footnote(fig, "Izquierda: marcadores pequeños, una semilla; grandes, la media; brecha = validación − train. "
                  "Derecha: media de las 12 épocas posteriores menos las 12 anteriores a la mejor.")
    _save(fig, out_path)
    return fig


def plot_subgroups(rows: Sequence[Dict[str, Any]], out_path=None):
    """MAE del modelo y del prorrateo por subgrupo (género, lengua materna, edad).

    Gráfico de mancuernas en dos paneles: todos los escenarios y subescala completa
    ausente. La barra del modelo en el primer panel es la desviación entre semillas.
    """
    plt = _plt()
    from matplotlib.lines import Line2D

    # Posiciones con un hueco entre agrupaciones
    ys, labels, seps, y, prev = [], [], [], 0.0, None
    for r in rows:
        if prev is not None and r["agrupacion"] != prev:
            seps.append(y + 0.3)
            y += 0.6
        ys.append(y)
        labels.append(f"{r['agrupacion']}: {r['grupo']} (n = {_thousands(r['n'])})")
        prev = r["agrupacion"]
        y += 1.0
    ys = np.asarray(ys)
    with plt.rc_context(_STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(12.5, 0.42 * len(rows) + 2.0), sharey=True)
        for ax, km, kp, ksd, title in ((axes[0], "mae_modelo", "mae_prorrateo", "mae_modelo_sd", "Todos los escenarios"),
                                       (axes[1], "mae_modelo_bloque", "mae_prorrateo_bloque", None,
                                        "Subescala completa ausente")):
            m = np.array([r[km] for r in rows], dtype=float)
            p = np.array([r[kp] for r in rows], dtype=float)
            top = float(np.max(np.r_[m, p]))
            for yi, mv, pv in zip(ys, m, p):
                ax.plot([mv, pv], [yi, yi], color="#bbbbbb", lw=2, zorder=1)
            if ksd is not None:
                sd = np.array([r[ksd] for r in rows], dtype=float)
                ax.errorbar(m, ys, xerr=sd, fmt="none", ecolor="#333333", capsize=2, lw=1, zorder=2)
            ax.plot(m, ys, "o", ms=8, color=COLOR_MODEL, mec="white", mew=0.8, zorder=3)
            ax.plot(p, ys, "D", ms=7, color=COLOR_PRORATE, mec="white", mew=0.8, zorder=3)
            for yi, mv, pv in zip(ys, m, p):
                for v, other in ((mv, pv), (pv, mv)):
                    left = v <= other
                    ax.annotate(_num(v, 2), xy=(v, yi), xytext=(-8 if left else 8, 0), textcoords="offset points",
                                ha="right" if left else "left", va="center", fontsize=8.5)
            for s in seps:
                ax.axhline(s, color="#cccccc", lw=0.8)
            ax.set_xlim(0, top * 1.18)
            ax.set_xlabel("MAE (puntos)")
            ax.set_title(title, loc="left")
            ax.grid(axis="y", visible=False)
        axes[0].set_yticks(ys)
        axes[0].set_yticklabels(labels)
        axes[0].set_ylim(ys.max() + 0.6, -0.6)
        handles = [Line2D([], [], marker="o", ls="", ms=8, color=COLOR_MODEL),
                   Line2D([], [], marker="D", ls="", ms=7, color=COLOR_PRORATE)]
        fig.legend(handles, ["Modelo (media entre semillas; barra: ± DE)", "Prorrateo clínico"],
                   loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.01))
        fig.suptitle("MAE por subgrupo en validación", fontweight="bold", y=0.995)
        fig.tight_layout(rect=(0, 0.06, 1, 1))
    _save(fig, out_path)
    return fig


def plot_severity_bias(rows: Sequence[Dict[str, Any]], out_path=None):
    """Sesgo y MAE por nivel de severidad real, modelo frente a prorrateo.

    Una columna por familia (en el orden en que aparecen en `rows`); fila superior,
    sesgo (estimado − real); fila inferior, MAE. Los niveles conservan su orden.
    """
    plt = _plt()
    import textwrap

    fams = list(dict.fromkeys(r["familia"] for r in rows))
    w = 0.38
    with plt.rc_context(_STYLE):
        fig, axes = plt.subplots(2, len(fams), figsize=(12.5, 8.0), sharey="row", squeeze=False)
        for c, fam in enumerate(fams):
            sub = [r for r in rows if r["familia"] == fam]
            x = np.arange(len(sub))
            for rr, (km, kp, ylabel) in enumerate((("sesgo_modelo", "sesgo_prorrateo", "sesgo (estimado − real, puntos)"),
                                                  ("mae_modelo", "mae_prorrateo", "MAE (puntos)"))):
                ax = axes[rr, c]
                m = np.array([r[km] for r in sub], dtype=float)
                p = np.array([r[kp] for r in sub], dtype=float)
                ax.bar(x - w / 2, m, w, color=COLOR_MODEL, label="Modelo")
                ax.bar(x + w / 2, p, w, color=COLOR_PRORATE, label="Prorrateo clínico")
                ax.axhline(0, color="#222222", lw=1)
                signed = rr == 0
                for xs, vals in ((x - w / 2, m), (x + w / 2, p)):
                    for xi, v in zip(xs, vals):
                        ax.annotate(_num(v, 1, signed=signed), xy=(xi, v), xytext=(0, 2 if v >= 0 else -2),
                                    textcoords="offset points", ha="center", va="bottom" if v >= 0 else "top",
                                    fontsize=8)
                ax.set_xticks(x)
                ax.set_xticklabels([textwrap.fill(r["severidad"], 14, break_long_words=False) for r in sub] if rr == 1 else [])
                ax.set_xlim(-0.6, len(sub) - 0.4)
                ax.grid(axis="x", visible=False)
                if c == 0:
                    ax.set_ylabel(ylabel)
                if rr == 0:
                    ax.set_title(fam)
            axes[1, c].set_xlabel("Severidad real")
        for rr in range(2):
            lo, hi = axes[rr, 0].get_ylim()
            pad = 0.08 * (hi - lo)
            axes[rr, 0].set_ylim(min(lo, 0) - (pad if lo < 0 else 0), hi + pad)
        handles, lbls = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, lbls, loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.015))
        fig.suptitle("Sesgo y MAE por nivel de severidad real", fontweight="bold", y=0.995)
        fig.tight_layout(rect=(0, 0.06, 1, 1))
        _footnote(fig, "Sesgo positivo: sobreestima. Sesgo negativo: subestima.")
    _save(fig, out_path)
    return fig


def _place_labels(ax, xs, ys, texts, fontsize=8.5):
    """Rotula puntos probando varias posiciones y elige la primera que no se solapa."""
    fig = ax.figure
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    pts = ax.transData.transform(np.c_[xs, ys])
    taken = []
    cands = [(7, 7), (7, -7), (-7, 7), (-7, -7), (0, 11), (0, -11), (12, 0), (-12, 0), (14, 14), (-14, -14),
             (14, -14), (-14, 14), (0, 20), (0, -20)]
    for x, y, t in zip(xs, ys, texts):
        placed = None
        for dx, dy in cands:
            ha = "left" if dx > 0 else ("right" if dx < 0 else "center")
            va = "bottom" if dy > 0 else ("top" if dy < 0 else "center")
            ann = ax.annotate(t, xy=(x, y), xytext=(dx, dy), textcoords="offset points", ha=ha, va=va,
                              fontsize=fontsize, color="#222222")
            bb = ann.get_window_extent(renderer).expanded(1.05, 1.1)
            clash = any(bb.overlaps(o) for o in taken)
            clash = clash or any(bb.contains(px, py) for px, py in pts)
            if not clash:
                placed = ann
                taken.append(bb)
                break
            ann.remove()
        if placed is None:   # ninguna posición libre: se usa la primera
            ann = ax.annotate(t, xy=(x, y), xytext=cands[0], textcoords="offset points", ha="left", va="bottom",
                              fontsize=fontsize, color="#222222")
            taken.append(ann.get_window_extent(renderer))


def plot_item_scatter(difficulty, max_corr, subscale_names: Sequence[str], highlight: Optional[Sequence[int]] = None,
                      out_path=None):
    """Error de reconstrucción de cada ítem frente a su mayor correlación con otro ítem.

    Un punto por ítem, coloreado por subescala (colores de `plot_item_difficulty`).
    `highlight` (índices base 0) rotula ítems como "Q<i+1>". Se anota la
    correlación de Pearson entre ambas cantidades.
    """
    plt = _plt()
    from matplotlib.lines import Line2D

    d = np.asarray(difficulty, dtype=float)
    mc = np.asarray(max_corr, dtype=float)
    keys = [_SUBSCALE_KEY_OF.get(n, n) for n in subscale_names]
    ok = ~(np.isnan(d) | np.isnan(mc))
    r = float(np.corrcoef(mc[ok], d[ok])[0, 1])
    with plt.rc_context(_STYLE):
        fig, ax = plt.subplots(figsize=(10, 6))
        for sk in SUBSCALE_KEYS:
            sel = np.array([k == sk for k in keys])
            ax.plot(mc[sel], d[sel], "o", ms=8, color=SUBSCALE_COLORS[sk], mec="white", mew=0.8, ls="",
                    label=SUBSCALE_LABELS[sk], zorder=3)
        ax.set_xlabel("mayor correlación del ítem con otro ítem (train)")
        ax.set_ylabel("error medio de reconstrucción (0 a 3)")
        ax.set_title("Error de reconstrucción por ítem frente a su parecido con otros ítems", loc="left")
        xr = np.nanmax(mc) - np.nanmin(mc)
        yr = np.nanmax(d) - np.nanmin(d)
        ax.set_xlim(np.nanmin(mc) - 0.08 * xr, np.nanmax(mc) + 0.08 * xr)
        ax.set_ylim(np.nanmin(d) - 0.1 * yr, np.nanmax(d) + 0.12 * yr)
        ax.legend(handles=[Line2D([], [], marker="o", ls="", ms=8, color=SUBSCALE_COLORS[sk], mec="white")
                           for sk in SUBSCALE_KEYS], labels=[SUBSCALE_LABELS[sk] for sk in SUBSCALE_KEYS],
                  loc="lower left", ncol=3)
        ax.text(0.98, 0.96, f"r = {_num(r, 2)}", transform=ax.transAxes, ha="right", va="top", fontsize=10.5,
                bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="#cccccc"))
        fig.tight_layout()
        if highlight:
            idx = list(highlight)
            _place_labels(ax, mc[idx], d[idx], [f"Q{i + 1}" for i in idx])
    _save(fig, out_path)
    return fig


def plot_attention_by_layer(rows: Sequence[Dict[str, Any]], uniform_aux: Optional[float] = None, out_path=None):
    """Atención por capa: razón misma/otra subescala y atención total a las fichas auxiliares.

    `rows` tiene una entrada por semilla y capa con `semilla`, `capa` (1..3),
    `razon` y `hacia_auxiliares`. Una línea por semilla.
    """
    plt = _plt()
    seeds = list(dict.fromkeys(r["semilla"] for r in rows))
    layers = sorted({int(r["capa"]) for r in rows})
    with plt.rc_context(_STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
        for i, s in enumerate(seeds):
            sub = sorted([r for r in rows if r["semilla"] == s], key=lambda r: r["capa"])
            color = RUN_COLORS[i % len(RUN_COLORS)]
            xs = [int(r["capa"]) for r in sub]
            axes[0].plot(xs, [r["razon"] for r in sub], "-o", ms=6, lw=1.6, color=color, label=f"semilla {s}")
            axes[1].plot(xs, [r["hacia_auxiliares"] for r in sub], "-o", ms=6, lw=1.6, color=color)
        axes[0].axhline(1.0, color=COLOR_GRAY, ls="--", lw=1.1, label="sin preferencia (razón 1)")
        if uniform_aux is not None:
            axes[1].axhline(uniform_aux, color=COLOR_GRAY, ls=":", lw=1.3,
                            label=f"reparto uniforme ({_num(uniform_aux, 3)})")
        axes[0].set_title("Atención a la misma subescala frente a otra (razón)", loc="left")
        axes[0].set_ylabel("razón (misma / otra subescala)")
        axes[1].set_title("Atención total hacia las 17 fichas auxiliares", loc="left")
        axes[1].set_ylabel("proporción de la atención de los ítems DASS")
        for ax in axes:
            ax.set_xticks(layers)
            ax.set_xticklabels([f"capa {c}" for c in layers])
            ax.set_xlim(layers[0] - 0.3, layers[-1] + 0.3)
            ax.set_ylim(0, ax.get_ylim()[1] * 1.08)
            ax.grid(axis="x", visible=False)
        handles, lbls = axes[0].get_legend_handles_labels()
        h2, l2 = axes[1].get_legend_handles_labels()
        fig.legend(handles + h2, lbls + l2, loc="lower center", ncol=len(lbls + l2), bbox_to_anchor=(0.5, -0.01))
        fig.tight_layout(rect=(0, 0.07, 1, 1))
    _save(fig, out_path)
    return fig


def plot_attention_blocks(mats: Sequence, seeds: Sequence, uniform: Optional[float] = None, out_path=None):
    """Atención media entre subescalas en la última capa: un mapa 3 × 3 por semilla.

    Fila: subescala que consulta; columna: subescala atendida. Escala de color
    común a todos los paneles.
    """
    plt = _plt()
    import matplotlib as mpl

    mats = [np.asarray(m, dtype=float) for m in mats]
    vmin = 0.0
    vmax = max(float(m.max()) for m in mats)
    norm = mpl.colors.Normalize(vmin=vmin, vmax=vmax)
    cmap = mpl.colormaps["Blues"]
    names = [SUBSCALE_LABELS[sk] for sk in SUBSCALE_KEYS]
    n = len(mats)
    with plt.rc_context({**_STYLE, "axes.grid": False}):
        fig, axes = plt.subplots(1, n + 1, figsize=(3.9 * n + 0.8, 4.6),
                                 gridspec_kw={"width_ratios": [1] * n + [0.06]})
        for ax, m, s in zip(axes[:n], mats, seeds):
            im = ax.imshow(m, cmap=cmap, norm=norm, aspect="equal")
            for i in range(3):
                for j in range(3):
                    ax.text(j, i, _num(m[i, j], 4), ha="center", va="center", fontsize=9,
                            color=_text_color_on(cmap(norm(m[i, j]))))
            ax.set_xticks(range(3))
            ax.set_xticklabels(names)
            ax.set_yticks(range(3))
            ax.set_yticklabels(names if ax is axes[0] else [])
            ax.set_xlabel("atendida")
            ax.set_title(f"semilla {s}")
            ax.tick_params(length=0)
            for sp in ax.spines.values():
                sp.set_visible(False)
        axes[0].set_ylabel("consulta")
        cb = fig.colorbar(im, cax=axes[n])
        cb.set_label("peso de atención medio por ítem")
        fig.suptitle("Última capa: atención media entre subescalas", fontweight="bold", y=0.995)
        top = 0.93
        if uniform is not None:
            fig.text(0.5, 0.935, f"atención uniforme = {_num(uniform, 4)}", ha="center", va="top", fontsize=9.5,
                     color=COLOR_GRAY)
            top = 0.90
        fig.tight_layout(rect=(0, 0, 1, top))
    _save(fig, out_path)
    return fig


def _ensure_backend() -> None:
    """Usa `Agg` solo si no hay un backend interactivo disponible (ejecución sin pantalla)."""
    import os

    import matplotlib

    if os.environ.get("MPLBACKEND"):
        return
    if not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        matplotlib.use("Agg")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Figuras de la Fase 1 a partir de una corrida guardada (no entrena)")
    p.add_argument("--run-id", required=True, help="identificador de la corrida en runs/pretrain/")
    p.add_argument("--out-dir", type=Path, default=FIGURES_DIR)
    p.add_argument("--runs-root", type=Path, default=RUNS_ROOT)
    args = p.parse_args(argv)

    _ensure_backend()
    rd = run_dir_of(args.run_id, args.runs_root)
    if not rd.exists():
        raise SystemExit(f"No existe la corrida {rd}")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    plt = _plt()
    out1 = args.out_dir / "07_curvas_preentrenamiento.png"
    out2 = args.out_dir / "08_mae_por_escenario.png"
    plt.close(plot_training_curves([rd], out_path=out1))
    plt.close(plot_scenario_mae(rd, out_path=out2))
    print(f"Figura guardada: {out1}")
    print(f"Figura guardada: {out2}")


if __name__ == "__main__":
    main()
