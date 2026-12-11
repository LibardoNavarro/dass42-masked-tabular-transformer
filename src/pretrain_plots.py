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
