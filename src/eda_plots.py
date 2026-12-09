"""Generación de figuras de EDA, limpieza, particiones y máscaras (Integrante 1).

Usa exclusivamente `numpy` y `matplotlib` para correr en cualquier entorno.
Las figuras se guardan en `figures/` en 180 DPI, listas para el cuaderno y la exposición.
"""

from __future__ import annotations

import json
import os
from collections import Counter
from pathlib import Path
import numpy as np

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .constants import (
    PROCESSED_DIR,
    FIGURES_DIR,
    DEP_IDX,
    ANX_IDX,
    STR_IDX,
    TIPI_COLS,
    SUBSCALE_NAMES,
    SEVERITY_LABELS,
    SEVERITY_CUTOFFS,
)
from .data_pipeline import load_processed_splits
from .masking import load_eval_masks, MASK_SCENARIOS


def _style():
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "#fafafa",
        "axes.grid": True,
        "grid.alpha": 0.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
    })


def generate_all_figures(
    processed_dir: Path = PROCESSED_DIR,
    fig_dir: Path = FIGURES_DIR,
) -> list[Path]:
    _style()
    fig_dir.mkdir(parents=True, exist_ok=True)

    with open(processed_dir / "dataset_metadata.json", encoding="utf-8") as f:
        meta = json.load(f)

    tr = load_processed_splits("train", processed_dir / "dass42_splits.npz")
    va = load_processed_splits("val", processed_dir / "dass42_splits.npz")
    te = load_processed_splits("test", processed_dir / "dass42_splits.npz")
    val_masks = load_eval_masks("val", processed_dir / "eval_masks.npz")

    saved: list[Path] = []

    # ------------------------------------------------------------------
    # FIGURA 1: Auditoría de limpieza y faltantes reales (0 -> NaN)
    # ------------------------------------------------------------------
    audit = meta["audit"]
    n_raw = audit["n_raw"]
    after_vcl = n_raw - audit["dropped_vcl_fake"]
    after_age = after_vcl - audit["dropped_invalid_age"]
    after_time = after_age - audit["dropped_speeder_time"]
    n_clean = audit["n_clean"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8))

    stages = [
        "Crudo\n(OpenPsychometrics)",
        "Filtro validez\n(VCL6/9/12 = 0)",
        "Edad válida\n[13, 90]",
        "Tiempo ≥ 42 s\n+ sin duplicados",
    ]
    counts = [n_raw, after_vcl, after_age, n_clean]
    colors = ["#64748b", "#3b82f6", "#2563eb", "#0f766e"]
    bars = ax1.bar(stages, counts, color=colors, width=0.58, edgecolor="white")
    ax1.set_ylim(0, n_raw * 1.15)
    ax1.set_ylabel("Número de participantes")
    ax1.set_title("A. Embudo de limpieza y control de calidad")
    for b, c in zip(bars, counts):
        pct = 100.0 * c / n_raw
        ax1.text(b.get_x() + b.get_width() / 2, c + 600, f"{c:,}\n({pct:.1f}%)",
                 ha="center", va="bottom", fontsize=9, fontweight="bold")

    miss_dict = audit["cell_missing_replacements"]
    miss_items = sorted(miss_dict.items(), key=lambda x: x[1], reverse=True)
    m_labels = [k for k, _ in miss_items]
    m_pcts = [100.0 * v / n_clean for _, v in miss_items]
    y_pos = np.arange(len(m_labels))
    ax2.barh(y_pos, m_pcts, color="#f59e0b", edgecolor="white")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(m_labels, fontsize=8.5)
    ax2.invert_yaxis()
    ax2.set_xlabel("% de celdas faltantes reales (0 → NaN) en dataset limpio")
    ax2.set_title("B. Faltantes reales en variables auxiliares (TIPI y demografía)")
    for i, p in enumerate(m_pcts):
        ax2.text(p + 0.06, i, f"{p:.2f}%", va="center", fontsize=8)
    ax2.set_xlim(0, max(m_pcts) * 1.22)

    fig.tight_layout()
    p1 = fig_dir / "01_limpieza_y_calidad.png"
    fig.savefig(p1, dpi=180, bbox_inches="tight")
    plt.close(fig)
    saved.append(p1)

    # ------------------------------------------------------------------
    # FIGURA 2: Distribución de subescalas y severidad clínica (Train)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(2, 3, figsize=(14, 7.5))
    sub_titles = ["Depresión", "Ansiedad", "Estrés"]
    sub_colors = ["#2563eb", "#7c3aed", "#dc2626"]
    sev_colors = ["#10b981", "#84cc16", "#f59e0b", "#f97316", "#dc2626"]

    for j, (name, title, col) in enumerate(zip(SUBSCALE_NAMES, sub_titles, sub_colors)):
        scores = tr["y_scores"][:, j]
        sev = tr["y_sev"][:, j]
        ax_top = axes[0, j]
        ax_top.hist(scores, bins=np.arange(-0.5, 43.5, 1.0), color=col, alpha=0.82, edgecolor="white", linewidth=0.4)
        for cut in SEVERITY_CUTOFFS[name]:
            ax_top.axvline(cut + 0.5, color="#111827", linestyle="--", linewidth=1.0, alpha=0.7)
        ax_top.set_title(f"{title} (μ={scores.mean():.1f}, σ={scores.std():.1f})", fontsize=10.5)
        ax_top.set_xlabel("Puntaje total (0–42)")
        if j == 0:
            ax_top.set_ylabel("Frecuencia")

        ax_bot = axes[1, j]
        sev_counts = np.bincount(sev, minlength=5)
        sev_pcts = 100.0 * sev_counts / len(sev)
        b_sev = ax_bot.bar(SEVERITY_LABELS, sev_pcts, color=sev_colors, edgecolor="white")
        ax_bot.set_ylim(0, max(sev_pcts) * 1.22)
        ax_bot.tick_params(axis="x", rotation=20)
        ax_bot.set_title(f"{title} — Severidad (Riesgo alto: {100*tr['y_high_risk'][:,j].mean():.1f}%)", fontsize=10.5)
        if j == 0:
            ax_bot.set_ylabel("% participantes (Train)")
        for b, pct in zip(b_sev, sev_pcts):
            ax_bot.text(b.get_x() + b.get_width() / 2, pct + 0.8, f"{pct:.1f}%", ha="center", fontsize=8.5)

    fig.suptitle("Distribución clínica oficial DASS-42 (Conjunto de Entrenamiento, n = 24,176)", fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    p2 = fig_dir / "02_distribucion_subescalas_y_severidad.png"
    fig.savefig(p2, dpi=180, bbox_inches="tight")
    plt.close(fig)
    saved.append(p2)

    # ------------------------------------------------------------------
    # FIGURA 3: Matriz de correlación 42x42 ordenada por subescala (Train)
    # ------------------------------------------------------------------
    order_idx = DEP_IDX + ANX_IDX + STR_IDX
    qa_ord = tr["qa"][:, order_idx].astype(np.float64)
    corr = np.corrcoef(qa_ord, rowvar=False)

    fig, ax = plt.subplots(figsize=(9.5, 8.2))
    im = ax.imshow(corr, cmap="RdYlBu_r", vmin=0.0, vmax=0.85, aspect="equal")
    # Líneas divisorias de bloques 14 / 28
    for pos in [13.5, 27.5]:
        ax.axhline(pos, color="black", linewidth=2.0)
        ax.axvline(pos, color="black", linewidth=2.0)

    labels_ord = [f"Q{i+1}" for i in order_idx]
    ax.set_xticks(range(0, 42, 2))
    ax.set_xticklabels([labels_ord[i] for i in range(0, 42, 2)], rotation=90, fontsize=7.5)
    ax.set_yticks(range(0, 42, 2))
    ax.set_yticklabels([labels_ord[i] for i in range(0, 42, 2)], fontsize=7.5)

    # Etiquetas de bloques
    for center, lbl in [(6.5, "DEPRESIÓN (14)"), (20.5, "ANSIEDAD (14)"), (34.5, "ESTRÉS (14)")]:
        ax.text(center, -1.2, lbl, ha="center", va="bottom", fontsize=10, fontweight="bold")

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Correlación de Pearson (r)")
    fig.suptitle("Estructura de correlación entre las 42 preguntas DASS (Train)\nBloques diagonales + interacciones cruzadas que motivan atención multi-cabeza", fontsize=12, fontweight="bold", y=1.02)

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    p3 = fig_dir / "03_matriz_correlacion_dass42.png"
    fig.savefig(p3, dpi=180, bbox_inches="tight")
    plt.close(fig)
    saved.append(p3)

    # ------------------------------------------------------------------
    # FIGURA 4: Señal de TIPI y sesgos demográficos reales
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))

    # 4A: Correlación TIPI vs DASS (Train)
    tipi_corr = np.zeros((10, 3))
    for i in range(10):
        col_v = tr["tipi"][:, i]
        ok = ~np.isnan(col_v)
        for j in range(3):
            tipi_corr[i, j] = np.corrcoef(col_v[ok], tr["y_scores"][ok, j])[0, 1]

    im4 = axes[0].imshow(tipi_corr, cmap="coolwarm", vmin=-0.65, vmax=0.65, aspect="auto")
    axes[0].set_xticks([0, 1, 2])
    axes[0].set_xticklabels(["Depresión", "Ansiedad", "Estrés"])
    axes[0].set_yticks(range(10))
    axes[0].set_yticklabels(TIPI_COLS)
    for i in range(10):
        for j in range(3):
            axes[0].text(j, i, f"{tipi_corr[i, j]:+.2f}", ha="center", va="center", fontsize=8,
                         color="white" if abs(tipi_corr[i, j]) > 0.35 else "black")
    fig.colorbar(im4, ax=axes[0], fraction=0.046, pad=0.04)
    axes[0].set_title("A. Correlación TIPI (Big-5) vs. DASS")

    # 4B: Top 8 países (en todo el dataset limpio)
    all_countries = np.concatenate([tr["country"], va["country"], te["country"]])
    top_c = Counter(all_countries.tolist()).most_common(8)
    c_names = [k for k, _ in top_c]
    c_pcts = [100.0 * v / len(all_countries) for _, v in top_c]
    y_c = np.arange(len(c_names))
    axes[1].barh(y_c, c_pcts, color="#0284c7", edgecolor="white")
    axes[1].set_yticks(y_c)
    axes[1].set_yticklabels(c_names)
    axes[1].invert_yaxis()
    axes[1].set_xlabel("% participantes")
    axes[1].set_title("B. Sesgo geográfico (Top 8 países)")
    for i, pct in enumerate(c_pcts):
        axes[1].text(pct + 0.8, i, f"{pct:.1f}%", va="center", fontsize=8.5)
    axes[1].set_xlim(0, max(c_pcts) * 1.2)

    # 4C: Distribución de edad y género
    all_age = np.concatenate([tr["demo_num"][:, 0], va["demo_num"][:, 0], te["demo_num"][:, 0]])
    all_gender = np.concatenate([tr["demo_cat"][:, 0], va["demo_cat"][:, 0], te["demo_cat"][:, 0]])
    g_fem = 100.0 * np.mean(all_gender == 2)
    g_mal = 100.0 * np.mean(all_gender == 1)
    axes[2].hist(all_age, bins=np.arange(12.5, 70.5, 2.0), color="#0f766e", alpha=0.85, edgecolor="white")
    axes[2].axvline(np.median(all_age), color="#dc2626", linestyle="--", linewidth=1.5,
                    label=f"Mediana = {np.median(all_age):.0f} años")
    axes[2].set_xlabel("Edad (años)")
    axes[2].set_ylabel("Frecuencia")
    axes[2].set_title(f"C. Edad y género (Mujer {g_fem:.1f}% / Hombre {g_mal:.1f}%)")
    axes[2].legend(frameon=True)

    fig.tight_layout()
    p4 = fig_dir / "04_tipi_y_sesgos_demograficos.png"
    fig.savefig(p4, dpi=180, bbox_inches="tight")
    plt.close(fig)
    saved.append(p4)

    # ------------------------------------------------------------------
    # FIGURA 5: Verificación de particiones estratificadas y máscaras
    # ------------------------------------------------------------------
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(14, 5.2), gridspec_kw={"width_ratios": [1.0, 1.35]})

    # 5A: Tasa de riesgo alto idéntica en train / val / test
    x = np.arange(3)
    w = 0.25
    for k, (sp, sp_lbl, col) in enumerate([("train", "Train (70%)", "#2563eb"),
                                            ("val", "Val (15%)", "#f59e0b"),
                                            ("test", "Test (15%)", "#10b981")]):
        rates = [100.0 * meta["split_stats"][sp]["high_risk_rate"][s] for s in SUBSCALE_NAMES]
        bars = ax_l.bar(x + (k - 1) * w, rates, width=w, label=sp_lbl, color=col, edgecolor="white")
        for b, r in zip(bars, rates):
            ax_l.text(b.get_x() + b.get_width() / 2, r + 0.7, f"{r:.1f}%", ha="center", fontsize=7.5)
    ax_l.set_xticks(x)
    ax_l.set_xticklabels(["Depresión\n(≥21)", "Ansiedad\n(≥15)", "Estrés\n(≥26)"])
    ax_l.set_ylim(0, 62)
    ax_l.set_ylabel("% Riesgo clínico alto (Severe / ExtSevere)")
    ax_l.set_title("A. Balance exacto entre Train, Val y Test")
    ax_l.legend(frameon=True)

    # 5B: Porcentaje enmascarado en los 12 escenarios congelados
    sc_names = MASK_SCENARIOS
    sc_pcts = [meta["mask_summary"][s]["test_masked_pct"] for s in sc_names]
    sc_colors = [
        "#3b82f6" if s.startswith("mcar") else
        "#8b5cf6" if s.startswith("dropout") else
        "#ec4899"
        for s in sc_names
    ]
    y_sc = np.arange(len(sc_names))
    ax_r.barh(y_sc, sc_pcts, color=sc_colors, edgecolor="white")
    ax_r.set_yticks(y_sc)
    ax_r.set_yticklabels(sc_names, fontsize=9)
    ax_r.invert_yaxis()
    ax_r.set_xlabel("% de preguntas ocultas en evaluación (Val y Test congelados)")
    ax_r.set_title("B. Los 12 escenarios compartidos de enmascaramiento\n(Azul: MCAR · Morado: Abandono real Q#I · Rosa: Bloques)")
    ax_r.set_xlim(0, 92)
    for i, (s, p) in enumerate(zip(sc_names, sc_pcts)):
        k_items = meta["mask_summary"][s]["items_masked_per_row_test"]
        ax_r.text(p + 1.0, i, f"{p:.1f}% ({k_items:.0f}/42 ítems)", va="center", fontsize=8.2)

    fig.tight_layout()
    p5 = fig_dir / "05_validacion_particiones_y_mascaras.png"
    fig.savefig(p5, dpi=180, bbox_inches="tight")
    plt.close(fig)
    saved.append(p5)

    # ------------------------------------------------------------------
    # FIGURA 6: Patrón visual de 4 máscaras sobre 30 participantes reales
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 4, figsize=(14.5, 4.0))
    demo_scenarios = [
        ("mcar_40", "MCAR 40%\n(aleatorio por persona)"),
        ("dropout_k20", "Abandono k=20\n(orden real Q#I > 20)"),
        ("block_dep_100", "Bloque Depresión 100%\n(14 ítems de Dep ocultos)"),
        ("block_mixed_70", "Bloque Mixto 70%\n(1 subescala + ruido)"),
    ]
    for ax, (sc, ttl) in zip(axes, demo_scenarios):
        # Ordenar columnas por subescala para ver claramente los bloques
        m_sub = val_masks[sc][:30][:, order_idx].astype(int)
        ax.imshow(m_sub, cmap="Blues", vmin=0, vmax=1, aspect="auto", interpolation="nearest")
        for pos in [13.5, 27.5]:
            ax.axvline(pos, color="#dc2626", linewidth=1.2, linestyle="--")
        ax.set_title(ttl, fontsize=9.5)
        ax.set_xlabel("Ítems (Dep | Anx | Str)")
        ax.set_xticks([6.5, 20.5, 34.5])
        ax.set_xticklabels(["Dep", "Anx", "Str"], fontsize=8.5)
    axes[0].set_ylabel("Primeros 30 participantes (Val)")
    fig.suptitle("Visualización de máscaras congeladas (Azul = ítem OCULTO / True; Blanco = OBSERVADO / False)", fontsize=11.5, fontweight="bold", y=1.03)
    fig.tight_layout()
    p6 = fig_dir / "06_patrones_visuales_mascaras.png"
    fig.savefig(p6, dpi=180, bbox_inches="tight")
    plt.close(fig)
    saved.append(p6)

    return saved


if __name__ == "__main__":
    paths = generate_all_figures()
    print(f"Generadas {len(paths)} figuras en {FIGURES_DIR}:")
    for p in paths:
        print(" -", p.name)
