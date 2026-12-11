"""Figuras de evaluación estadística, curva de tolerancia y atención (Integrante 5).

Lee exclusivamente los resultados guardados en `runs/eval/` (por defecto `val`)
y genera las figuras 29 a 34 en `figures/` (180 DPI), listas para el cuaderno 05
y la exposición. No entrena ni carga `test`.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import List
import numpy as np

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .constants import ANX_IDX, DEP_IDX, FIGURES_DIR, SEVERITY_LABELS, STR_IDX, SUBSCALE_NAMES
from .evaluate import CLINICAL_THRESHOLD, EVAL_DIR
from .masking import MASK_SCENARIOS
from .pretrain_analysis import FAMILIES


def _style():
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "#fafafa",
        "axes.grid": True,
        "grid.alpha": 0.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 10,
        "axes.titlesize": 11.2,
        "axes.titleweight": "bold",
    })


def generate_eval_figures(
    split: str = "val",
    eval_dir: Path = EVAL_DIR,
    fig_dir: Path = FIGURES_DIR,
) -> List[Path]:
    _style()
    fig_dir.mkdir(parents=True, exist_ok=True)

    with open(eval_dir / f"{split}_summary.json", encoding="utf-8") as f:
        rep = json.load(f)
    attn_path = eval_dir / f"attention_{split}.npz"
    attn_npz = np.load(attn_path) if attn_path.exists() else None

    saved: List[Path] = []
    split_lbl = "Validación" if split == "val" else "Prueba"

    # ------------------------------------------------------------------
    # FIGURA 29: Curva densa de tolerancia frente al umbral de 2 puntos
    # ------------------------------------------------------------------
    tc = rep["tolerance_curve"]
    counts = np.array(tc["counts"])
    fig, axes = plt.subplots(2, 3, figsize=(14.5, 7.8), sharex=True, sharey=True)
    sub_titles = ["Depresión", "Ansiedad", "Estrés"]
    row_specs = [
        ("mcar", "Omisión aleatoria (MCAR)"),
        ("dropout", "Abandono temprano real (Q#I)"),
    ]
    method_styles = [
        ("prorrateo_subescala", "Prorrateo (subescala)", "#f59e0b", "--", "o"),
        ("prorrateo_global", "Prorrateo (global)", "#64748b", ":", "s"),
        ("transformer_f1_comite", "Transformer Fase 1 (comité 5 sem.)", "#2563eb", "-", "D"),
    ]

    for r_i, (fkey, ftitle) in enumerate(row_specs):
        mblock = tc["methods"][fkey]
        for c_i, stitle in enumerate(sub_titles):
            ax = axes[r_i, c_i]
            ax.axhline(CLINICAL_THRESHOLD, color="#dc2626", linestyle="--", linewidth=1.4, label="Umbral 2,0 pts" if (r_i == 0 and c_i == 0) else None)
            for mkey, mlbl, col, ls, mk in method_styles:
                ys = np.array(mblock[mkey]["mae_by_subscale"])[:, c_i]
                ax.plot(counts, ys, linestyle=ls, marker=mk, markersize=4.5, linewidth=2.0, color=col, label=mlbl if (r_i == 0 and c_i == 0) else None)
            # Banda ±1 sd de las 5 semillas del Transformer
            sm = np.array(mblock["transformer_f1_media_semillas"]["mae_by_subscale"])[:, c_i]
            sd = np.array(mblock["transformer_f1_media_semillas"]["mae_sd_by_subscale"])[:, c_i]
            ax.fill_between(counts, sm - sd, sm + sd, color="#2563eb", alpha=0.14)

            # Anotar cruce interpolado de 2 pts para Prorrateo vs Transformer
            x_pro = mblock["prorrateo_subescala"]["crossing_2pts_interp"][SUBSCALE_NAMES[c_i]]
            x_tf = mblock["transformer_f1_comite"]["crossing_2pts_interp"][SUBSCALE_NAMES[c_i]]
            if x_pro and x_tf:
                ax.text(
                    0.04, 0.92,
                    f"Cruce 2 pts:\nProrrateo ≈ {x_pro:.1f} ítems\nTransformer ≈ {x_tf:.1f} ítems (+{x_tf - x_pro:.1f})",
                    transform=ax.transAxes, va="top", fontsize=8.3,
                    bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#cbd5e1", alpha=0.92),
                )

            ax.set_title(f"{ftitle} — {stitle}" if r_i == 0 else f"{ftitle} — {stitle}", fontsize=10.2)
            if r_i == 1:
                ax.set_xlabel("Preguntas ocultas (de 42)")
            if c_i == 0:
                ax.set_ylabel("MAE del puntaje (0–42)")
            ax.set_xticks(counts)
            ax.set_ylim(0, 7.2)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=True, bbox_to_anchor=(0.5, 0.995), fontsize=9.5)
    fig.suptitle(f"Curva de tolerancia: cuántas preguntas pueden faltar antes de superar 2 puntos de MAE ({split_lbl})", fontsize=12.5, fontweight="bold", y=1.035)
    fig.tight_layout(rect=[0, 0, 1, 0.955])
    p29 = fig_dir / "29_curva_tolerancia_2pts.png"
    fig.savefig(p29, dpi=180, bbox_inches="tight")
    plt.close(fig)
    saved.append(p29)

    # ------------------------------------------------------------------
    # FIGURA 30: Bootstrap pareado (IC 95 %) + Holm-Bonferroni por escenario
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.8), sharey=True)
    y_pos = np.arange(len(MASK_SCENARIOS))

    for ax, comp_key, ttl, col in [
        (ax1, "transformer_f1_vs_prorrateo_subescala", "A. Transformer (comité) − Prorrateo subescala", "#2563eb"),
        (ax2, "transformer_f1_vs_prorrateo_global", "B. Transformer (comité) − Prorrateo global", "#0f766e"),
    ]:
        comp = rep["paired_bootstrap"][comp_key]["by_scenario_mae"]
        diffs = np.array([comp[sc]["diff_obs"] for sc in MASK_SCENARIOS])
        lo = np.array([comp[sc]["ci_low"] for sc in MASK_SCENARIOS])
        hi = np.array([comp[sc]["ci_high"] for sc in MASK_SCENARIOS])
        sigs = [comp[sc]["significant_holm"] for sc in MASK_SCENARIOS]

        ax.axvline(0.0, color="#111827", linestyle="--", linewidth=1.2)
        ax.errorbar(
            diffs, y_pos,
            xerr=[diffs - lo, hi - diffs],
            fmt="o", color=col, ecolor=col, elinewidth=2.0, capsize=3.5, markersize=5.5,
        )
        for i, (d, l_i, h_i, sg) in enumerate(zip(diffs, lo, hi, sigs)):
            star = "*" if sg else "ns"
            offset = -0.18 if d > -2.5 else 0.18
            ha = "right" if d > -2.5 else "left"
            ax.text(l_i - 0.08 if ha == "right" else h_i + 0.08, i, f"{d:+.2f} ({star})", va="center", ha=ha, fontsize=8.0)

        ax.set_yticks(y_pos)
        ax.set_yticklabels(MASK_SCENARIOS, fontsize=9)
        ax.set_xlabel("Diferencia de MAE en puntos (negativo = mejora el Transformer)")
        ax.set_title(ttl)
        # Ampliar margen izquierdo para que las etiquetas quepan cómodamente
        xmin, xmax = ax.get_xlim()
        ax.set_xlim(xmin - 1.3, max(0.35, xmax + 0.35))
    ax1.invert_yaxis()

    g_sub = rep["paired_bootstrap"]["transformer_f1_vs_prorrateo_subescala"]["global_mae_30"]
    g_glb = rep["paired_bootstrap"]["transformer_f1_vs_prorrateo_global"]["global_mae_30"]
    fig.suptitle(
        f"Bootstrap pareado (1 000 réplicas, IC 95 %, Holm-Bonferroni α=0,05) en {split_lbl}\n"
        f"Global 30 celdas: {g_sub['diff_obs']:+.3f} [{g_sub['ci_low']:+.3f}, {g_sub['ci_high']:+.3f}] vs subescala · "
        f"{g_glb['diff_obs']:+.3f} [{g_glb['ci_low']:+.3f}, {g_glb['ci_high']:+.3f}] vs global",
        fontsize=11.5, fontweight="bold", y=1.02,
    )
    fig.tight_layout()
    p30 = fig_dir / "30_bootstrap_pareado_escenarios.png"
    fig.savefig(p30, dpi=180, bbox_inches="tight")
    plt.close(fig)
    saved.append(p30)

    # ------------------------------------------------------------------
    # FIGURA 31: Métricas co-primarias clínicas (cambio categoría, F1, PR-AUC)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.9))
    m_keys = ["prorrateo_subescala", "prorrateo_global", "transformer_f1_solo_dass", "transformer_f1"]
    m_lbls = ["Prorrateo\n(subesc.)", "Prorrateo\n(global)", "Transformer\nsolo-DASS", "Transformer\ncomité (5 sem.)"]
    m_cols = ["#f59e0b", "#64748b", "#60a5fa", "#2563eb"]

    metrics_panel = [
        ("cat_change_pct_30", "A. Cambio de categoría clínica (% ↓ mejor)", "% participantes que cambian banda", True),
        ("sev_macro_f1_30", "B. Macro-F1 de severidad (5 clases ↑ mejor)", "Macro-F1 (0–1)", False),
        ("hr_pr_auc_30", "C. PR-AUC riesgo clínico alto (↑ mejor)", "PR-AUC (0–1)", False),
    ]
    for ax, (mfield, ttl, ylab, is_pct) in zip(axes, metrics_panel):
        vals = [rep["models"][k]["committee_summary"][mfield] for k in m_keys]
        bars = ax.bar(m_lbls, vals, color=m_cols, width=0.58, edgecolor="white")
        ax.set_title(ttl, fontsize=10.3)
        ax.set_ylabel(ylab)
        ax.set_ylim(0, max(vals) * (1.22 if is_pct else 1.15) if is_pct else 1.08)
        for b, v in zip(bars, vals):
            txt = f"{v:.1f}%" if is_pct else f"{v:.3f}"
            ax.text(b.get_x() + b.get_width() / 2, v + (0.6 if is_pct else 0.015), txt, ha="center", fontsize=8.8, fontweight="bold")

    fig.suptitle(f"Métricas clínicas co-primarias (promedio en las 30 combinaciones activas, {split_lbl})", fontsize=12, fontweight="bold", y=1.02)
    fig.tight_layout()
    p31 = fig_dir / "31_metricas_clinicas_severidad.png"
    fig.savefig(p31, dpi=180, bbox_inches="tight")
    plt.close(fig)
    saved.append(p31)

    # ------------------------------------------------------------------
    # FIGURA 32: Métricas mecanísticas ítem a ítem (solo celdas ocultas)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.9))
    fam_names = list(FAMILIES.keys())
    x = np.arange(len(fam_names))
    w = 0.25
    comp_models = [
        ("prorrateo_subescala", "Prorrateo (subescala)", "#f59e0b"),
        ("prorrateo_global", "Prorrateo (global)", "#64748b"),
        ("transformer_f1", "Transformer (comité)", "#2563eb"),
    ]
    for ax, (im_key, ttl, ylab) in zip(axes, [
        ("item_mae", "A. MAE ordinal por ítem oculto (↓ mejor)", "MAE en escala 0–3"),
        ("item_macro_f1", "B. Macro-F1 por ítem oculto (↑ mejor)", "Macro-F1 (4 clases)"),
        ("item_qwk", "C. Quadratic Weighted Kappa (↑ mejor)", "QWK"),
    ]):
        for j, (mk, ml, col) in enumerate(comp_models):
            fvals = [
                float(np.mean([rep["models"][mk]["scenarios"][sc]["item_metrics"][im_key] for sc in FAMILIES[f]]))
                for f in fam_names
            ]
            bars = ax.bar(x + (j - 1) * w, fvals, width=w, label=ml if im_key == "item_mae" else None, color=col, edgecolor="white")
            for b, v in zip(bars, fvals):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.2f}", ha="center", fontsize=7.5)
        ax.set_xticks(x)
        ax.set_xticklabels(["MCAR", "Abandono", "Bloque\ncomp.", "Bloque\nmixto"], fontsize=9)
        ax.set_title(ttl, fontsize=10.3)
        ax.set_ylabel(ylab)
        ax.set_ylim(0, 1.12 if im_key == "item_mae" else 0.95)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=True, bbox_to_anchor=(0.5, 0.995))
    fig.suptitle(f"Métricas mecanísticas de reconstrucción (solo celdas ocultas, {split_lbl})", fontsize=12, fontweight="bold", y=1.04)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    p32 = fig_dir / "32_metricas_mecanisticas_qwk.png"
    fig.savefig(p32, dpi=180, bbox_inches="tight")
    plt.close(fig)
    saved.append(p32)

    # ------------------------------------------------------------------
    # FIGURA 33: Análisis por subgrupos y sesgo firmado por severidad
    # ------------------------------------------------------------------
    sg = rep["subgroups"]
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(14.4, 5.2))

    # Izquierda: Reducción porcentual y MAE por subgrupo demográfico
    sg_labels, sg_tf, sg_pro, sg_red = [], [], [], []
    for grp_name, grp_dict in [("pais", sg["pais"]), ("genero", sg["genero"]), ("edad", sg["edad"])]:
        for lbl, st in grp_dict.items():
            sg_labels.append(f"{lbl} (n={st['n']})")
            sg_tf.append(st["mae_model"])
            sg_pro.append(st["mae_prorate"])
            sg_red.append(st["reduction_pct"])

    y_sg = np.arange(len(sg_labels))
    h = 0.36
    ax_l.barh(y_sg - h / 2, sg_pro, height=h, color="#f59e0b", label="Prorrateo (subescala)")
    ax_l.barh(y_sg + h / 2, sg_tf, height=h, color="#2563eb", label="Transformer (comité)")
    ax_l.set_yticks(y_sg)
    ax_l.set_yticklabels(sg_labels, fontsize=8.6)
    ax_l.invert_yaxis()
    ax_l.set_xlabel("MAE medio (30 celdas activas)")
    ax_l.set_title("A. Desempeño consistente por país, género y edad")
    ax_l.set_xlim(0, max(sg_pro) * 1.30)
    for i, (m_v, p_v, r_v) in enumerate(zip(sg_tf, sg_pro, sg_red)):
        ax_l.text(p_v + 0.06, i, f"−{r_v:.1f}%", va="center", fontsize=8.2, fontweight="bold", color="#0f766e")
    ax_l.legend(frameon=True, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2)

    # Derecha: Sesgo firmado (predicho - real) por severidad real
    sev_x = np.arange(len(SEVERITY_LABELS))
    b_par = [sg["sesgo_por_severidad_parcial"][lbl]["bias_signed"] for lbl in SEVERITY_LABELS]
    b_blk = [sg["sesgo_por_severidad_bloque_completo"][lbl]["bias_signed"] for lbl in SEVERITY_LABELS]
    ax_r.axhline(0.0, color="#111827", linestyle="--", linewidth=1.1)
    b1 = ax_r.bar(sev_x - 0.19, b_par, width=0.36, color="#2563eb", label="Omisión parcial (9 escenarios)")
    b2 = ax_r.bar(sev_x + 0.19, b_blk, width=0.36, color="#dc2626", label="Subescala completa (3 escenarios)")
    ax_r.set_xticks(sev_x)
    ax_r.set_xticklabels(["Normal", "Mild", "Moderate", "Severe", "Extremely\nSevere"], fontsize=9)
    ax_r.set_ylabel("Sesgo medio firmado: estimado − real (puntos)")
    ax_r.set_title("B. Sesgo hacia el centro de la escala por severidad real")
    ax_r.set_ylim(min(b_blk) - 1.2, max(b_blk) + 1.5)
    for bars in (b1, b2):
        for b in bars:
            v = b.get_height()
            va = "bottom" if v >= 0 else "top"
            ax_r.text(b.get_x() + b.get_width() / 2, v + (0.14 if v >= 0 else -0.14), f"{v:+.1f}", ha="center", va=va, fontsize=8.2)
    ax_r.legend(frameon=True)

    fig.suptitle(f"Equidad por subgrupos y límite clínico de compresión hacia el centro ({split_lbl})", fontsize=12, fontweight="bold", y=1.02)
    fig.tight_layout()
    p33 = fig_dir / "33_subgrupos_y_sesgo_clinico.png"
    fig.savefig(p33, dpi=180, bbox_inches="tight")
    plt.close(fig)
    saved.append(p33)

    # ------------------------------------------------------------------
    # FIGURA 34: Análisis de atención promediado sobre 5 semillas
    # ------------------------------------------------------------------
    if attn_npz is not None and rep.get("attention") is not None:
        order_idx = DEP_IDX + ANX_IDX + STR_IDX
        l1 = attn_npz["mcar_40__layers_mean"][0][np.ix_(order_idx, order_idx)]
        l3 = attn_npz["mcar_40__layers_mean"][-1][np.ix_(order_idx, order_idx)]
        a_mcar = rep["attention"]["scenarios"]["mcar_40"]

        fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.9), gridspec_kw={"width_ratios": [1.0, 1.0, 1.15]})

        for ax, mat, ttl in [
            (axes[0], l1, "A. Atención Capa 1 (42×42, 5 semillas)"),
            (axes[1], l3, "B. Atención Capa 3 (42×42, 5 semillas)"),
        ]:
            im = ax.imshow(mat, cmap="magma", aspect="equal", vmin=0.0, vmax=float(np.quantile(l1, 0.99)))
            for pos in [13.5, 27.5]:
                ax.axhline(pos, color="cyan", linewidth=1.1, linestyle="--")
                ax.axvline(pos, color="cyan", linewidth=1.1, linestyle="--")
            ax.set_xticks([6.5, 20.5, 34.5])
            ax.set_xticklabels(["Dep", "Anx", "Str"], fontsize=9)
            ax.set_yticks([6.5, 20.5, 34.5])
            ax.set_yticklabels(["Dep", "Anx", "Str"], fontsize=9)
            ax.set_title(ttl, fontsize=10.3)
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

        # Panel C: razón intra/entre subescalas por capa (media ± sd 5 semillas) + atención a observados vs ocultos
        layers = [ls["layer"] for ls in a_mcar["layers"]]
        lx = np.arange(len(layers))
        w3 = 0.24
        for j, (sn, col) in enumerate([("Depresión", "#2563eb"), ("Ansiedad", "#7c3aed"), ("Estrés", "#dc2626")]):
            means = [ls["intra_vs_cross_ratio"][sn]["mean"] for ls in a_mcar["layers"]]
            sds = [ls["intra_vs_cross_ratio"][sn]["sd"] for ls in a_mcar["layers"]]
            axes[2].bar(lx + (j - 1) * w3, means, yerr=sds, capsize=3, width=w3, color=col, label=sn, edgecolor="white")
        axes[2].axhline(1.0, color="#111827", linestyle="--", linewidth=1.0, label="Sin preferencia (1,0×)")
        axes[2].set_xticks(lx)
        axes[2].set_xticklabels([f"Capa {l}" for l in layers])
        axes[2].set_ylabel("Razón peso intra-subescala / entre-subescalas")
        axes[2].set_title("C. Concentración por capa (5 semillas, mcar_40)")
        axes[2].legend(frameon=True, fontsize=8.2)

        fig.suptitle(
            f"Mapas de atención promedio en 5 semillas ({split_lbl}, mcar_40) — "
            "Advertencia: mayor peso de atención no implica causalidad clínica",
            fontsize=11.5, fontweight="bold", y=1.03,
        )
        fig.tight_layout()
        p34 = fig_dir / "34_atencion_5semillas_capas.png"
        fig.savefig(p34, dpi=180, bbox_inches="tight")
        plt.close(fig)
        saved.append(p34)

    return saved


if __name__ == "__main__":
    paths = generate_eval_figures(split="val")
    print(f"Generadas {len(paths)} figuras de Integrante 5 en {FIGURES_DIR}:")
    for p in paths:
        print(" -", p.name)
