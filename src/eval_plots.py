"""Figuras de evaluación estadística, curva de tolerancia y atención (Integrante 5).

Lee exclusivamente los resultados guardados en `runs/eval/` (por defecto `val`)
y genera las figuras 31 a 36 en `figures/` (180 DPI), listas para el cuaderno 05
y la exposición. No entrena ni carga `test`.

Numeración coordinada con el equipo:
  - 01–06: Integrante 1 (datos, EDA y máscaras)
  - 07–28: Integrante 3 (preentrenamiento Tabular Transformer)
  - 29–30: Integrante 2 (líneas base clásicas)
  - 31–36: Integrante 5 (evaluación unificada, rigor estadístico y atención)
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
    # FIGURA 31: Curva densa de tolerancia frente al umbral de 2 puntos
    # ------------------------------------------------------------------
    tc = rep["tolerance_curve"]
    counts = np.array(tc["counts"])
    fig, axes = plt.subplots(2, 3, figsize=(15.0, 8.2), sharex=True, sharey=True)
    sub_titles = ["Depresión", "Ansiedad", "Estrés"]
    row_specs = [
        ("mcar", "Omisión aleatoria (MCAR)"),
        ("dropout", "Abandono temprano real (Q#I)"),
    ]
    method_styles = [
        ("prorrateo_subescala", "Prorrateo (subescala)", "#f59e0b", "--", "o", 1.9),
        ("mice", "MICE (Parte 2)", "#10b981", ":", "^", 1.7),
        ("ridge", "MICE + Ridge (Parte 2)", "#8b5cf6", "-.", "s", 1.7),
        ("lightgbm", "MICE + LightGBM (Parte 2)", "#ea580c", "-", "v", 1.9),
        ("transformer_f1_comite", "Transformer Fase 1 (comité 5 sem.)", "#2563eb", "-", "D", 2.3),
    ]

    for r_i, (fkey, ftitle) in enumerate(row_specs):
        mblock = tc["methods"][fkey]
        for c_i, stitle in enumerate(sub_titles):
            ax = axes[r_i, c_i]
            ax.axhline(
                CLINICAL_THRESHOLD, color="#dc2626", linestyle="--", linewidth=1.4,
                label="Umbral 2,0 pts" if (r_i == 0 and c_i == 0) else None,
            )
            for mkey, mlbl, col, ls, mk, lw in method_styles:
                if mkey not in mblock:
                    continue
                ys = np.array(mblock[mkey]["mae_by_subscale"])[:, c_i]
                ax.plot(
                    counts, ys, linestyle=ls, marker=mk, markersize=4.3, linewidth=lw,
                    color=col, label=mlbl if (r_i == 0 and c_i == 0) else None,
                )
            # Banda ±1 sd de las 5 semillas del Transformer
            sm = np.array(mblock["transformer_f1_media_semillas"]["mae_by_subscale"])[:, c_i]
            sd = np.array(mblock["transformer_f1_media_semillas"]["mae_sd_by_subscale"])[:, c_i]
            ax.fill_between(counts, sm - sd, sm + sd, color="#2563eb", alpha=0.14)

            # Anotar cruce interpolado de 2 pts para Prorrateo, LightGBM y Transformer
            x_pro = mblock["prorrateo_subescala"]["crossing_2pts_interp"][SUBSCALE_NAMES[c_i]]
            x_lgb = mblock["lightgbm"]["crossing_2pts_interp"][SUBSCALE_NAMES[c_i]] if "lightgbm" in mblock else None
            x_tf = mblock["transformer_f1_comite"]["crossing_2pts_interp"][SUBSCALE_NAMES[c_i]]
            lines = ["Cruce 2,0 pts:"]
            if x_pro is not None:
                lines.append(f"Prorrateo ≈ {x_pro:.1f}")
            if x_lgb is not None:
                lines.append(f"LightGBM ≈ {x_lgb:.1f}")
            if x_tf is not None:
                lines.append(f"Transformer ≈ {x_tf:.1f}")
            ax.text(
                0.04, 0.94, "\n".join(lines),
                transform=ax.transAxes, va="top", fontsize=8.1,
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#cbd5e1", alpha=0.93),
            )

            ax.set_title(f"{ftitle} — {stitle}", fontsize=10.3)
            if r_i == 1:
                ax.set_xlabel("Preguntas ocultas (de 42)")
            if c_i == 0:
                ax.set_ylabel("MAE del puntaje (0–42)")
            ax.set_xticks(counts)
            ax.set_ylim(0, 7.2)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=True, bbox_to_anchor=(0.5, 0.995), fontsize=9.3)
    fig.suptitle(
        f"Curva de tolerancia al umbral de 2 puntos: clásicos (Parte 2) vs Transformer Fase 1 ({split_lbl})",
        fontsize=12.4, fontweight="bold", y=1.035,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.925])
    p31 = fig_dir / "31_curva_tolerancia_2pts.png"
    fig.savefig(p31, dpi=180, bbox_inches="tight")
    plt.close(fig)
    saved.append(p31)

    # ------------------------------------------------------------------
    # FIGURA 32: Bootstrap pareado (IC 95 %) + Holm-Bonferroni por escenario
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.6, 6.0), sharey=True)
    y_pos = np.arange(len(MASK_SCENARIOS))
    panel_specs = [
        (ax1, "transformer_f1_vs_prorrateo_subescala", "A. Transformer (comité) − Prorrateo subescala", "#2563eb"),
        (ax2, "transformer_f1_vs_lightgbm", "B. Transformer (comité) − MICE + LightGBM (Parte 2)", "#0f766e"),
    ]

    for ax, comp_key, ttl, col in panel_specs:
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

        xmin_raw = float(min(lo.min(), 0.0))
        xmax_raw = float(max(hi.max(), 0.0))
        span = max(xmax_raw - xmin_raw, 0.20)
        mid = 0.5 * (xmin_raw + xmax_raw)
        pad_txt = 0.03 * span

        for i, (d, l_i, h_i, sg) in enumerate(zip(diffs, lo, hi, sigs)):
            star = "*" if sg else "ns"
            if d >= mid:
                ha = "right"
                xpos = l_i - pad_txt
            else:
                ha = "left"
                xpos = h_i + pad_txt
            fmt_txt = f"{d:+.3f} ({star})" if span < 1.2 else f"{d:+.2f} ({star})"
            ax.text(xpos, i, fmt_txt, va="center", ha=ha, fontsize=8.0)

        ax.set_yticks(y_pos)
        ax.set_yticklabels(MASK_SCENARIOS, fontsize=9)
        ax.set_xlabel("Diferencia de MAE en puntos (negativo = mejora el Transformer)")
        ax.set_title(ttl)
        ax.set_xlim(xmin_raw - 0.30 * span, xmax_raw + 0.30 * span)

    ax1.invert_yaxis()

    g_sub = rep["paired_bootstrap"]["transformer_f1_vs_prorrateo_subescala"]["global_mae_30"]
    g_lgb = rep["paired_bootstrap"]["transformer_f1_vs_lightgbm"]["global_mae_30"]
    fig.suptitle(
        f"Bootstrap pareado (1 000 réplicas, IC 95 %, Holm-Bonferroni α=0,05) en {split_lbl}\n"
        f"Global 30 celdas: {g_sub['diff_obs']:+.3f} [{g_sub['ci_low']:+.3f}, {g_sub['ci_high']:+.3f}] vs Prorrateo · "
        f"{g_lgb['diff_obs']:+.3f} [{g_lgb['ci_low']:+.3f}, {g_lgb['ci_high']:+.3f}] vs LightGBM",
        fontsize=11.4, fontweight="bold", y=1.02,
    )
    fig.tight_layout()
    p32 = fig_dir / "32_bootstrap_pareado_escenarios.png"
    fig.savefig(p32, dpi=180, bbox_inches="tight")
    plt.close(fig)
    saved.append(p32)

    # ------------------------------------------------------------------
    # FIGURA 33: Métricas co-primarias clínicas (todos los modelos competitivos)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(15.4, 5.4), sharey=True)
    m_specs = [
        ("prorrateo_subescala", "Prorrateo (subescala)", "#f59e0b"),
        ("prorrateo_global", "Prorrateo (global)", "#64748b"),
        ("knn", "KNN k=30 (Parte 2)", "#14b8a6"),
        ("mice", "MICE (Parte 2)", "#10b981"),
        ("ridge", "MICE + Ridge (Parte 2)", "#8b5cf6"),
        ("lightgbm", "MICE + LightGBM (Parte 2)", "#ea580c"),
        ("transformer_f1_solo_dass", "Transformer solo-DASS", "#60a5fa"),
        ("transformer_f1", "Transformer comité (5 sem.)", "#2563eb"),
    ]
    m_specs = [ms for ms in m_specs if ms[0] in rep["models"]]
    m_keys = [ms[0] for ms in m_specs]
    m_lbls = [ms[1] for ms in m_specs]
    m_cols = [ms[2] for ms in m_specs]
    y_m = np.arange(len(m_keys))

    metrics_panel = [
        ("cat_change_pct_30", "A. Cambio de categoría clínica (% ↓ mejor)", "% que cambia banda", True),
        ("sev_macro_f1_30", "B. Macro-F1 de severidad (5 clases ↑ mejor)", "Macro-F1 (0–1)", False),
        ("hr_pr_auc_30", "C. PR-AUC riesgo clínico alto (↑ mejor)", "PR-AUC (0–1)", False),
    ]
    for idx_p, (ax, (mfield, ttl, xlab, is_pct)) in enumerate(zip(axes, metrics_panel)):
        vals = [rep["models"][k]["committee_summary"][mfield] for k in m_keys]
        bars = ax.barh(y_m, vals, color=m_cols, height=0.62, edgecolor="white")
        ax.set_title(ttl, fontsize=10.2)
        ax.set_xlabel(xlab)
        if idx_p == 0:
            ax.set_yticks(y_m)
            ax.set_yticklabels(m_lbls, fontsize=9.2)
        if is_pct:
            ax.set_xlim(0, max(vals) * 1.24)
        elif mfield == "hr_pr_auc_30":
            ax.set_xlim(0.84, 1.015)
        else:
            ax.set_xlim(0.50, 0.76)

        xmin, xmax = ax.get_xlim()
        pad = 0.015 * (xmax - xmin)
        for b, v in zip(bars, vals):
            txt = f"{v:.1f}%" if is_pct else f"{v:.3f}"
            ax.text(v + pad, b.get_y() + b.get_height() / 2, txt, va="center", ha="left", fontsize=8.6, fontweight="bold")
    axes[0].invert_yaxis()

    fig.suptitle(
        f"Métricas clínicas co-primarias en las 30 combinaciones activas ({split_lbl}; Moda y Mediana en tabla)",
        fontsize=11.8, fontweight="bold", y=1.02,
    )
    fig.tight_layout()
    p33 = fig_dir / "33_metricas_clinicas_severidad.png"
    fig.savefig(p33, dpi=180, bbox_inches="tight")
    plt.close(fig)
    saved.append(p33)

    # ------------------------------------------------------------------
    # FIGURA 34: Métricas mecanísticas ítem a ítem (solo celdas ocultas)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 5.2))
    fam_names = list(FAMILIES.keys())
    x = np.arange(len(fam_names))
    comp_models = [
        ("prorrateo_subescala", "Prorrateo (subescala)", "#f59e0b"),
        ("mice", "MICE (Parte 2)", "#10b981"),
        ("ridge", "MICE + Ridge (Parte 2)", "#8b5cf6"),
        ("lightgbm", "MICE + LightGBM (Parte 2)", "#ea580c"),
        ("transformer_f1", "Transformer (comité)", "#2563eb"),
    ]
    comp_models = [cm for cm in comp_models if cm[0] in rep["models"]]
    n_cm = len(comp_models)
    w = 0.78 / n_cm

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
            offs = (j - (n_cm - 1) / 2.0) * w
            bars = ax.bar(x + offs, fvals, width=w * 0.94, label=ml if im_key == "item_mae" else None, color=col, edgecolor="white")
            for b, v in zip(bars, fvals):
                ax.text(
                    b.get_x() + b.get_width() / 2, v + 0.014, f"{v:.2f}",
                    ha="center", va="bottom", fontsize=6.8, rotation=90,
                )
        ax.set_xticks(x)
        ax.set_xticklabels(["MCAR", "Abandono", "Bloque\ncomp.", "Bloque\nmixto"], fontsize=9)
        ax.set_title(ttl, fontsize=10.3)
        ax.set_ylabel(ylab)
        ax.set_ylim(0, 1.18 if im_key == "item_mae" else 0.90)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, frameon=True, bbox_to_anchor=(0.5, 0.995), fontsize=9.0)
    fig.suptitle(f"Métricas mecanísticas de reconstrucción por familia (solo celdas ocultas, {split_lbl})", fontsize=12, fontweight="bold", y=1.04)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    p34 = fig_dir / "34_metricas_mecanisticas_qwk.png"
    fig.savefig(p34, dpi=180, bbox_inches="tight")
    plt.close(fig)
    saved.append(p34)

    # ------------------------------------------------------------------
    # FIGURA 35: Análisis por subgrupos y sesgo firmado por severidad
    # ------------------------------------------------------------------
    sg = rep["subgroups"]
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(15.8, 5.7), gridspec_kw={"width_ratios": [1.0, 1.08]})

    # Izquierda: MAE por subgrupo demográfico (Prorrateo, LightGBM y Transformer)
    sg_labels, sg_tf, sg_lgb, sg_pro = [], [], [], []
    has_lgb = False
    for grp_name, grp_dict in [("pais", sg["pais"]), ("genero", sg["genero"]), ("edad", sg["edad"])]:
        for lbl, st in grp_dict.items():
            sg_labels.append(f"{lbl} (n={st['n']})")
            sg_tf.append(st["mae_model"])
            sg_pro.append(st["mae_prorate"])
            if "mae_lightgbm" in st:
                has_lgb = True
                sg_lgb.append(st["mae_lightgbm"])

    y_sg = np.arange(len(sg_labels))
    if has_lgb:
        h = 0.26
        ax_l.barh(y_sg - h, sg_pro, height=h, color="#f59e0b", label="Prorrateo (subescala)")
        ax_l.barh(y_sg, sg_lgb, height=h, color="#ea580c", label="MICE + LightGBM (Parte 2)")
        ax_l.barh(y_sg + h, sg_tf, height=h, color="#2563eb", label="Transformer (comité)")
        for i, (m_v, c_v, p_v) in enumerate(zip(sg_tf, sg_lgb, sg_pro)):
            diff_c = m_v - c_v
            ax_l.text(p_v + 0.06, i, f"{diff_c:+.2f} vs LGBM", va="center", fontsize=7.9, fontweight="bold", color="#0f766e")
    else:
        h = 0.36
        ax_l.barh(y_sg - h / 2, sg_pro, height=h, color="#f59e0b", label="Prorrateo (subescala)")
        ax_l.barh(y_sg + h / 2, sg_tf, height=h, color="#2563eb", label="Transformer (comité)")

    ax_l.set_yticks(y_sg)
    ax_l.set_yticklabels(sg_labels, fontsize=8.6)
    ax_l.invert_yaxis()
    ax_l.set_xlabel("MAE medio (30 celdas activas)")
    ax_l.set_title("A. Desempeño consistente por país, género y edad")
    ax_l.set_xlim(0, max(sg_pro) * 1.38)
    ax_l.legend(frameon=True, loc="upper center", bbox_to_anchor=(0.48, -0.14), ncol=3 if has_lgb else 2, fontsize=8.6)

    # Derecha: Sesgo firmado (predicho - real) por severidad real (Transformer vs LightGBM)
    sev_x = np.arange(len(SEVERITY_LABELS))
    b_par_tf = [sg["sesgo_por_severidad_parcial"][lbl]["bias_signed"] for lbl in SEVERITY_LABELS]
    b_blk_tf = [sg["sesgo_por_severidad_bloque_completo"][lbl]["bias_signed"] for lbl in SEVERITY_LABELS]
    ax_r.axhline(0.0, color="#111827", linestyle="--", linewidth=1.1)

    if "sesgo_por_severidad_parcial_lightgbm" in sg:
        b_par_lg = [sg["sesgo_por_severidad_parcial_lightgbm"][lbl]["bias_signed"] for lbl in SEVERITY_LABELS]
        b_blk_lg = [sg["sesgo_por_severidad_bloque_completo_lightgbm"][lbl]["bias_signed"] for lbl in SEVERITY_LABELS]
        bw = 0.20
        bars_all = [
            ax_r.bar(sev_x - 1.5 * bw, b_par_lg, width=bw, color="#fdba74", label="LightGBM (parcial)"),
            ax_r.bar(sev_x - 0.5 * bw, b_par_tf, width=bw, color="#2563eb", label="Transformer (parcial)"),
            ax_r.bar(sev_x + 0.5 * bw, b_blk_lg, width=bw, color="#ea580c", label="LightGBM (sin subesc.)"),
            ax_r.bar(sev_x + 1.5 * bw, b_blk_tf, width=bw, color="#dc2626", label="Transformer (sin subesc.)"),
        ]
        y_min = min(min(b_blk_tf), min(b_blk_lg)) - 1.2
        y_max = max(max(b_blk_tf), max(b_blk_lg)) + 1.6
    else:
        bw = 0.36
        bars_all = [
            ax_r.bar(sev_x - bw / 2, b_par_tf, width=bw, color="#2563eb", label="Transformer (parcial)"),
            ax_r.bar(sev_x + bw / 2, b_blk_tf, width=bw, color="#dc2626", label="Transformer (sin subesc.)"),
        ]
        y_min = min(b_blk_tf) - 1.2
        y_max = max(b_blk_tf) + 1.5

    for bars in bars_all:
        for b in bars:
            v = b.get_height()
            va = "bottom" if v >= 0 else "top"
            ax_r.text(
                b.get_x() + b.get_width() / 2, v + (0.14 if v >= 0 else -0.14),
                f"{v:+.1f}", ha="center", va=va, fontsize=6.6,
            )

    ax_r.set_xticks(sev_x)
    ax_r.set_xticklabels(["Normal", "Mild", "Moderate", "Severe", "Extremely\nSevere"], fontsize=9)
    ax_r.set_ylabel("Sesgo medio firmado: estimado − real (puntos)")
    ax_r.set_title("B. Compresión hacia el centro compartida por LightGBM y Transformer")
    ax_r.set_ylim(y_min, y_max)
    ax_r.legend(frameon=True, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, fontsize=8.6)

    fig.suptitle(f"Equidad por subgrupos y límite clínico de compresión hacia el centro ({split_lbl})", fontsize=12, fontweight="bold", y=1.02)
    fig.tight_layout()
    p35 = fig_dir / "35_subgrupos_y_sesgo_clinico.png"
    fig.savefig(p35, dpi=180, bbox_inches="tight")
    plt.close(fig)
    saved.append(p35)

    # ------------------------------------------------------------------
    # FIGURA 36: Análisis de atención promediado sobre 5 semillas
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
        p36 = fig_dir / "36_atencion_5semillas_capas.png"
        fig.savefig(p36, dpi=180, bbox_inches="tight")
        plt.close(fig)
        saved.append(p36)

    return saved


if __name__ == "__main__":
    paths = generate_eval_figures(split="val")
    print(f"Generadas {len(paths)} figuras de Integrante 5 en {FIGURES_DIR}:")
    for p in paths:
        print(" -", p.name)
