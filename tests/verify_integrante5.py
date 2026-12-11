"""Pruebas automáticas de verificación para el entregable de Integrante 5.

Verifica:
  1. Bloqueo estricto de `test` por defecto (`allow_test=False` lanza PermissionError).
  2. Exclusión exacta de las 6 celdas triviales de `block_*_100` (30 celdas activas).
  3. Determinismo, signo e intervalos del bootstrap pareado.
  4. Corrección de Holm-Bonferroni (cotas y significancia).
  5. Consistencia con `classify_predicted_scores` y métricas mecanísticas (QWK/Macro-F1).
  6. Existencia y validez de `runs/eval/val_summary.json`, `attention_val.npz` y figuras 29–34.
  7. Invariantes numéricos en `val` (ningún dato de `test`, comité <= media de semillas).
  8. Huellas SHA-256 de `data/processed/` intactas.
"""

import json
import sys
from pathlib import Path
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.constants import FIGURES_DIR, SEED
from src.data_pipeline import classify_predicted_scores, load_processed_splits, prorate_subscale_scores
from src.evaluate import (
    EVAL_DIR,
    _aggregate_30_cells,
    assert_split_allowed,
    compute_scenario_metrics,
    holm_bonferroni,
    paired_bootstrap_diff,
    run_full_evaluation,
)
from src.masking import MASK_SCENARIOS, load_eval_masks
from src.runs import data_fingerprint


def main():
    print("=== VERIFICACIÓN INTEGRANTE 5 ===")

    # 1. Bloqueo estricto de `test`
    blocked = False
    try:
        assert_split_allowed("test", allow_test=False)
    except PermissionError:
        blocked = True
    assert blocked, "assert_split_allowed no bloqueó test!"

    blocked_run = False
    try:
        run_full_evaluation(split="test", allow_test=False)
    except PermissionError:
        blocked_run = True
    assert blocked_run, "run_full_evaluation no bloqueó test!"
    print("[OK] 1. Evaluación sobre `test` bloqueada por defecto (exige allow_test=True).")

    # 2. Exclusión exacta de las 6 celdas triviales (30 celdas activas)
    tr = load_processed_splits("train")
    va = load_processed_splits("val")
    vm = load_eval_masks("val")
    tr_means = tr["y_scores"].mean(axis=0)
    pro_scores = {sc: prorate_subscale_scores(va["qa"], vm[sc], tr_means) for sc in MASK_SCENARIOS}
    agg = _aggregate_30_cells(pro_scores, va)
    assert agg["n_active_cells"] == 30, f"Esperadas 30 celdas activas, obtenidas {agg['n_active_cells']}"
    print(f"[OK] 2. Agregación exacta sobre las 30 combinaciones activas (Prorrateo MAE-30={agg['mae_30']:.3f}).")

    # 3. Bootstrap pareado determinista y con propiedades esperadas
    rng = np.random.default_rng(SEED)
    a = rng.normal(2.0, 0.5, size=500)
    b = a + 0.4 + rng.normal(0.0, 0.1, size=500)
    r1 = paired_bootstrap_diff(a, b, n_resamples=500, seed=SEED)
    r2 = paired_bootstrap_diff(a, b, n_resamples=500, seed=SEED)
    assert r1 == r2, "Bootstrap pareado no determinista!"
    assert r1["diff_obs"] < 0 and r1["ci_high"] < 0 and r1["excludes_0"], f"Bootstrap falló en mejora clara: {r1}"
    r_eq = paired_bootstrap_diff(a, a, n_resamples=200, seed=SEED)
    assert r_eq["diff_obs"] == 0.0 and not r_eq["excludes_0"]
    print(f"[OK] 3. Bootstrap pareado determinista verificado (diff={r1['diff_obs']:+.3f}, IC=[{r1['ci_low']:+.3f}, {r1['ci_high']:+.3f}]).")

    # 4. Holm-Bonferroni
    p_adj, sig = holm_bonferroni([0.001, 0.02, 0.04, 0.20], alpha=0.05)
    assert np.allclose(p_adj, [0.004, 0.06, 0.08, 0.20]), f"Holm-Bonferroni inesperado: {p_adj}"
    assert sig == [True, False, False, False], f"Significancia Holm inesperada: {sig}"
    print("[OK] 4. Corrección por comparaciones múltiples (Holm-Bonferroni) verificada.")

    # 5. Métricas mecanísticas (oráculo perfecto -> MAE=0, F1=1, QWK=1) y regla única de severidad
    m40 = vm["mcar_40"]
    oracle = compute_scenario_metrics(va["y_scores"].astype(float), va["qa"].astype(float), va, m40, "mcar_40")
    assert oracle["aggregate"]["mae"] == 0.0
    assert oracle["aggregate"]["cat_change_pct"] == 0.0
    assert oracle["item_metrics"]["item_mae"] == 0.0
    assert abs(oracle["item_metrics"]["item_macro_f1"] - 1.0) < 1e-9
    assert abs(oracle["item_metrics"]["item_qwk"] - 1.0) < 1e-9
    sev_p, _ = classify_predicted_scores(pro_scores["mcar_40"])
    expected_cat = float(100.0 * (sev_p != va["y_sev"]).mean())
    pro_m40 = compute_scenario_metrics(pro_scores["mcar_40"], va["qa"].astype(float), va, m40, "mcar_40")
    assert abs(pro_m40["aggregate"]["cat_change_pct"] - expected_cat) < 1e-9
    print("[OK] 5. Métricas clínicas (`classify_predicted_scores`) y mecanísticas (MAE/F1/QWK) verificadas.")

    # 6. Artefactos guardados en `runs/eval/` y figuras 29–34
    summary_path = EVAL_DIR / "val_summary.json"
    attn_path = EVAL_DIR / "attention_val.npz"
    assert summary_path.exists() and summary_path.stat().st_size > 0
    assert attn_path.exists() and attn_path.stat().st_size > 0
    for fn in [
        "29_curva_tolerancia_2pts.png",
        "30_bootstrap_pareado_escenarios.png",
        "31_metricas_clinicas_severidad.png",
        "32_metricas_mecanisticas_qwk.png",
        "33_subgrupos_y_sesgo_clinico.png",
        "34_atencion_5semillas_capas.png",
    ]:
        p = FIGURES_DIR / fn
        assert p.exists() and p.stat().st_size > 0, f"Falta figura {fn}"
    print("[OK] 6. Artefactos (`val_summary.json`, `attention_val.npz`) y figuras 29–34 existen.")

    # 7. Invariantes numéricos de `val_summary.json`
    with open(summary_path, encoding="utf-8") as f:
        rep = json.load(f)
    assert rep["split"] == "val", "El resumen de desarrollo debe ser exclusivamente de `val`!"
    tf_comm = rep["models"]["transformer_f1"]["committee_summary"]["mae_30"]
    tf_mean = rep["models"]["transformer_f1"]["seeds_summary"]["mae_30"]["mean"]
    pro_mae = rep["models"]["prorrateo_subescala"]["committee_summary"]["mae_30"]
    assert tf_comm <= tf_mean + 1e-6, "El comité de 5 semillas debería mejorar o igualar la media individual."
    assert tf_comm < pro_mae
    boot_sub = rep["paired_bootstrap"]["transformer_f1_vs_prorrateo_subescala"]
    assert boot_sub["global_mae_30"]["excludes_0"]
    n_sig = sum(1 for sc in boot_sub["by_scenario_mae"].values() if sc["significant_holm"])
    assert n_sig == 12, f"Se esperaban 12 escenarios significativos tras Holm, se obtuvieron {n_sig}"
    with np.load(attn_path) as az:
        l_mean = az["mcar_40__layers_mean"]
        assert l_mean.shape == (3, 59, 59)
        assert np.allclose(l_mean.sum(axis=-1), 1.0, atol=1e-4)
    print(f"[OK] 7. Invariantes de `val_summary.json` y mapas de atención (59×59) verificados (comité={tf_comm:.3f} vs prorrateo={pro_mae:.3f}, Holm {n_sig}/12).")

    # 8. Huellas SHA-256 intactas
    with open(PROJECT_ROOT / "runs/pretrain/d64_L3_H4_aux1_pos0_blk0_ord0_seed42/config.json", encoding="utf-8") as f:
        saved_fp = json.load(f)["data_sha256"]
    assert data_fingerprint() == saved_fp, "Las huellas de `data/processed/` cambiaron!"
    print("[OK] 8. Huellas SHA-256 de `data/processed/` 100% intactas.")

    print("\n>>> TODAS LAS PRUEBAS DE INTEGRANTE 5 PASARON CON ÉXITO <<<")


if __name__ == "__main__":
    main()
