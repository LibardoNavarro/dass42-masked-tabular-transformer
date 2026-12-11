"""Pruebas automáticas de verificación para el entregable de Integrante 5 (cierre final).

Verifica:
  1. Bloqueo estricto de `test` por defecto (`allow_test=False` lanza PermissionError).
  2. Exclusión exacta de las 6 celdas triviales de `block_*_100` (30 celdas activas).
  3. Determinismo, signo e intervalos del bootstrap pareado.
  4. Corrección de Holm-Bonferroni (cotas y significancia).
  5. Consistencia con `classify_predicted_scores` y métricas mecanísticas (QWK/Macro-F1).
  6. Existencia y validez de `val_summary.json`, `test_summary.json`, `attention_test.npz` y figuras 31–36.
  7. Integración completa de los 12 modelos (Partes 1, 2, 3 y 4: Prorrateo, clásicos, MLP y Transformer F1/F2) en 30 celdas y curva densa.
  8. Invariantes numéricos de `val_summary.json` y `test_summary.json` + atención (59×59).
  9. Huellas SHA-256 de `data/processed/` intactas.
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
    print("=== VERIFICACIÓN INTEGRANTE 5 (CIERRE FINAL) ===")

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
    print(f"[OK] 2. Agregación exacta sobre las 30 combinaciones activas (Prorrateo val MAE-30={agg['mae_30']:.3f}).")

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

    # 6. Artefactos guardados en `runs/eval/` y figuras 31–36
    val_path = EVAL_DIR / "val_summary.json"
    test_path = EVAL_DIR / "test_summary.json"
    attn_test_path = EVAL_DIR / "attention_test.npz"
    for p in (val_path, test_path, attn_test_path):
        assert p.exists() and p.stat().st_size > 0, f"Falta artefacto {p}"
    for fn in [
        "31_curva_tolerancia_2pts.png",
        "32_bootstrap_pareado_escenarios.png",
        "33_metricas_clinicas_severidad.png",
        "34_metricas_mecanisticas_qwk.png",
        "35_subgrupos_y_sesgo_clinico.png",
        "36_atencion_5semillas_capas.png",
    ]:
        p = FIGURES_DIR / fn
        assert p.exists() and p.stat().st_size > 0, f"Falta figura {fn}"
    print("[OK] 6. Artefactos (`val_summary.json`, `test_summary.json`, `attention_test.npz`) y figuras 31–36 existen.")

    # 7. Integración completa de los 12 modelos en `val` y `test`
    expected_models = [
        "moda", "mediana", "prorrateo_subescala", "prorrateo_global",
        "knn", "mice", "ridge", "lightgbm", "mlp_mascara",
        "transformer_f1_solo_dass", "transformer_f1", "transformer_f2",
    ]
    reports = {}
    for sp, path in [("val", val_path), ("test", test_path)]:
        rep = json.loads(path.read_text(encoding="utf-8"))
        assert rep["split"] == sp
        for mk in expected_models:
            assert mk in rep["models"], f"Falta modelo {mk} en {sp}_summary.json"
            assert rep["models"][mk]["committee_summary"]["n_active_cells"] == 30
        for fam in ("mcar", "dropout"):
            for cm in ("prorrateo_subescala", "lightgbm", "mlp_mascara_comite", "transformer_f1_comite", "transformer_f2_comite"):
                assert cm in rep["tolerance_curve"]["methods"][fam], f"Falta {cm} en curva {fam} ({sp})"
        reports[sp] = rep
    print("[OK] 7. Los 12 modelos (Partes 1–4) integrados en 30 celdas y curva densa en `val` y `test`.")

    # 8. Invariantes numéricos de `test_summary.json` y mapas de atención
    rt = reports["test"]
    tf2 = rt["models"]["transformer_f2"]["committee_summary"]["mae_30"]
    tf1 = rt["models"]["transformer_f1"]["committee_summary"]["mae_30"]
    mlp = rt["models"]["mlp_mascara"]["committee_summary"]["mae_30"]
    lgb = rt["models"]["lightgbm"]["committee_summary"]["mae_30"]
    pro = rt["models"]["prorrateo_subescala"]["committee_summary"]["mae_30"]
    assert tf2 < pro and tf1 < pro and mlp < pro and lgb < pro
    assert rt["paired_bootstrap"]["transformer_f2_vs_prorrateo_subescala"]["global_mae_30"]["excludes_0"]
    assert rt["paired_bootstrap"]["transformer_f2_vs_lightgbm"]["global_mae_30"]["excludes_0"]
    with np.load(attn_test_path) as az:
        l_mean = az["mcar_40__layers_mean"]
        assert l_mean.shape == (3, 59, 59)
        assert np.allclose(l_mean.sum(axis=-1), 1.0, atol=1e-4)
    print(
        f"[OK] 8. Invariantes de cierre en `test` y atención (59×59) verificados "
        f"(TF2={tf2:.3f}, TF1={tf1:.3f}, MLP={mlp:.3f}, LGBM={lgb:.3f}, Pro={pro:.3f})."
    )

    # 9. Huellas SHA-256 intactas
    with open(PROJECT_ROOT / "runs/pretrain/d64_L3_H4_aux1_pos0_blk0_ord0_seed42/config.json", encoding="utf-8") as f:
        saved_fp = json.load(f)["data_sha256"]
    assert data_fingerprint() == saved_fp, "Las huellas de `data/processed/` cambiaron!"
    print("[OK] 9. Huellas SHA-256 de `data/processed/` 100% intactas.")

    print("\n>>> TODAS LAS PRUEBAS DE INTEGRANTE 5 PASARON CON ÉXITO <<<")


if __name__ == "__main__":
    main()
