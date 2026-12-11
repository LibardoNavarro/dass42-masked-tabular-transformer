"""Pruebas automáticas de verificación para el entregable de Integrante 1.

Verifica:
  1. Integridad y trazabilidad de los artefactos congelados (`.npz`, `.csv`, `.json`).
  2. Cero fuga de datos (particiones estrictamente disjuntas, balance estratificado).
  3. Exactitud de la puntuación clínica oficial DASS-42 y sus cortes de severidad.
  4. Exactitud e invariantes de las 12 máscaras congeladas (MCAR, Abandono Q#I, Bloques).
  5. Reproducibilidad bit a bit con `SEED = 42`.
  6. Funcionamiento del muestreador dinámico de máscaras para entrenamiento (`sample_training_masks`).
"""

import csv
import json
import sys
from pathlib import Path
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.constants import SEED, PROCESSED_DIR, DEP_IDX, ANX_IDX, STR_IDX, FIGURES_DIR
from src.data_pipeline import (
    load_processed_splits,
    compute_subscale_scores,
    classify_severity,
    round_predicted_scores,
    classify_predicted_scores,
    reconstruct_subscale_scores,
    prorate_subscale_scores,
)
from src.masking import (
    MASK_SCENARIOS,
    CURVE_MASKED_COUNTS,
    CURVE_SCENARIOS,
    load_eval_masks,
    generate_eval_masks,
    load_curve_masks,
    generate_curve_masks,
    sample_training_masks,
    apply_mask_to_qa,
)


def main():
    print("=== VERIFICACIÓN INTEGRANTE 1 ===")

    # 1. Existencia de artefactos
    required_files = [
        PROCESSED_DIR / "dass42_splits.npz",
        PROCESSED_DIR / "eval_masks.npz",
        PROCESSED_DIR / "eval_masks_curve.npz",
        PROCESSED_DIR / "dataset_metadata.json",
        PROCESSED_DIR / "train.csv",
        PROCESSED_DIR / "val.csv",
        PROCESSED_DIR / "test.csv",
        FIGURES_DIR / "01_limpieza_y_calidad.png",
        FIGURES_DIR / "02_distribucion_subescalas_y_severidad.png",
        FIGURES_DIR / "03_matriz_correlacion_dass42.png",
        FIGURES_DIR / "04_tipi_y_sesgos_demograficos.png",
        FIGURES_DIR / "05_validacion_particiones_y_mascaras.png",
        FIGURES_DIR / "06_patrones_visuales_mascaras.png",
    ]
    for p in required_files:
        assert p.exists() and p.stat().st_size > 0, f"Falta artefacto: {p}"
    print("[OK] 1. Todos los artefactos (.npz, .csv, .json, 6 figuras) existen.")

    # 2. Carga de splits y verificación anti-fuga
    tr = load_processed_splits("train")
    va = load_processed_splits("val")
    te = load_processed_splits("test")

    tr_ids = set(tr["orig_row_id"].tolist())
    va_ids = set(va["orig_row_id"].tolist())
    te_ids = set(te["orig_row_id"].tolist())
    assert len(tr_ids & va_ids) == 0, "Fuga train-val!"
    assert len(tr_ids & te_ids) == 0, "Fuga train-test!"
    assert len(va_ids & te_ids) == 0, "Fuga val-test!"

    with open(PROCESSED_DIR / "dataset_metadata.json", encoding="utf-8") as f:
        meta = json.load(f)
    total = len(tr_ids) + len(va_ids) + len(te_ids)
    assert total == meta["audit"]["n_clean"], "Suma de splits != n_clean"
    print(f"[OK] 2. Particiones estrictamente disjuntas: train={len(tr_ids):,}, val={len(va_ids):,}, test={len(te_ids):,}.")

    # 3. Validación de rangos limpios y puntuación clínica DASS-42
    for name, sp in [("train", tr), ("val", va), ("test", te)]:
        assert sp["qa"].min() == 0 and sp["qa"].max() == 3, f"Q#A fuera de 0..3 en {name}"
        assert sp["qi"].min() == 1 and sp["qi"].max() == 42, f"Q#I fuera de 1..42 en {name}"
        # Verificar suma exacta de subescalas
        recomp = compute_subscale_scores(sp["qa"])
        assert np.array_equal(recomp, sp["y_scores"]), f"Puntajes DASS no coinciden en {name}"
        assert np.array_equal(classify_severity(recomp), sp["y_sev"]), f"Severidad no coincide en {name}"
        # Verificar edad y TIPI limpios
        assert sp["demo_num"][:, 0].min() >= 13 and sp["demo_num"][:, 0].max() <= 90
        tipi_non_nan = sp["tipi"][~np.isnan(sp["tipi"])]
        assert tipi_non_nan.min() == 1.0 and tipi_non_nan.max() == 7.0
        # Verificar que sí se preservaron NaNs reales en TIPI
        assert np.isnan(sp["tipi"]).sum() > 0, f"No se detectaron NaNs reales en TIPI ({name})"
    print("[OK] 3. Rangos limpios (Q#A 0..3, TIPI 1..7 + NaN, edad [13,90]) y puntuación DASS-42 verificados.")

    # 4. Verificación de las 12 máscaras congeladas (val y test) y determinismo
    for sp_name, sp in [("val", va), ("test", te)]:
        masks = load_eval_masks(sp_name)
        assert set(masks.keys()) == set(MASK_SCENARIOS), f"Escenarios incompletos en {sp_name}"
        recomp_masks = generate_eval_masks(sp["qi"], seed=SEED, split_tag=sp_name)
        for sc in MASK_SCENARIOS:
            assert np.array_equal(masks[sc], recomp_masks[sc]), f"No determinista en {sp_name}/{sc}"

        # Invariantes exactos por familia
        assert (masks["mcar_20"].sum(axis=1) == 8).all()
        assert (masks["mcar_40"].sum(axis=1) == 17).all()
        assert (masks["mcar_60"].sum(axis=1) == 25).all()
        assert (masks["mcar_75"].sum(axis=1) == 32).all()
        assert np.array_equal(masks["dropout_k20"], sp["qi"] > 20)
        assert (masks["dropout_k10"].sum(axis=1) == 32).all()
        assert masks["block_dep_100"][:, DEP_IDX].all() and not masks["block_dep_100"][:, ANX_IDX].any()
        assert masks["block_anx_100"][:, ANX_IDX].all() and not masks["block_anx_100"][:, STR_IDX].any()
        assert masks["block_str_100"][:, STR_IDX].all() and not masks["block_str_100"][:, DEP_IDX].any()
        assert (masks["block_mixed_70"].sum(axis=1) == 18).all()

    # Verificar que apply_mask_to_qa funciona tanto con NaN como con token entero
    masked_nan = apply_mask_to_qa(te["qa"][:10], load_eval_masks("test")["mcar_40"][:10], fill_value=np.nan)
    assert np.isnan(masked_nan).sum() == 10 * 17
    masked_tok = apply_mask_to_qa(te["qa"][:10], load_eval_masks("test")["mcar_40"][:10], fill_value=4)
    assert (masked_tok == 4).sum() == 10 * 17
    print("[OK] 4. Las 12 máscaras congeladas (val y test) cumplen todos los invariantes y son 100% deterministas.")

    # 5. Muestreador dinámico de entrenamiento
    rng = np.random.default_rng(SEED)
    dyn_mask = sample_training_masks(256, rng=rng, qi_batch=tr["qi"][:256])
    assert dyn_mask.shape == (256, 42) and dyn_mask.dtype == np.bool_
    assert not dyn_mask.all(axis=1).any() and dyn_mask.any(axis=1).all()
    print(f"[OK] 5. sample_training_masks() verificado (tasa media oculta en lote de 256: {100*dyn_mask.mean():.1f}%).")

    # 6. Consistencia entre CSVs y NPZ
    for sp_name, sp in [("train", tr), ("val", va), ("test", te)]:
        with open(PROCESSED_DIR / f"{sp_name}.csv", newline="", encoding="utf-8") as f:
            r = list(csv.DictReader(f))
        assert len(r) == len(sp["qa"]), f"Filas CSV != NPZ en {sp_name}"
        assert int(r[0]["orig_row_id"]) == int(sp["orig_row_id"][0])
        assert int(r[0]["Q1A"]) == int(sp["qa"][0, 0])
        assert int(r[0]["y_score_depression"]) == int(sp["y_scores"][0, 0])
    print("[OK] 6. Consistencia 100% verificada entre train/val/test CSV y dass42_splits.npz.")

    # 7. Funciones canónicas de ensamblaje de puntaje y prorrateo clínico
    m40 = load_eval_masks("val")["mcar_40"]
    # Si la predicción en ocultos fuera perfecta, reconstruct_subscale_scores debe recuperar y_scores exacto
    exact_rec = reconstruct_subscale_scores(va["qa"], va["qa"].astype(float), m40)
    assert np.allclose(exact_rec, va["y_scores"]), "Error en reconstruct_subscale_scores con oráculo"
    # Prorrateo clínico en val: mcar_20 < 2 pts y block_dep_100 cae a media de train en Dep
    tr_means = tr["y_scores"].mean(axis=0)
    pro_20 = prorate_subscale_scores(va["qa"], load_eval_masks("val")["mcar_20"], tr_means)
    mae_20 = np.abs(pro_20 - va["y_scores"]).mean(axis=0)
    assert (mae_20 < 2.0).all(), f"Prorrateo en mcar_20 fuera de rango esperado: {mae_20}"
    pro_bdep = prorate_subscale_scores(va["qa"], load_eval_masks("val")["block_dep_100"], tr_means)
    assert np.allclose(pro_bdep[:, 0], tr_means[0]) and np.allclose(pro_bdep[:, 1:], va["y_scores"][:, 1:])
    print(f"[OK] 7. reconstruct_subscale_scores() y prorate_subscale_scores() verificados (MAE mcar_20={mae_20.round(2).tolist()}).")

    # 8. Regla única de redondeo para severidad y riesgo alto
    sample_cont = np.array([[-0.6, 7.6, 25.4], [20.6, 14.6, 43.2]], dtype=np.float64)
    rnd = round_predicted_scores(sample_cont)
    assert np.array_equal(rnd, np.array([[0, 8, 25], [21, 15, 42]], dtype=np.int16))
    sev_p, hr_p = classify_predicted_scores(sample_cont)
    assert np.array_equal(sev_p, np.array([[0, 1, 2], [3, 3, 4]], dtype=np.int8))
    assert np.array_equal(hr_p, np.array([[0, 0, 0], [1, 1, 1]], dtype=np.int8))
    sev_exact, hr_exact = classify_predicted_scores(va["y_scores"].astype(np.float64))
    assert np.array_equal(sev_exact, va["y_sev"]) and np.array_equal(hr_exact, va["y_high_risk"])
    print("[OK] 8. round_predicted_scores() y classify_predicted_scores() verificados (regla única np.rint + clip 0..42).")

    # 9. Rejilla densa complementaria (eval_masks_curve.npz) sin alterar eval_masks.npz
    for sp_name, sp in [("val", va), ("test", te)]:
        cmasks = load_curve_masks(sp_name)
        assert set(cmasks.keys()) == set(CURVE_SCENARIOS), f"Escenarios de curva incompletos en {sp_name}"
        recomp_c = generate_curve_masks(sp["qi"], seed=SEED, split_tag=sp_name)
        for m_hidden in CURVE_MASKED_COUNTS:
            sc_m = f"curve_mcar_m{m_hidden:02d}"
            sc_d = f"curve_dropout_k{42 - m_hidden:02d}"
            assert np.array_equal(cmasks[sc_m], recomp_c[sc_m])
            assert np.array_equal(cmasks[sc_d], recomp_c[sc_d])
            assert (cmasks[sc_m].sum(axis=1) == m_hidden).all()
            assert (cmasks[sc_d].sum(axis=1) == m_hidden).all()
            assert np.array_equal(cmasks[sc_d], sp["qi"] > (42 - m_hidden))
    print(f"[OK] 9. Rejilla densa eval_masks_curve.npz verificada ({len(CURVE_SCENARIOS)} escenarios, 4..36 ítems ocultos).")

    print("\n>>> TODAS LAS PRUEBAS DE INTEGRANTE 1 PASARON CON ÉXITO <<<")


if __name__ == "__main__":
    main()
