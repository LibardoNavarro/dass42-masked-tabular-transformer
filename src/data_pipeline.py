"""Pipeline reproducible de limpieza, puntuación clínica y partición sin fuga (DASS-42).

Responsabilidad de Integrante 1:
  1. Cargar `data/dass42/data.csv` (TSV crudo de OpenPsychometrics).
  2. Aplicar reglas de limpieza documentadas y auditables (sin fuga de datos).
  3. Calcular puntajes clínicos oficiales DASS-42 (0..42), severidad (0..4) y riesgo alto (0/1).
  4. Generar partición estratificada fija 70% train / 15% val / 15% test (SEED=42).
  5. Guardar artefactos congelados compartidos:
       - `data/processed/dass42_splits.npz` (arrays listos para PyTorch / NumPy)
       - `data/processed/train.csv`, `val.csv`, `test.csv` (listos para pandas / XGBoost / LightGBM)
       - `data/processed/eval_masks.npz` (12 máscaras congeladas para `val` y `test`)
       - `data/processed/dataset_metadata.json` (auditoría completa y contrato de columnas)
"""

from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple
import numpy as np

from .constants import (
    SEED,
    RAW_DATA_PATH,
    PROCESSED_DIR,
    QA_COLS,
    QI_COLS,
    QE_COLS,
    TIPI_COLS,
    DEMO_NUM_COLS,
    DEMO_CAT_COLS,
    DEMO_COLS,
    META_COLS,
    VCL_FAKE_COLS,
    DEP_IDX,
    ANX_IDX,
    STR_IDX,
    SUBSCALE_NAMES,
    SEVERITY_LABELS,
    SEVERITY_CUTOFFS,
    HIGH_RISK_THRESHOLDS,
    CLEANING_RULES,
    SPLIT_RATIOS,
)
from .masking import generate_eval_masks, save_eval_masks


def compute_subscale_scores(qa_0_3: np.ndarray) -> np.ndarray:
    """Calcula los 3 puntajes oficiales DASS-42 (0..42) a partir de Q#A en escala 0..3.

    Retorna array de forma `(N, 3)` con columnas `[depression, anxiety, stress]`.
    """
    assert qa_0_3.shape[1] == 42
    dep = qa_0_3[:, DEP_IDX].sum(axis=1)
    anx = qa_0_3[:, ANX_IDX].sum(axis=1)
    str_ = qa_0_3[:, STR_IDX].sum(axis=1)
    return np.stack([dep, anx, str_], axis=1).astype(np.int16)


def classify_severity(scores: np.ndarray) -> np.ndarray:
    """Clasifica puntajes DASS-42 `(N, 3)` en severidad clínica 0..4.

    0=Normal, 1=Mild, 2=Moderate, 3=Severe, 4=Extremely Severe.
    """
    sev = np.zeros_like(scores, dtype=np.int8)
    for j, name in enumerate(SUBSCALE_NAMES):
        c0, c1, c2, c3 = SEVERITY_CUTOFFS[name]
        s = scores[:, j]
        sev[:, j] = (
            (s > c0).astype(np.int8)
            + (s > c1).astype(np.int8)
            + (s > c2).astype(np.int8)
            + (s > c3).astype(np.int8)
        )
    return sev


def compute_high_risk(scores: np.ndarray) -> np.ndarray:
    """Indicador binario (0/1) de riesgo clínico alto (Severe o Extremely Severe)."""
    hr = np.zeros_like(scores, dtype=np.int8)
    for j, name in enumerate(SUBSCALE_NAMES):
        hr[:, j] = (scores[:, j] >= HIGH_RISK_THRESHOLDS[name]).astype(np.int8)
    return hr


def round_predicted_scores(scores: np.ndarray) -> np.ndarray:
    """Regla única del proyecto para llevar puntajes continuos estimados a enteros 0..42.

    Usa redondeo al entero más cercano (`np.rint`, mitad al par) acotado a `[0, 42]`,
    de modo que todos los modelos apliquen exactamente los mismos cortes clínicos DASS-42.
    """
    return np.clip(np.rint(np.asarray(scores, dtype=np.float64)), 0, 42).astype(np.int16)


def classify_predicted_scores(scores: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Convierte puntajes estimados continuos `(N, 3)` en `(severidad_0_4, riesgo_alto_0_1)`.

    Aplica primero `round_predicted_scores` y luego los cortes oficiales DASS-42
    (`classify_severity` y `compute_high_risk`). Garantiza consistencia entre
    Integrantes 2, 3, 4 y 5 al medir % de cambio de categoría y riesgo alto.
    """
    rounded = round_predicted_scores(scores)
    return classify_severity(rounded), compute_high_risk(rounded)


def reconstruct_subscale_scores(
    qa_true: np.ndarray,
    qa_pred_expected: np.ndarray,
    mask: np.ndarray,
) -> np.ndarray:
    """Ensambla la estimación justa del puntaje total por subescala (N, 3) en [0, 42]:

        S_hat_c = sum_{j in c, obs} q_j + sum_{j in c, mask} E[q_hat_j]

    Conserva exactamente las respuestas observadas (`mask == False`) y suma la
    predicción esperada únicamente en las celdas ocultas (`mask == True`).
    """
    assert qa_true.shape == qa_pred_expected.shape == mask.shape
    assert qa_true.shape[1] == 42 and mask.dtype == np.bool_
    combined = np.where(mask, qa_pred_expected.astype(np.float64), qa_true.astype(np.float64))
    dep = combined[:, DEP_IDX].sum(axis=1)
    anx = combined[:, ANX_IDX].sum(axis=1)
    str_ = combined[:, STR_IDX].sum(axis=1)
    return np.stack([dep, anx, str_], axis=1)


def prorate_subscale_scores(
    qa_true: np.ndarray,
    mask: np.ndarray,
    train_subscale_means: np.ndarray,
) -> np.ndarray:
    """Baseline clínico estándar de prorrateo por subescala (promedio observado x 14).

    Si una subescala tiene 0 ítems observados en una fila (p. ej. `block_dep_100`
    o casos extremos de `dropout_k10`), usa la media de esa subescala en `train`.
    """
    assert qa_true.shape == mask.shape and qa_true.shape[1] == 42
    assert len(train_subscale_means) == 3
    obs = ~mask
    preds = np.zeros((qa_true.shape[0], 3), dtype=np.float64)
    for j, idx in enumerate([DEP_IDX, ANX_IDX, STR_IDX]):
        obs_sub = obs[:, idx]
        n_obs = obs_sub.sum(axis=1)
        obs_sum = (qa_true[:, idx].astype(np.float64) * obs_sub).sum(axis=1)
        preds[:, j] = np.where(
            n_obs > 0,
            obs_sum * (14.0 / np.maximum(n_obs, 1)),
            float(train_subscale_means[j]),
        )
    return preds


def _parse_int(val: str, default: int = -1) -> int:
    try:
        return int(float(val.strip()))
    except Exception:
        return default


def _parse_float(val: str, default: float = np.nan) -> float:
    try:
        return float(val.strip())
    except Exception:
        return default


def _stratified_split_indices(
    strata: np.ndarray,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    seed: int = SEED,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Partición estratificada exacta 70/15/15 sin dependencias externas."""
    rng = np.random.default_rng(seed)
    by_stratum: Dict[Any, List[int]] = defaultdict(list)
    for idx, st in enumerate(strata.tolist()):
        by_stratum[st].append(idx)

    train_idx, val_idx, test_idx = [], [], []
    for st in sorted(by_stratum.keys()):
        idxs = np.array(by_stratum[st], dtype=np.int64)
        rng.shuffle(idxs)
        n = len(idxs)
        n_train = int(round(n * train_ratio))
        n_val = int(round(n * val_ratio))
        # Asegurar que no exceda n
        if n_train + n_val > n:
            n_val = max(0, n - n_train)
        train_idx.append(idxs[:n_train])
        val_idx.append(idxs[n_train : n_train + n_val])
        test_idx.append(idxs[n_train + n_val :])

    tr = np.concatenate(train_idx)
    va = np.concatenate(val_idx)
    te = np.concatenate(test_idx)
    # Barajar orden dentro de cada split para no quedar agrupado por estrato
    rng.shuffle(tr)
    rng.shuffle(va)
    rng.shuffle(te)
    return tr, va, te


def _write_split_csv(
    csv_path: Path,
    qa: np.ndarray,
    qi: np.ndarray,
    tipi: np.ndarray,
    demo_num: np.ndarray,
    demo_cat: np.ndarray,
    scores: np.ndarray,
    severity: np.ndarray,
    high_risk: np.ndarray,
    country: np.ndarray,
    testelapse: np.ndarray,
    orig_row_id: np.ndarray,
) -> None:
    """Exporta un split a CSV limpio (listo para pandas / scikit-learn / XGBoost)."""
    header = (
        ["orig_row_id"]
        + QA_COLS
        + TIPI_COLS
        + DEMO_NUM_COLS
        + DEMO_CAT_COLS
        + [f"y_score_{s}" for s in SUBSCALE_NAMES]
        + [f"y_sev_{s}" for s in SUBSCALE_NAMES]
        + [f"y_high_risk_{s}" for s in SUBSCALE_NAMES]
        + ["meta_country", "meta_testelapse"]
        + QI_COLS
    )

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        n = qa.shape[0]
        for i in range(n):
            row = [int(orig_row_id[i])]
            row.extend(int(v) for v in qa[i])
            # TIPI: NaN -> "" en CSV (pandas lo lee automáticamente como NaN)
            row.extend("" if np.isnan(v) else int(v) for v in tipi[i])
            row.extend("" if np.isnan(v) else (int(v) if float(v).is_integer() else float(v)) for v in demo_num[i])
            row.extend("" if np.isnan(v) else int(v) for v in demo_cat[i])
            row.extend(int(v) for v in scores[i])
            row.extend(int(v) for v in severity[i])
            row.extend(int(v) for v in high_risk[i])
            row.append(str(country[i]))
            row.append(float(testelapse[i]))
            row.extend(int(v) for v in qi[i])
            writer.writerow(row)


def build_and_save_dataset(
    raw_path: Path = RAW_DATA_PATH,
    out_dir: Path = PROCESSED_DIR,
    seed: int = SEED,
    export_csvs: bool = True,
) -> Dict[str, Any]:
    """Ejecuta el pipeline completo de Integrante 1 y congela todos los artefactos."""
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Lectura del archivo crudo
    with open(raw_path, newline="", encoding="utf-8", errors="replace") as f:
        reader = csv.DictReader(f, delimiter="\t")
        raw_rows = list(reader)

    n_raw = len(raw_rows)
    audit = {
        "n_raw": n_raw,
        "dropped_vcl_fake": 0,
        "dropped_invalid_qa": 0,
        "dropped_invalid_qi": 0,
        "dropped_invalid_age": 0,
        "dropped_speeder_time": 0,
        "dropped_exact_duplicate": 0,
        "cell_missing_replacements": {},
    }

    # 2. Filtrado secuencial auditable
    kept_rows = []
    kept_orig_ids = []
    seen_sigs = set()

    for orig_id, r in enumerate(raw_rows):
        # 2a. Control de validez VCL (palabras ficticias)
        if CLEANING_RULES["vcl_fake_must_be_zero"]:
            if any(r[c].strip() != "0" for c in VCL_FAKE_COLS):
                audit["dropped_vcl_fake"] += 1
                continue

        # 2b. Respuestas Q1A..Q42A válidas en 1..4
        qa_vals = [_parse_int(r[c], -1) for c in QA_COLS]
        if not all(1 <= v <= 4 for v in qa_vals):
            audit["dropped_invalid_qa"] += 1
            continue

        # 2c. Orden Q1I..Q42I permutación válida de 1..42
        qi_vals = [_parse_int(r[c], -1) for c in QI_COLS]
        if len(set(qi_vals)) != 42 or min(qi_vals) != 1 or max(qi_vals) != 42:
            audit["dropped_invalid_qi"] += 1
            continue

        # 2d. Edad plausible [13, 90]
        age_val = _parse_float(r["age"])
        if np.isnan(age_val) or age_val < CLEANING_RULES["age_min"] or age_val > CLEANING_RULES["age_max"]:
            audit["dropped_invalid_age"] += 1
            continue

        # 2e. Tiempo mínimo plausible de respuesta (>= 42 s, 1 s/ítem)
        tel = _parse_float(r["testelapse"])
        if np.isnan(tel) or tel < CLEANING_RULES["testelapse_min_sec"]:
            audit["dropped_speeder_time"] += 1
            continue

        # 2f. Duplicado exacto en respuestas + TIPI + demografía básica
        if CLEANING_RULES["deduplicate_exact"]:
            sig = tuple(qa_vals + [_parse_int(r[c], 0) for c in TIPI_COLS] + [int(age_val), r["gender"], r["country"]])
            if sig in seen_sigs:
                audit["dropped_exact_duplicate"] += 1
                continue
            seen_sigs.add(sig)

        kept_rows.append(r)
        kept_orig_ids.append(orig_id)

    n_clean = len(kept_rows)
    audit["n_clean"] = n_clean
    audit["retention_pct"] = round(100.0 * n_clean / n_raw, 2)

    # 3. Construcción de matrices limpias
    qa = np.array([[int(r[c]) - 1 for c in QA_COLS] for r in kept_rows], dtype=np.int8)      # 0..3
    qi = np.array([[int(r[c]) for c in QI_COLS] for r in kept_rows], dtype=np.int8)          # 1..42
    qe = np.array([[max(0.0, _parse_float(r[c], 0.0)) for c in QE_COLS] for r in kept_rows], dtype=np.float32)

    # TIPI: 1..7, convertir 0 -> NaN
    tipi = np.full((n_clean, len(TIPI_COLS)), np.nan, dtype=np.float32)
    tipi_missing_total = 0
    for j, c in enumerate(TIPI_COLS):
        col_missing = 0
        for i, r in enumerate(kept_rows):
            v = _parse_int(r[c], 0)
            if 1 <= v <= 7:
                tipi[i, j] = float(v)
            else:
                col_missing += 1
        tipi_missing_total += col_missing
        audit["cell_missing_replacements"][c] = col_missing

    # Demografía numérica: age, familysize
    demo_num = np.full((n_clean, len(DEMO_NUM_COLS)), np.nan, dtype=np.float32)
    fam_missing = 0
    for i, r in enumerate(kept_rows):
        demo_num[i, 0] = _parse_float(r["age"])
        fv = _parse_float(r["familysize"])
        if not np.isnan(fv) and CLEANING_RULES["familysize_min"] <= fv <= CLEANING_RULES["familysize_max"]:
            demo_num[i, 1] = fv
        else:
            fam_missing += 1
    audit["cell_missing_replacements"]["familysize"] = fam_missing

    # Demografía categórica: 0 o vacío -> NaN (válidos preservados en su código original >=1)
    valid_cat_ranges = {
        "gender": (1, 3),
        "education": (1, 4),
        "urban": (1, 3),
        "engnat": (1, 2),
        "married": (1, 3),
    }
    demo_cat = np.full((n_clean, len(DEMO_CAT_COLS)), np.nan, dtype=np.float32)
    for j, c in enumerate(DEMO_CAT_COLS):
        lo, hi = valid_cat_ranges[c]
        c_miss = 0
        for i, r in enumerate(kept_rows):
            v = _parse_int(r[c], 0)
            if lo <= v <= hi:
                demo_cat[i, j] = float(v)
            else:
                c_miss += 1
        audit["cell_missing_replacements"][c] = c_miss

    # Metadatos (no features)
    country = np.array([r["country"].strip() if r["country"].strip() else "UNKNOWN" for r in kept_rows], dtype="<U16")
    screensize = np.array([_parse_int(r["screensize"], 0) for r in kept_rows], dtype=np.int8)
    uniq_net = np.array([_parse_int(r["uniquenetworklocation"], 0) for r in kept_rows], dtype=np.int8)
    testelapse = np.array([_parse_float(r["testelapse"], np.nan) for r in kept_rows], dtype=np.float32)
    orig_row_id = np.array(kept_orig_ids, dtype=np.int32)

    # 4. Objetivos clínicos oficiales DASS-42 (calculados sobre las 42 respuestas completas)
    y_scores = compute_subscale_scores(qa)      # (N, 3) en 0..42
    y_sev = classify_severity(y_scores)         # (N, 3) en 0..4
    y_high_risk = compute_high_risk(y_scores)   # (N, 3) en 0/1

    # 5. Partición estratificada 70/15/15 por combinación de riesgo alto (8) x severidad depresión (5)
    strata = (
        y_high_risk[:, 0].astype(np.int32) * 100
        + y_high_risk[:, 1].astype(np.int32) * 20
        + y_high_risk[:, 2].astype(np.int32) * 5
        + y_sev[:, 0].astype(np.int32)
    )
    tr_idx, va_idx, te_idx = _stratified_split_indices(
        strata,
        train_ratio=SPLIT_RATIOS["train"],
        val_ratio=SPLIT_RATIOS["val"],
        seed=seed,
    )

    # Verificaciones anti-fuga
    assert len(set(tr_idx) & set(va_idx)) == 0
    assert len(set(tr_idx) & set(te_idx)) == 0
    assert len(set(va_idx) & set(te_idx)) == 0
    assert len(tr_idx) + len(va_idx) + len(te_idx) == n_clean

    # 6. Guardar `dass42_splits.npz`
    npz_payload: Dict[str, np.ndarray] = {}
    split_map = {"train": tr_idx, "val": va_idx, "test": te_idx}
    for sp, idx in split_map.items():
        npz_payload[f"{sp}__qa"] = qa[idx]
        npz_payload[f"{sp}__qi"] = qi[idx]
        npz_payload[f"{sp}__qe"] = qe[idx]
        npz_payload[f"{sp}__tipi"] = tipi[idx]
        npz_payload[f"{sp}__demo_num"] = demo_num[idx]
        npz_payload[f"{sp}__demo_cat"] = demo_cat[idx]
        npz_payload[f"{sp}__y_scores"] = y_scores[idx]
        npz_payload[f"{sp}__y_sev"] = y_sev[idx]
        npz_payload[f"{sp}__y_high_risk"] = y_high_risk[idx]
        npz_payload[f"{sp}__country"] = country[idx]
        npz_payload[f"{sp}__screensize"] = screensize[idx]
        npz_payload[f"{sp}__uniq_net"] = uniq_net[idx]
        npz_payload[f"{sp}__testelapse"] = testelapse[idx]
        npz_payload[f"{sp}__orig_row_id"] = orig_row_id[idx]

    splits_npz_path = out_dir / "dass42_splits.npz"
    np.savez_compressed(splits_npz_path, **npz_payload)

    # 7. Exportar CSVs limpios para Integrante 2 (pandas / LightGBM / XGBoost)
    if export_csvs:
        for sp, idx in split_map.items():
            _write_split_csv(
                out_dir / f"{sp}.csv",
                qa=qa[idx],
                qi=qi[idx],
                tipi=tipi[idx],
                demo_num=demo_num[idx],
                demo_cat=demo_cat[idx],
                scores=y_scores[idx],
                severity=y_sev[idx],
                high_risk=y_high_risk[idx],
                country=country[idx],
                testelapse=testelapse[idx],
                orig_row_id=orig_row_id[idx],
            )

    # 8. Generar y congelar las 12 máscaras de evaluación para `val` y `test`
    val_masks = generate_eval_masks(qi[va_idx], seed=seed, split_tag="val")
    test_masks = generate_eval_masks(qi[te_idx], seed=seed, split_tag="test")
    masks_npz_path = save_eval_masks(val_masks, test_masks, out_path=out_dir / "eval_masks.npz")

    # 9. Estadísticas de verificación por split y metadatos JSON
    split_stats = {}
    for sp, idx in split_map.items():
        s_scores = y_scores[idx]
        s_hr = y_high_risk[idx]
        split_stats[sp] = {
            "n_rows": int(len(idx)),
            "pct_total": round(100.0 * len(idx) / n_clean, 2),
            "mean_scores": {name: round(float(s_scores[:, j].mean()), 3) for j, name in enumerate(SUBSCALE_NAMES)},
            "std_scores": {name: round(float(s_scores[:, j].std()), 3) for j, name in enumerate(SUBSCALE_NAMES)},
            "high_risk_rate": {name: round(float(s_hr[:, j].mean()), 4) for j, name in enumerate(SUBSCALE_NAMES)},
        }

    mask_summary = {
        name: {
            "val_masked_pct": round(100.0 * float(val_masks[name].mean()), 2),
            "test_masked_pct": round(100.0 * float(test_masks[name].mean()), 2),
            "items_masked_per_row_test": round(float(test_masks[name].sum(axis=1).mean()), 2),
        }
        for name in test_masks
    }

    # Estadísticos SOLO de entrenamiento (referencia libre de fuga para escalado/imputación)
    train_stats = {
        "qa_mode_per_item": [int(Counter(qa[tr_idx, j].tolist()).most_common(1)[0][0]) for j in range(42)],
        "qa_mean_per_item": [round(float(qa[tr_idx, j].mean()), 4) for j in range(42)],
        "tipi_median_per_item": [round(float(np.nanmedian(tipi[tr_idx, j])), 4) for j in range(len(TIPI_COLS))],
        "demo_num_mean": {c: round(float(np.nanmean(demo_num[tr_idx, j])), 4) for j, c in enumerate(DEMO_NUM_COLS)},
        "demo_num_std": {c: round(float(np.nanstd(demo_num[tr_idx, j])), 4) for j, c in enumerate(DEMO_NUM_COLS)},
    }

    metadata = {
        "seed": seed,
        "cleaning_rules": CLEANING_RULES,
        "audit": audit,
        "columns": {
            "qa": QA_COLS,
            "tipi": TIPI_COLS,
            "demo_num": DEMO_NUM_COLS,
            "demo_cat": DEMO_CAT_COLS,
            "meta": META_COLS,
            "qi": QI_COLS,
            "targets_scores": [f"y_score_{s}" for s in SUBSCALE_NAMES],
            "targets_severity": [f"y_sev_{s}" for s in SUBSCALE_NAMES],
            "targets_high_risk": [f"y_high_risk_{s}" for s in SUBSCALE_NAMES],
        },
        "subscale_indices_0based": {"depression": DEP_IDX, "anxiety": ANX_IDX, "stress": STR_IDX},
        "severity_labels": SEVERITY_LABELS,
        "severity_cutoffs": SEVERITY_CUTOFFS,
        "high_risk_thresholds": HIGH_RISK_THRESHOLDS,
        "mask_convention": "True (1) = item OCULTO/ENMASCARADO; False (0) = item OBSERVADO/VISIBLE",
        "split_stats": split_stats,
        "mask_summary": mask_summary,
        "train_only_reference_stats": train_stats,
        "artifacts": {
            "splits_npz": str(splits_npz_path.relative_to(out_dir.parent.parent)),
            "eval_masks_npz": str(masks_npz_path.relative_to(out_dir.parent.parent)),
            "csv_files": ["data/processed/train.csv", "data/processed/val.csv", "data/processed/test.csv"] if export_csvs else [],
        },
    }

    meta_path = out_dir / "dataset_metadata.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    return metadata


def load_processed_splits(
    split: str = "train",
    path: Path = PROCESSED_DIR / "dass42_splits.npz",
) -> Dict[str, np.ndarray]:
    """Carga los arrays congelados de un split ('train', 'val' o 'test').

    Ejemplo de uso (Integrantes 2, 3, 4 y 5):
        >>> tr = load_processed_splits("train")
        >>> X_qa = tr["qa"]            # (N, 42) int8 en 0..3
        >>> X_tipi = tr["tipi"]        # (N, 10) float32 en 1..7 con NaN reales
        >>> y_scores = tr["y_scores"]  # (N, 3) int16 [dep, anx, str] en 0..42
    """
    assert split in ("train", "val", "test"), f"split inválido: {split!r}"
    prefix = f"{split}__"
    with np.load(path, allow_pickle=False) as data:
        return {k[len(prefix):]: data[k] for k in data.files if k.startswith(prefix)}


if __name__ == "__main__":
    meta = build_and_save_dataset()
    print("=== PIPELINE INTEGRANTE 1 COMPLETADO ===")
    print(f"Crudos: {meta['audit']['n_raw']:,} -> Limpios: {meta['audit']['n_clean']:,} ({meta['audit']['retention_pct']}%)")
    for sp, st in meta["split_stats"].items():
        print(f"  {sp:5s}: n={st['n_rows']:,} ({st['pct_total']}%) | scores={st['mean_scores']} | high_risk={st['high_risk_rate']}")
    print("Máscaras congeladas (val y test):", len(meta["mask_summary"]), "escenarios")
