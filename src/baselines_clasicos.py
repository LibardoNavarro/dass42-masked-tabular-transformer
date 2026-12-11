"""Inferencia de los siete baselines DASS-42 del integrante 2.

Instalar este archivo en src/baselines_clasicos.py. No ajusta modelos ni
requiere etiquetas, respuestas ocultas originales o metadatos de aplicación.
Cargar únicamente artefactos joblib propios o de compañeros de confianza.
"""
from pathlib import Path

import joblib
import numpy as np

from .data_pipeline import reconstruct_subscale_scores, prorate_subscale_scores

MODEL_NAMES = ("Prorrateo", "Moda", "Mediana", "KNN", "MICE", "Ridge", "LightGBM")
DEFAULT_BUNDLE = Path(__file__).resolve().parent / "models" / "baselines_clasicos.joblib"


def load_baselines(path=DEFAULT_BUNDLE):
    """Cargar un bundle confiable, creado con el notebook del integrante 2."""
    bundle = joblib.load(path)
    if bundle.get("schema_version") != 1:
        raise ValueError("Versión del bundle no compatible")
    return bundle


def build_aux_features(bundle, aux):
    """aux contiene tipi (N,10), demo_num (N,2) y demo_cat (N,5)."""
    num = np.concatenate([aux["tipi"], aux["demo_num"]], axis=1)
    num = bundle["aux_num_imputer"].transform(num)
    cat = bundle["aux_cat_imputer"].transform(aux["demo_cat"])
    cat = bundle["aux_encoder"].transform(cat)
    return np.concatenate([num, cat], axis=1)


def predict_baselines(bundle, qa_masked, mask, aux, models=MODEL_NAMES, batch_size=256):
    """Predecir usando únicamente los datos observables.

    qa_masked: (N,42) en escala 0..3 con NaN en posiciones ocultas.
    mask: bool (N,42), True = oculto. aux: diccionario de variables auxiliares.
    models: iterable de nombres de modelos a ejecutar.
    Devuelve {modelo: {qa_pred: (N,42), scores_pred: (N,3)}};
    Prorrateo solo devuelve scores_pred. Puntajes en orden dep, anx, stress.
    """
    qa = np.asarray(qa_masked, dtype=np.float32)
    mask = np.asarray(mask)
    models = tuple(models)
    if qa.ndim != 2 or qa.shape[1] != 42 or not len(qa):
        raise ValueError("qa_masked debe tener forma (N,42), N > 0")
    if mask.dtype != np.bool_ or mask.shape != qa.shape:
        raise ValueError("mask debe ser booleana y tener la forma de qa_masked")
    if not np.array_equal(np.isnan(qa), mask):
        raise ValueError("qa_masked debe contener NaN exactamente donde mask=True")
    if not np.isin(qa[~mask], [0, 1, 2, 3]).all():
        raise ValueError("Las respuestas observadas deben estar en {0,1,2,3}")
    if not set(models).issubset(MODEL_NAMES):
        raise ValueError("Nombre de modelo no reconocido")
    if batch_size < 1:
        raise ValueError("batch_size debe ser positivo")
    out = {}
    if "Prorrateo" in models:
        scores = prorate_subscale_scores(np.where(mask, 0, qa), mask, bundle["train_subscale_means"])
        out["Prorrateo"] = {"scores_pred": scores}
    predictions = {}
    for name, key in [("Moda", "imputer_mode"), ("Mediana", "imputer_median"), ("MICE", "mice_selected")]:
        if name in models:
            predictions[name] = bundle[key].transform(qa)
    if "KNN" in models:
        x = qa.astype(np.float32)
        predictions["KNN"] = np.concatenate([
            bundle["knn_selected"].transform(x[i:i+batch_size])
            for i in range(0, len(x), batch_size)
        ], axis=0)
    if "Ridge" in models or "LightGBM" in models:
        for key, width in [("tipi", 10), ("demo_num", 2), ("demo_cat", 5)]:
            if np.asarray(aux[key]).shape != (len(qa), width):
                raise ValueError(f"Forma incorrecta para {key}")
        # Usar MICE ORIGINAL para reproducir los modelos supervisados del paso 9.
        x = np.concatenate([
            bundle["mice_supervised"].transform(qa),
            mask.astype(float),
            build_aux_features(bundle, aux),
        ], axis=1)
        if "Ridge" in models:
            scaled = bundle["scaler_ridge"].transform(x)
            predictions["Ridge"] = np.column_stack([
                model.predict(scaled) for model in bundle["ridge_selected"]
            ])
        if "LightGBM" in models:
            x = x.astype(np.float32)
            predictions["LightGBM"] = np.column_stack([
                model.booster_.predict(x, num_threads=2) for model in bundle["lgbm_selected"]
            ])
    for name, pred in predictions.items():
        if pred.shape != qa.shape:
            raise ValueError(f"Forma de predicción inesperada: {name}")
        pred = np.where(mask, np.clip(pred, 0, 3), qa)
        if not np.isfinite(pred).all():
            raise ValueError(f"Predicciones no finitas: {name}")
        out[name] = {
            "qa_pred": pred,
            "scores_pred": reconstruct_subscale_scores(qa, pred, mask),
        }
    return {name: out[name] for name in models}
