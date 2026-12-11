"""Paquete del proyecto final de Deep Learning: DASS-42 Masked Tabular Transformer.

Usa carga diferida (PEP 562) para permitir tanto `from src import ...`
como `python3 -m src.data_pipeline` o `python3 -m src.eda_plots` sin advertencias.
"""

from importlib import import_module

_EXPORTS = {
    # constants
    "SEED": ".constants",
    "QA_COLS": ".constants",
    "QI_COLS": ".constants",
    "QE_COLS": ".constants",
    "TIPI_COLS": ".constants",
    "DEMO_COLS": ".constants",
    "DEP_ITEM_NUMS": ".constants",
    "ANX_ITEM_NUMS": ".constants",
    "STR_ITEM_NUMS": ".constants",
    "DEP_IDX": ".constants",
    "ANX_IDX": ".constants",
    "STR_IDX": ".constants",
    "SUBSCALE_NAMES": ".constants",
    "SEVERITY_LABELS": ".constants",
    "SEVERITY_CUTOFFS": ".constants",
    "HIGH_RISK_THRESHOLDS": ".constants",
    # data_pipeline
    "build_and_save_dataset": ".data_pipeline",
    "load_processed_splits": ".data_pipeline",
    "compute_subscale_scores": ".data_pipeline",
    "classify_severity": ".data_pipeline",
    "round_predicted_scores": ".data_pipeline",
    "classify_predicted_scores": ".data_pipeline",
    "reconstruct_subscale_scores": ".data_pipeline",
    "prorate_subscale_scores": ".data_pipeline",
    # masking
    "MASK_SCENARIOS": ".masking",
    "CURVE_MASKED_COUNTS": ".masking",
    "CURVE_SCENARIOS": ".masking",
    "generate_eval_masks": ".masking",
    "save_eval_masks": ".masking",
    "load_eval_masks": ".masking",
    "generate_curve_masks": ".masking",
    "save_curve_masks": ".masking",
    "load_curve_masks": ".masking",
    "sample_training_masks": ".masking",
    "apply_mask_to_qa": ".masking",
}

__all__ = list(_EXPORTS.keys())


def __getattr__(name: str):
    if name in _EXPORTS:
        mod = import_module(_EXPORTS[name], __name__)
        return getattr(mod, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
