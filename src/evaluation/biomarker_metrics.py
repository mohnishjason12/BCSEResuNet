"""
Biomarker Evaluation and Bland-Altman Statistics
Calculates cohort-level MAE, bias, and limits of agreement for cardiac function parameters.
"""

from typing import Dict, List, Tuple
import numpy as np
import pandas as pd


def compute_cohort_biomarker_metrics(patient_df: pd.DataFrame) -> Dict[str, float]:
    """
    Compute aggregate MAE and Mean Bias across the patient cohort.
    Required columns: lvedv_ae_ml, lvesv_ae_ml, lvef_ae_percent, lvef_bias_percent.
    """
    edv_mae = float(patient_df["lvedv_ae_ml"].mean())
    esv_mae = float(patient_df["lvesv_ae_ml"].mean())
    ef_mae = float(patient_df["lvef_ae_percent"].mean())
    ef_bias = float(patient_df["lvef_bias_percent"].mean())

    return {
        "edv_mae_ml": round(edv_mae, 2),
        "esv_mae_ml": round(esv_mae, 2),
        "ef_mae_percent": round(ef_mae, 2),
        "ef_mean_bias_percent": round(ef_bias, 2),
    }


def compute_bland_altman_statistics(
    predicted_ef: List[float],
    reference_ef: List[float],
) -> Dict[str, float]:
    """
    Compute Bland-Altman agreement statistics for LVEF.
    diffs = predicted_ef - reference_ef
    """
    pred = np.asarray(predicted_ef, dtype=np.float64)
    ref = np.asarray(reference_ef, dtype=np.float64)

    diffs = pred - ref
    mean_bias = float(np.mean(diffs))
    std_diff = float(np.std(diffs, ddof=1)) if len(diffs) > 1 else 0.0

    loa_lower = mean_bias - 1.96 * std_diff
    loa_upper = mean_bias + 1.96 * std_diff

    return {
        "mean_bias": round(mean_bias, 3),
        "std_diff": round(std_diff, 3),
        "loa_lower_95": round(loa_lower, 3),
        "loa_upper_95": round(loa_upper, 3),
        "sample_size": len(diffs),
    }
