"""
Uncertainty and Calibration Metric Aggregation
"""

from typing import Dict, Any, List
import pandas as pd
from src.uncertainty.selective_prediction import (
    compute_uncertainty_error_correlations,
    evaluate_selective_prediction,
)
from src.uncertainty.calibration import compute_ece


def compute_cohort_uncertainty_metrics(
    patient_df: pd.DataFrame,
    confidences: List[float] = None,
    accuracies: List[float] = None,
) -> Dict[str, Any]:
    """
    Compute comprehensive uncertainty metrics for a model across the test cohort.
    """
    unc_col = "patient_uncertainty" if "patient_uncertainty" in patient_df.columns else None
    res = {}

    if unc_col and unc_col in patient_df.columns:
        corrs = compute_uncertainty_error_correlations(
            patient_df[unc_col].tolist(),
            patient_df["lvef_ae_percent"].tolist(),
        )
        res.update(corrs)

        selective = evaluate_selective_prediction(patient_df, uncertainty_col=unc_col)
        res["selective_prediction"] = selective

    if confidences is not None and accuracies is not None and len(confidences) > 0:
        ece, _ = compute_ece(confidences, accuracies, num_bins=10)
        res["ece_10bin"] = round(ece, 4)

    return res
