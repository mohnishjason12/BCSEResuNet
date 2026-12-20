"""
Selective Prediction and Risk-Coverage Analysis
Evaluates the clinical utility of uncertainty by testing error reduction
under selective patient referral and computing risk-coverage curves.
"""

from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
from scipy import stats


def compute_uncertainty_error_correlations(
    uncertainties: List[float],
    abs_errors: List[float],
) -> Dict[str, float]:
    """
    Calculate Pearson and Spearman correlation coefficients between patient-level uncertainty
    and clinical biomarker absolute error (|EF_pred - EF_gt|).
    """
    u = np.asarray(uncertainties, dtype=np.float64)
    e = np.asarray(abs_errors, dtype=np.float64)

    if len(u) < 3 or np.std(u) < 1e-8 or np.std(e) < 1e-8:
        return {
            "pearson_r": 0.0,
            "pearson_p": 1.0,
            "spearman_rho": 0.0,
            "spearman_p": 1.0,
        }

    p_r, p_p = stats.pearsonr(u, e)
    s_rho, s_p = stats.spearmanr(u, e)

    return {
        "pearson_r": float(p_r),
        "pearson_p": float(p_p),
        "spearman_rho": float(s_rho),
        "spearman_p": float(s_p),
    }


def evaluate_selective_prediction(
    patient_df: pd.DataFrame,
    uncertainty_col: str = "patient_uncertainty",
    error_col: str = "lvef_ae_percent",
    rejection_fractions: Tuple[float, ...] = (0.05, 0.10, 0.20),
) -> Dict[str, Dict[str, float]]:
    """
    Evaluate remaining biomarker MAE after rejecting top 5%, 10%, 20% most uncertain cases.
    Returns:
        dict with metrics for each rejection threshold.
    """
    df_sorted = patient_df.sort_values(by=uncertainty_col, ascending=True).reset_index(drop=True)
    n_total = len(df_sorted)

    base_mae = float(df_sorted[error_col].mean())
    results = {
        "baseline_100pct_coverage": {
            "retained_count": n_total,
            "coverage": 1.0,
            "rejection_threshold": float(df_sorted[uncertainty_col].max()),
            "remaining_ef_mae": round(base_mae, 3),
            "mae_reduction_pct": 0.0,
        }
    }

    for frac in rejection_fractions:
        n_reject = int(np.round(n_total * frac))
        n_retain = n_total - n_reject
        retained = df_sorted.iloc[:n_retain]

        rem_mae = float(retained[error_col].mean())
        threshold = float(df_sorted.iloc[n_retain - 1][uncertainty_col]) if n_retain > 0 else 0.0
        pct_gain = ((base_mae - rem_mae) / (base_mae + 1e-8)) * 100.0

        key = f"reject_{int(frac * 100)}pct"
        results[key] = {
            "retained_count": n_retain,
            "coverage": round(n_retain / n_total, 3),
            "rejection_threshold": round(threshold, 4),
            "remaining_ef_mae": round(rem_mae, 3),
            "mae_reduction_pct": round(pct_gain, 2),
        }

    return results


def compute_risk_coverage_curve(
    patient_df: pd.DataFrame,
    uncertainty_col: str = "patient_uncertainty",
    error_col: str = "lvef_ae_percent",
    num_steps: int = 50,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute coverage vs remaining risk (MAE) across full spectrum.
    Returns:
        coverages: array of coverage percentages (e.g. 0.2 to 1.0)
        risks: array of corresponding mean absolute errors
    """
    df_sorted = patient_df.sort_values(by=uncertainty_col, ascending=True).reset_index(drop=True)
    n_total = len(df_sorted)

    coverages = []
    risks = []

    # Evaluate down to 20% coverage
    min_retain = max(5, int(n_total * 0.2))
    for k in range(min_retain, n_total + 1):
        subset = df_sorted.iloc[:k]
        cov = k / n_total
        risk = float(subset[error_col].mean())
        coverages.append(cov)
        risks.append(risk)

    return np.array(coverages), np.array(risks)
