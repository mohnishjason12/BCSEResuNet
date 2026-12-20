"""
Statistical Significance Testing
Performs paired Student's t-tests and Wilcoxon signed-rank tests with Bonferroni correction
comparing the proposed method against all 12 baseline models across 50 held-out test patients.
"""

from typing import Dict, List, Any
import numpy as np
import pandas as pd
from scipy import stats


def run_paired_comparison(
    proposed_scores: List[float],
    baseline_scores: List[float],
    alpha: float = 0.05,
    family_size: int = 12,
    metric_name: str = "dice_mean",
) -> Dict[str, Any]:
    """
    Run paired tests between proposed model and one baseline.
    family_size: 12 (number of pre-specified model comparisons).
    """
    prop = np.asarray(proposed_scores, dtype=np.float64)
    base = np.asarray(baseline_scores, dtype=np.float64)

    n = len(prop)
    if n != len(base):
        raise ValueError(f"Mismatched sample sizes: {n} vs {len(base)}")

    diff = prop - base
    # Student's paired t-test
    t_stat, t_pval = stats.ttest_rel(prop, base)

    # Wilcoxon signed-rank test
    try:
        w_stat, w_pval = stats.wilcoxon(prop, base)
    except Exception:
        w_stat, w_pval = 0.0, 1.0

    # Bonferroni adjusted p-values
    t_pval_corrected = min(1.0, float(t_pval * family_size))
    w_pval_corrected = min(1.0, float(w_pval * family_size))
    bonferroni_threshold = alpha / family_size

    is_significant = (t_pval < bonferroni_threshold) and (w_pval < bonferroni_threshold)

    return {
        "metric": metric_name,
        "sample_size": n,
        "mean_proposed": round(float(np.mean(prop)), 4),
        "mean_baseline": round(float(np.mean(base)), 4),
        "mean_difference": round(float(np.mean(diff)), 4),
        "std_difference": round(float(np.std(diff, ddof=1)), 4),
        "t_statistic": round(float(t_stat), 4),
        "t_p_value_raw": float(t_pval),
        "t_p_value_bonferroni": float(t_pval_corrected),
        "wilcoxon_statistic": round(float(w_stat), 4),
        "wilcoxon_p_value_raw": float(w_pval),
        "wilcoxon_p_value_bonferroni": float(w_pval_corrected),
        "bonferroni_threshold": round(bonferroni_threshold, 6),
        "is_significant_bonferroni": is_significant,
    }


def generate_full_statistical_table(
    proposed_df: pd.DataFrame,
    baseline_dfs: Dict[str, pd.DataFrame],
    metric_cols: List[str] = None,
    family_size: int = 12,
) -> pd.DataFrame:
    """
    Generate comprehensive statistical comparison table across all 12 baselines.
    """
    if metric_cols is None:
        metric_cols = ["dice_mean", "lvef_ae_percent", "lvedv_ae_ml", "lvesv_ae_ml"]

    records = []
    for base_name, base_df in baseline_dfs.items():
        # Match patients by patient_id
        merged = pd.merge(proposed_df, base_df, on="patient_id", suffixes=("_prop", "_base"))
        for m in metric_cols:
            col_prop = f"{m}_prop"
            col_base = f"{m}_base"
            if col_prop in merged.columns and col_base in merged.columns:
                res = run_paired_comparison(
                    merged[col_prop].tolist(),
                    merged[col_base].tolist(),
                    family_size=family_size,
                    metric_name=m,
                )
                res["baseline_model"] = base_name
                records.append(res)

    return pd.DataFrame(records)
