"""
Figure 4 & Figure 7: Uncertainty-Error Correlation and Ablation/Robustness Plots
"""

import os
from typing import List, Dict, Any
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats


def generate_uncertainty_scatter_plot(
    uncertainties: List[float],
    abs_ef_errors: List[float],
    output_path: str,
    method_name: str = "Proposed Model",
) -> None:
    """Figure 4: Scatter plot of patient-level uncertainty vs absolute EF error with linear regression."""
    u = np.asarray(uncertainties, dtype=np.float64)
    e = np.asarray(abs_ef_errors, dtype=np.float64)

    fig, ax = plt.subplots(figsize=(8, 6), dpi=300)

    # Scatter points
    ax.scatter(u, e, color="#8e44ad", alpha=0.75, edgecolors="k", s=55, label="Test Patients (N=50)")

    # Linear regression fit
    slope, intercept, r_val, p_val, _ = stats.linregress(u, e)
    s_rho, s_p = stats.spearmanr(u, e)

    line_x = np.linspace(np.min(u), np.max(u), 100)
    line_y = slope * line_x + intercept
    ax.plot(line_x, line_y, color="#2c3e50", lw=2, linestyle="-", label=f"Fit (y = {slope:.2f}x + {intercept:.2f})")

    corr_text = f"Pearson r = {r_val:.3f} (p = {p_val:.3e})\nSpearman \u03c1 = {s_rho:.3f} (p = {s_p:.3e})"
    ax.text(
        0.05, 0.90, corr_text, transform=ax.transAxes,
        fontsize=9.5, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.5", fc="#f4ecf7", ec="#8e44ad", lw=1)
    )

    ax.set_title(f"Figure 4: Patient Uncertainty vs. Absolute EF Error ({method_name})", fontsize=11, fontweight="bold")
    ax.set_xlabel("Patient-Level Aggregated Uncertainty", fontsize=10)
    ax.set_ylabel("Absolute LVEF Error (% points)", fontsize=10)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="lower right", frameon=True, fontsize=9)

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved Figure 4 to {output_path}")


def generate_ablation_plot(
    ablation_df: pd.DataFrame,
    output_path: str,
) -> None:
    """Figure 7: Dual-axis bar/line chart displaying Mean Dice and EF MAE across ablation stages."""
    fig, ax1 = plt.subplots(figsize=(10, 5.5), dpi=300)

    variants = ablation_df["variant"].tolist()
    dices = ablation_df["mean_dice"].tolist()
    ef_maes = ablation_df["ef_mae"].tolist()

    x = np.arange(len(variants))
    width = 0.35

    # Bar for Dice
    rects1 = ax1.bar(x - width / 2, dices, width, label="Mean Dice", color="#2980b9", alpha=0.85)
    ax1.set_ylabel("Foreground Mean Dice", color="#2980b9", fontsize=10, fontweight="bold")
    ax1.tick_params(axis="y", labelcolor="#2980b9")
    ax1.set_ylim([0.7, 1.0])

    # Secondary axis for EF MAE
    ax2 = ax1.twinx()
    rects2 = ax2.bar(x + width / 2, ef_maes, width, label="EF MAE (%)", color="#e74c3c", alpha=0.85)
    ax2.set_ylabel("LVEF MAE (% points)", color="#e74c3c", fontsize=10, fontweight="bold")
    ax2.tick_params(axis="y", labelcolor="#e74c3c")
    ax2.set_ylim([0.0, max(ef_maes) * 1.3])

    ax1.set_xticks(x)
    ax1.set_xticklabels(variants, rotation=15, ha="right", fontsize=9, fontweight="bold")
    ax1.set_title("Figure 7: Ablation Study - Component Impact on Segmentation and Biomarkers", fontsize=11, fontweight="bold")
    ax1.grid(True, linestyle=":", alpha=0.4)

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved Figure 7 to {output_path}")
