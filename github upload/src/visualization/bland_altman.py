"""
Figure 5: Bland-Altman Analysis Plot
Plots agreement between predicted and reference Left Ventricular Ejection Fraction (LVEF).
"""

import os
from typing import List
import numpy as np
import matplotlib.pyplot as plt


def generate_bland_altman_plot(
    predicted_ef: List[float],
    reference_ef: List[float],
    output_path: str,
    method_name: str = "Proposed Biomarker-Calibrated Model",
) -> None:
    """Generate publication-ready Bland-Altman agreement plot."""
    pred = np.asarray(predicted_ef, dtype=np.float64)
    ref = np.asarray(reference_ef, dtype=np.float64)

    means = (pred + ref) / 2.0
    diffs = pred - ref

    mean_bias = float(np.mean(diffs))
    std_diff = float(np.std(diffs, ddof=1)) if len(diffs) > 1 else 0.0

    loa_upper = mean_bias + 1.96 * std_diff
    loa_lower = mean_bias - 1.96 * std_diff

    fig, ax = plt.subplots(figsize=(8, 6), dpi=300)

    # Scatter points
    ax.scatter(means, diffs, color="#2980b9", alpha=0.75, edgecolors="k", s=50, label="Patients (N=50)")

    # Mean bias line
    ax.axhline(mean_bias, color="#c0392b", linestyle="-", lw=2, label=f"Mean Bias ({mean_bias:+.2f}%)")

    # 95% Limits of Agreement lines
    ax.axhline(loa_upper, color="#27ae60", linestyle="--", lw=1.8, label=f"+1.96 SD ({loa_upper:+.2f}%)")
    ax.axhline(loa_lower, color="#e67e22", linestyle="--", lw=1.8, label=f"-1.96 SD ({loa_lower:+.2f}%)")

    ax.set_title(f"Figure 5: Bland-Altman Plot of LVEF ({method_name})", fontsize=12, fontweight="bold")
    ax.set_xlabel("Mean LVEF: (Predicted + Reference) / 2 (%)", fontsize=10)
    ax.set_ylabel("Difference: Predicted - Reference LVEF (%)", fontsize=10)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="upper right", frameon=True, fontsize=9)

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved Figure 5 to {output_path}")
