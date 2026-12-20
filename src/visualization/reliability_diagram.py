"""
Figure 6: 10-Bin Calibration / Reliability Diagram
Plots confidence calibration curves comparing baseline and proposed models against perfect calibration.
"""

import os
from typing import Dict, Any
import numpy as np
import matplotlib.pyplot as plt


def generate_reliability_diagram(
    baseline_rel_data: Dict[str, Any],
    proposed_rel_data: Dict[str, Any],
    output_path: str,
) -> None:
    """Generate side-by-side or overlaid 10-bin reliability curves with ECE scores."""
    fig, ax = plt.subplots(figsize=(7, 6), dpi=300)

    # Perfect calibration reference diagonal
    ax.plot([0, 1], [0, 1], "k--", lw=1.5, label="Perfect Calibration")

    # Baseline curve
    ax.plot(
        baseline_rel_data["bin_confs"],
        baseline_rel_data["bin_accs"],
        marker="s", color="#e74c3c", lw=2,
        label=f"Baseline U-Net (ECE = {baseline_rel_data['ece']:.4f})"
    )

    # Proposed curve
    ax.plot(
        proposed_rel_data["bin_confs"],
        proposed_rel_data["bin_accs"],
        marker="o", color="#2980b9", lw=2,
        label=f"Proposed Model (ECE = {proposed_rel_data['ece']:.4f})"
    )

    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.0])
    ax.set_xlabel("Mean Predicted Confidence", fontsize=10)
    ax.set_ylabel("Empirical Accuracy", fontsize=10)
    ax.set_title("Figure 6: 10-Bin Calibration Reliability Diagram", fontsize=12, fontweight="bold")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="lower right", frameon=True, fontsize=9)

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved Figure 6 to {output_path}")
