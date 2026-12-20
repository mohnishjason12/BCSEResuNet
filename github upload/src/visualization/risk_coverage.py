"""
Risk-Coverage Curve for Selective Prediction
Visualizes clinical error reduction as uncertain patients are selectively referred.
"""

import os
from typing import Tuple
import numpy as np
import matplotlib.pyplot as plt


def generate_risk_coverage_plot(
    coverages: np.ndarray,
    risks: np.ndarray,
    output_path: str,
    method_name: str = "Proposed Model",
) -> None:
    """Generate Risk-Coverage curve for selective patient referral."""
    fig, ax = plt.subplots(figsize=(8, 5.5), dpi=300)

    ax.plot(coverages * 100.0, risks, color="#2c3e50", lw=2.2, label=f"{method_name} Risk Curve")

    # Mark key operating points: 100%, 95%, 90%, 80%
    for target_cov in [1.0, 0.95, 0.90, 0.80]:
        idx = np.argmin(np.abs(coverages - target_cov))
        c_val = coverages[idx] * 100.0
        r_val = risks[idx]
        ax.plot(c_val, r_val, marker="o", markersize=8, color="#e74c3c")
        ax.annotate(
            f"{c_val:.0f}% Cov: {r_val:.2f}% MAE",
            (c_val, r_val),
            textcoords="offset points",
            xytext=(-20, 10),
            fontsize=8.5,
            fontweight="bold",
            color="#c0392b",
        )

    ax.set_title("Selective Prediction: Risk-Coverage Curve", fontsize=12, fontweight="bold")
    ax.set_xlabel("Patient Retention Coverage (%)", fontsize=10)
    ax.set_ylabel("Remaining LVEF MAE (% points)", fontsize=10)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="upper left", frameon=True, fontsize=9)

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved Risk-Coverage curve to {output_path}")
