"""
Figure 2: Multi-Panel Segmentation Comparison
Renders side-by-side comparison for a representative held-out test patient slice:
(a) Cardiac MRI Input, (b) Ground Truth, (c) Baseline U-Net, (d) Proposed Model.
"""

import os
from typing import Optional
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap


def generate_segmentation_comparison_figure(
    image_2d: np.ndarray,
    gt_mask_2d: np.ndarray,
    baseline_pred_2d: np.ndarray,
    proposed_pred_2d: np.ndarray,
    output_path: str,
    patient_id: str = "patient101",
    phase: str = "ED",
    slice_idx: int = 4,
) -> None:
    """Save 4-panel segmentation comparison graphic."""
    fig, axes = plt.subplots(1, 4, figsize=(18, 5), dpi=300)

    # Colormap: 0: Transparent, 1: RV (cyan/blue), 2: MYO (green), 3: LV (red)
    cmap_mask = ListedColormap(["#00000000", "#3498db", "#2ecc71", "#e74c3c"])

    # 1. Raw MRI
    axes[0].imshow(image_2d, cmap="gray")
    axes[0].set_title(f"Cardiac MRI ({patient_id} {phase} Sl.{slice_idx})", fontsize=11, fontweight="bold")
    axes[0].axis("off")

    # 2. Ground Truth
    axes[1].imshow(image_2d, cmap="gray")
    axes[1].imshow(gt_mask_2d, cmap=cmap_mask, alpha=0.6, vmin=0, vmax=3)
    axes[1].set_title("Ground Truth Annotations", fontsize=11, fontweight="bold")
    axes[1].axis("off")

    # 3. Baseline U-Net
    axes[2].imshow(image_2d, cmap="gray")
    axes[2].imshow(baseline_pred_2d, cmap=cmap_mask, alpha=0.6, vmin=0, vmax=3)
    axes[2].set_title("Baseline Standard U-Net", fontsize=11, fontweight="bold")
    axes[2].axis("off")

    # 4. Proposed Biomarker-Calibrated Model
    axes[3].imshow(image_2d, cmap="gray")
    axes[3].imshow(proposed_pred_2d, cmap=cmap_mask, alpha=0.6, vmin=0, vmax=3)
    axes[3].set_title("Proposed Biomarker SE-ResUNet", fontsize=11, fontweight="bold")
    axes[3].axis("off")

    # Legend patches
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor="#3498db", label="Right Ventricle (RV)"),
        Patch(facecolor="#2ecc71", label="Myocardium (MYO)"),
        Patch(facecolor="#e74c3c", label="Left Ventricle (LV)"),
    ]
    fig.legend(handles=legend_elements, loc="lower center", ncol=3, fontsize=10, frameon=True)

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    plt.tight_layout()
    plt.subplots_adjust(bottom=0.15)
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved Figure 2 to {output_path}")
