"""
Figure 3: Uncertainty Map Overlaid on Cardiac MRI
Visualizes spatial predictive entropy and boundary uncertainty on anatomical MRI slices.
"""

import os
import numpy as np
import matplotlib.pyplot as plt


def generate_uncertainty_overlay_figure(
    image_2d: np.ndarray,
    uncertainty_map_2d: np.ndarray,
    output_path: str,
    patient_id: str = "patient101",
    phase: str = "ED",
    slice_idx: int = 4,
) -> None:
    """Generate 3-panel uncertainty figure: (MRI, Uncertainty Heatmap, Overlay)."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), dpi=300)

    # 1. Anatomical MRI
    axes[0].imshow(image_2d, cmap="gray")
    axes[0].set_title(f"Input Cardiac MRI ({patient_id})", fontsize=11, fontweight="bold")
    axes[0].axis("off")

    # 2. Predictive Uncertainty Heatmap
    im_u = axes[1].imshow(uncertainty_map_2d, cmap="magma")
    axes[1].set_title("Predictive Uncertainty (Entropy)", fontsize=11, fontweight="bold")
    axes[1].axis("off")
    fig.colorbar(im_u, ax=axes[1], fraction=0.046, pad=0.04)

    # 3. Alpha-blended Overlay
    axes[2].imshow(image_2d, cmap="gray")
    axes[2].imshow(uncertainty_map_2d, cmap="magma", alpha=0.5)
    axes[2].set_title("Boundary Uncertainty Overlay", fontsize=11, fontweight="bold")
    axes[2].axis("off")

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved Figure 3 to {output_path}")
