"""
Figure 1: Proposed Architecture Diagram Generator
Generates a publication-grade architectural schematic of the Dual-Head SE-ResUNet,
Aleatoric Uncertainty Head, Biomarker Loss, and MC Dropout Inference path.
"""

import os
import matplotlib.pyplot as plt
import matplotlib.patches as patches


def generate_architecture_figure(output_path: str) -> None:
    """Generate high-resolution architecture overview figure for publication."""
    fig, ax = plt.subplots(figsize=(14, 8), dpi=300)
    ax.axis("off")

    # Define color scheme
    c_enc = "#3498db"  # Blue
    c_se = "#e67e22"   # Orange
    c_dec = "#2ecc71"  # Green
    c_unc = "#9b59b6"  # Purple
    c_bio = "#e74c3c"  # Red
    c_box = "#ecf0f1"  # Grey background

    # Background canvas
    rect_main = patches.FancyBboxPatch(
        (0.02, 0.05), 0.96, 0.90, boxstyle="round,pad=0.02",
        fc="#fdfefe", ec="#bdc3c7", lw=1.5
    )
    ax.add_patch(rect_main)

    # Title
    ax.text(
        0.5, 0.92,
        "Figure 1: Biomarker-Calibrated Dual-Head SE-ResUNet Architecture",
        ha="center", va="center", fontsize=15, fontweight="bold", color="#2c3e50"
    )

    # Input Box
    ax.add_patch(patches.Rectangle((0.05, 0.65), 0.10, 0.16, fc=c_box, ec="#7f8c8d", lw=1.5))
    ax.text(0.10, 0.73, "Cardiac MRI\n(B, 1, 256, 256)\nED & ES Stacks", ha="center", va="center", fontsize=9, fontweight="bold")

    # Encoder Stages (Residual + SE)
    for i, ch in enumerate([32, 64, 128, 256]):
        x_pos = 0.20 + i * 0.08
        y_pos = 0.65 - i * 0.08
        ax.add_patch(patches.Rectangle((x_pos, y_pos), 0.065, 0.12, fc=c_enc, ec="#1f618d", lw=1.2))
        ax.text(x_pos + 0.0325, y_pos + 0.06, f"SE-ResEnc\nLevel {i+1}\n({ch}ch)", ha="center", va="center", fontsize=8, color="white", fontweight="bold")

    # Bottleneck
    ax.add_patch(patches.Rectangle((0.54, 0.33), 0.075, 0.12, fc=c_se, ec="#b9770e", lw=1.5))
    ax.text(0.5775, 0.39, "Bottleneck\n(512 ch)\n+ MC Drop", ha="center", va="center", fontsize=8, color="white", fontweight="bold")

    # Decoder Stages
    for i, ch in enumerate([256, 128, 64, 32]):
        x_pos = 0.64 + i * 0.075
        y_pos = 0.33 + i * 0.08
        ax.add_patch(patches.Rectangle((x_pos, y_pos), 0.065, 0.12, fc=c_dec, ec="#1e8449", lw=1.2))
        ax.text(x_pos + 0.0325, y_pos + 0.06, f"SE-ResDec\nLevel {4-i}\n({ch}ch)", ha="center", va="center", fontsize=8, color="white", fontweight="bold")

    # Head 1: Segmentation Head
    ax.add_patch(patches.Rectangle((0.68, 0.72), 0.12, 0.10, fc=c_dec, ec="#1e8449", lw=1.5))
    ax.text(0.74, 0.77, "Head 1: Segmentation\n(4 Classes: BG, RV, MYO, LV)", ha="center", va="center", fontsize=8, color="white", fontweight="bold")

    # Head 2: Aleatoric Head
    ax.add_patch(patches.Rectangle((0.68, 0.15), 0.12, 0.10, fc=c_unc, ec="#6c3483", lw=1.5))
    ax.text(0.74, 0.20, "Head 2: Aleatoric Var\nLog-Var s = log(\u03c3\u00b2)", ha="center", va="center", fontsize=8, color="white", fontweight="bold")

    # Biomarker Computation Block
    ax.add_patch(patches.Rectangle((0.83, 0.68), 0.13, 0.18, fc=c_bio, ec="#922b21", lw=1.5))
    ax.text(0.895, 0.77, "Differentiable Biomarkers\n\u2022 V_ED, V_ES (mL)\n\u2022 LVEF = (EDV-ESV)/EDV\n\u2022 Phase Constraint", ha="center", va="center", fontsize=8, color="white", fontweight="bold")

    # Loss Function Summary Block
    ax.add_patch(patches.Rectangle((0.15, 0.10), 0.45, 0.15, fc="#e8f8f5", ec="#16a085", lw=1.5))
    loss_text = (
        "Optimization Objective:\n"
        "L_total = L_seg_uncertainty + 0.1 * L_bio + 0.05 * L_phase\n"
        "where L_seg_unc = 0.5 * exp(-s) * L_base + 0.5 * s\n"
        "and L_phase = ReLU(ESV_pred - EDV_pred + 5.0 mL)"
    )
    ax.text(0.375, 0.175, loss_text, ha="center", va="center", fontsize=8.5, color="#117864", fontweight="bold")

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved Figure 1 to {output_path}")
