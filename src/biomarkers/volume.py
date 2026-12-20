"""
Volume Computation Functions
Provides both differentiable (soft probability-based) and discrete (hard mask-based)
volume calculations using physical voxel spacing in milliliters (mL).
"""

from typing import Union
import torch
import numpy as np


def compute_soft_volume_ml(
    soft_probs: torch.Tensor,
    voxel_volume_ml: Union[float, torch.Tensor],
    class_idx: int = 3,
) -> torch.Tensor:
    """
    Differentiable volume calculation for a specific class (default LV = 3).
    soft_probs: Tensor of shape (N, C, H, W) or (C, H, W) representing softmax probabilities.
    voxel_volume_ml: physical volume per voxel in mL.
    Returns:
        Scalar Tensor representing total volume in mL across all slices.
    """
    if soft_probs.dim() == 4:
        # (N, C, H, W) -> sum across slices N and spatial dims H, W
        p_class = soft_probs[:, class_idx, :, :]
    elif soft_probs.dim() == 3:
        p_class = soft_probs[class_idx, :, :]
    else:
        raise ValueError(f"Expected 3D or 4D tensor for soft_probs, got {soft_probs.shape}")

    total_voxels = torch.sum(p_class)
    if not isinstance(voxel_volume_ml, torch.Tensor):
        voxel_vol_t = torch.tensor(voxel_volume_ml, dtype=soft_probs.dtype, device=soft_probs.device)
    else:
        voxel_vol_t = voxel_volume_ml.to(device=soft_probs.device, dtype=soft_probs.dtype)

    return total_voxels * voxel_vol_t


def compute_discrete_volume_ml(
    hard_mask: Union[np.ndarray, torch.Tensor],
    voxel_volume_ml: float,
    class_idx: int = 3,
) -> float:
    """
    Discrete (hard) volume calculation for evaluation.
    hard_mask: (N, H, W) or (H, W) array of integer class labels.
    """
    if isinstance(hard_mask, torch.Tensor):
        voxel_count = int(torch.sum(hard_mask == class_idx).item())
    else:
        voxel_count = int(np.sum(hard_mask == class_idx))
    return float(voxel_count * voxel_volume_ml)
