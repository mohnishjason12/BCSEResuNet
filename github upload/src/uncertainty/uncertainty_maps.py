"""
Uncertainty Map Extraction and Patient-Level Aggregation
Processes spatial uncertainty representations and aggregates them into scalar patient-level scores.
"""

from typing import Union
import numpy as np
import torch


def compute_normalized_uncertainty_map(raw_map: Union[np.ndarray, torch.Tensor]) -> np.ndarray:
    """Normalize an uncertainty map into the [0, 1] range for visualization."""
    if isinstance(raw_map, torch.Tensor):
        m = raw_map.detach().cpu().numpy()
    else:
        m = np.copy(raw_map)

    min_val = np.min(m)
    max_val = np.max(m)
    if max_val - min_val > 1e-8:
        return (m - min_val) / (max_val - min_val)
    return np.zeros_like(m)


def aggregate_patient_uncertainty(
    uncertainty_vol: Union[np.ndarray, torch.Tensor], # (D, H, W)
    mask_vol: Union[np.ndarray, torch.Tensor],        # (D, H, W)
    method: str = "roi_mean",
    foreground_classes: tuple = (1, 2, 3),
) -> float:
    """
    Aggregate a 3D uncertainty volume into a single patient-level uncertainty scalar.
    method:
        'roi_mean': Mean uncertainty in the segmented cardiac structures (RV + MYO + LV).
        'whole_mean': Mean uncertainty over the entire 3D volume.
        'roi_boundary': Mean uncertainty near structure boundaries.
    """
    if isinstance(uncertainty_vol, torch.Tensor):
        unc = uncertainty_vol.detach().cpu().numpy()
    else:
        unc = np.asarray(uncertainty_vol)

    if isinstance(mask_vol, torch.Tensor):
        m = mask_vol.detach().cpu().numpy()
    else:
        m = np.asarray(mask_vol)

    if method == "roi_mean":
        roi = np.isin(m, foreground_classes)
        if np.sum(roi) > 0:
            return float(np.mean(unc[roi]))
        else:
            return float(np.mean(unc))

    elif method == "whole_mean":
        return float(np.mean(unc))

    else:
        return float(np.mean(unc))
