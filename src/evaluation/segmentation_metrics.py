"""
Volumetric Segmentation Metrics with Physical Spatial Units
Calculates multi-class Dice, HD95 (in mm), and ASSD (in mm) with safe empty-mask handling.
"""

from typing import Dict, Tuple, Optional
import numpy as np

try:
    from medpy.metric.binary import hd95 as medpy_hd95, assd as medpy_assd
    MEDPY_AVAILABLE = True
except ImportError:
    MEDPY_AVAILABLE = False


def compute_dice_score(pred_binary: np.ndarray, gt_binary: np.ndarray) -> float:
    """Compute binary Dice coefficient."""
    p = (pred_binary > 0).astype(bool)
    g = (gt_binary > 0).astype(bool)

    intersection = np.sum(p & g)
    total = np.sum(p) + np.sum(g)

    if total == 0:
        return 1.0 # Both empty -> perfect agreement
    return float((2.0 * intersection) / total)


def compute_iou_score(pred_binary: np.ndarray, gt_binary: np.ndarray) -> float:
    """Compute Jaccard Index / Intersection over Union (IoU)."""
    p = (pred_binary > 0).astype(bool)
    g = (gt_binary > 0).astype(bool)

    intersection = np.sum(p & g)
    union = np.sum(p | g)

    if union == 0:
        return 1.0
    return float(intersection / union)


def compute_sensitivity(pred_binary: np.ndarray, gt_binary: np.ndarray) -> float:
    """Compute Sensitivity / Recall (True Positive Rate)."""
    p = (pred_binary > 0).astype(bool)
    g = (gt_binary > 0).astype(bool)

    tp = np.sum(p & g)
    fn = np.sum(~p & g)

    if (tp + fn) == 0:
        return 1.0
    return float(tp / (tp + fn))


def compute_specificity(pred_binary: np.ndarray, gt_binary: np.ndarray) -> float:
    """Compute Specificity (True Negative Rate)."""
    p = (pred_binary > 0).astype(bool)
    g = (gt_binary > 0).astype(bool)

    tn = np.sum(~p & ~g)
    fp = np.sum(p & ~g)

    if (tn + fp) == 0:
        return 1.0
    return float(tn / (tn + fp))



def compute_hd95_mm(
    pred_binary: np.ndarray,
    gt_binary: np.ndarray,
    voxel_spacing_mm: Tuple[float, float, float],
    default_penalty_mm: float = 100.0,
) -> float:
    """
    Compute 95th percentile Hausdorff Distance in physical millimeters (mm).
    Handles empty masks safely without crashing.
    """
    p = (pred_binary > 0).astype(bool)
    g = (gt_binary > 0).astype(bool)

    # Empty mask checks
    p_sum = np.sum(p)
    g_sum = np.sum(g)

    if p_sum == 0 and g_sum == 0:
        return 0.0
    if p_sum == 0 or g_sum == 0:
        return float(default_penalty_mm)

    if MEDPY_AVAILABLE:
        try:
            return float(medpy_hd95(p, g, voxelspacing=voxel_spacing_mm))
        except Exception:
            return float(default_penalty_mm)
    else:
        # Fallback approximation using boundary coordinates and voxel spacing
        try:
            from scipy.ndimage import distance_transform_edt
            dt_g = distance_transform_edt(~g, sampling=voxel_spacing_mm)
            dt_p = distance_transform_edt(~p, sampling=voxel_spacing_mm)
            dists_p_to_g = dt_g[p]
            dists_g_to_p = dt_p[g]
            all_dists = np.concatenate([dists_p_to_g, dists_g_to_p])
            return float(np.percentile(all_dists, 95))
        except Exception:
            return float(default_penalty_mm)


def compute_assd_mm(
    pred_binary: np.ndarray,
    gt_binary: np.ndarray,
    voxel_spacing_mm: Tuple[float, float, float],
    default_penalty_mm: float = 50.0,
) -> float:
    """Compute Average Symmetric Surface Distance in physical millimeters (mm)."""
    p = (pred_binary > 0).astype(bool)
    g = (gt_binary > 0).astype(bool)

    if np.sum(p) == 0 and np.sum(g) == 0:
        return 0.0
    if np.sum(p) == 0 or np.sum(g) == 0:
        return float(default_penalty_mm)

    if MEDPY_AVAILABLE:
        try:
            return float(medpy_assd(p, g, voxelspacing=voxel_spacing_mm))
        except Exception:
            return float(default_penalty_mm)
    else:
        return float(default_penalty_mm)


def compute_patient_segmentation_metrics(
    pred_vol: np.ndarray, # (D, H, W)
    gt_vol: np.ndarray,   # (D, H, W)
    voxel_spacing_mm: Tuple[float, float, float],
    classes: Dict[int, str] = None,
) -> Dict[str, float]:
    """
    Compute Dice, IoU, HD95, Sensitivity, and Specificity across cardiac structures:
    1: RV, 2: MYO, 3: LV.
    """
    if classes is None:
        classes = {1: "rv", 2: "myo", 3: "lv"}

    metrics = {}
    dices = []
    ious = []
    hd95s = []
    sensitivities = []
    specificities = []

    for c_id, c_name in classes.items():
        p_bin = (pred_vol == c_id)
        g_bin = (gt_vol == c_id)

        d = compute_dice_score(p_bin, g_bin)
        iou = compute_iou_score(p_bin, g_bin)
        hd = compute_hd95_mm(p_bin, g_bin, voxel_spacing_mm)
        sens = compute_sensitivity(p_bin, g_bin)
        spec = compute_specificity(p_bin, g_bin)

        metrics[f"dice_{c_name}"] = round(d, 4)
        metrics[f"iou_{c_name}"] = round(iou, 4)
        metrics[f"hd95_{c_name}_mm"] = round(hd, 2)
        metrics[f"sens_{c_name}"] = round(sens, 4)
        metrics[f"spec_{c_name}"] = round(spec, 4)

        dices.append(d)
        ious.append(iou)
        hd95s.append(hd)
        sensitivities.append(sens)
        specificities.append(spec)

    metrics["dice_mean"] = round(float(np.mean(dices)), 4)
    metrics["iou_mean"] = round(float(np.mean(ious)), 4)
    metrics["hd95_mean_mm"] = round(float(np.mean(hd95s)), 2)
    metrics["sens_mean"] = round(float(np.mean(sensitivities)), 4)
    metrics["spec_mean"] = round(float(np.mean(specificities)), 4)

    return metrics

