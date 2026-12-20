"""
Patient-Level Biomarker Evaluation
Computes clinical biomarker predictions and errors against ground truth.
"""

from typing import Dict, Any
import numpy as np
import torch

from src.biomarkers.volume import compute_discrete_volume_ml
from src.biomarkers.ejection_fraction import compute_ejection_fraction, compute_stroke_volume


def compute_patient_biomarker_metrics(
    pred_ed_mask: np.ndarray, # (D, H, W)
    pred_es_mask: np.ndarray, # (D, H, W)
    ref_ed_mask: np.ndarray,
    ref_es_mask: np.ndarray,
    ed_voxel_volume_ml: float,
    es_voxel_volume_ml: float,
    patient_id: str = "unknown",
) -> Dict[str, Any]:
    """
    Compute comprehensive clinical biomarker comparison for a patient.
    Classes: 1=RV, 2=MYO, 3=LV.
    """
    # Predicted LV biomarkers
    pred_lvedv = compute_discrete_volume_ml(pred_ed_mask, ed_voxel_volume_ml, class_idx=3)
    pred_lvesv = compute_discrete_volume_ml(pred_es_mask, es_voxel_volume_ml, class_idx=3)
    pred_lvsv = compute_stroke_volume(pred_lvedv, pred_lvesv)
    pred_lvef = compute_ejection_fraction(pred_lvedv, pred_lvesv)

    # Reference LV biomarkers
    ref_lvedv = compute_discrete_volume_ml(ref_ed_mask, ed_voxel_volume_ml, class_idx=3)
    ref_lvesv = compute_discrete_volume_ml(ref_es_mask, es_voxel_volume_ml, class_idx=3)
    ref_lvsv = compute_stroke_volume(ref_lvedv, ref_lvesv)
    ref_lvef = compute_ejection_fraction(ref_lvedv, ref_lvesv)

    # Absolute errors & bias
    lvedv_ae = abs(pred_lvedv - ref_lvedv)
    lvesv_ae = abs(pred_lvesv - ref_lvesv)
    lvef_ae = abs(pred_lvef - ref_lvef)
    lvef_bias = pred_lvef - ref_lvef

    return {
        "patient_id": patient_id,
        "pred_lvedv_ml": round(pred_lvedv, 2),
        "ref_lvedv_ml": round(ref_lvedv, 2),
        "lvedv_ae_ml": round(lvedv_ae, 2),
        "pred_lvesv_ml": round(pred_lvesv, 2),
        "ref_lvesv_ml": round(ref_lvesv, 2),
        "lvesv_ae_ml": round(lvesv_ae, 2),
        "pred_lvef_percent": round(pred_lvef, 2),
        "ref_lvef_percent": round(ref_lvef, 2),
        "lvef_ae_percent": round(lvef_ae, 2),
        "lvef_bias_percent": round(lvef_bias, 2),
        "pred_lvsv_ml": round(pred_lvsv, 2),
        "ref_lvsv_ml": round(ref_lvsv, 2),
    }
