"""
Reference Cardiac Biomarker Computation
Calculates clinical ground-truth biomarkers (EDV, ESV, SV, EF) directly
from annotated 3D short-axis stacks and physical voxel spacing.
"""

from typing import Dict, Any
import numpy as np


def compute_structure_volume_ml(mask_3d: np.ndarray, label_id: int, voxel_volume_ml: float) -> float:
    """
    Compute physical volume in mL for a specific anatomical label.
    V = N_voxels * voxel_volume_ml
    """
    voxel_count = int(np.sum(np.rint(mask_3d) == label_id))
    return float(voxel_count * voxel_volume_ml)


def compute_patient_reference_biomarkers(
    ed_mask: np.ndarray,
    es_mask: np.ndarray,
    ed_voxel_volume_ml: float,
    es_voxel_volume_ml: float,
    lv_label: int = 3,
    rv_label: int = 1,
    myo_label: int = 2,
) -> Dict[str, float]:
    """
    Compute reference clinical biomarkers for a patient given 3D ED and ES ground-truth masks.
    Classes: 1=RV, 2=MYO, 3=LV.
    Returns:
        dict containing LVEDV, LVESV, LVSV, LVEF, RVEDV, RVESV, RVSV, RVEF, MYO_EDV, MYO_ESV.
    """
    lvedv = compute_structure_volume_ml(ed_mask, lv_label, ed_voxel_volume_ml)
    lvesv = compute_structure_volume_ml(es_mask, lv_label, es_voxel_volume_ml)
    lvsv = lvedv - lvesv
    lvef = ((lvedv - lvesv) / (lvedv + 1e-4)) * 100.0

    rvedv = compute_structure_volume_ml(ed_mask, rv_label, ed_voxel_volume_ml)
    rvesv = compute_structure_volume_ml(es_mask, rv_label, es_voxel_volume_ml)
    rvsv = rvedv - rvesv
    rvef = ((rvedv - rvesv) / (rvedv + 1e-4)) * 100.0

    myo_edv = compute_structure_volume_ml(ed_mask, myo_label, ed_voxel_volume_ml)
    myo_esv = compute_structure_volume_ml(es_mask, myo_label, es_voxel_volume_ml)

    return {
        "lvedv_ml": round(lvedv, 3),
        "lvesv_ml": round(lvesv, 3),
        "lvsv_ml": round(lvsv, 3),
        "lvef_percent": round(lvef, 3),
        "rvedv_ml": round(rvedv, 3),
        "rvesv_ml": round(rvesv, 3),
        "rvsv_ml": round(rvsv, 3),
        "rvef_percent": round(rvef, 3),
        "myo_edv_ml": round(myo_edv, 3),
        "myo_esv_ml": round(myo_esv, 3),
    }
