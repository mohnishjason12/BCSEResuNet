"""
Standalone Inference and Clinical Biomarker Pipeline
Loads a trained model checkpoint and performs segmentation, uncertainty quantification,
and clinical biomarker extraction for new patient NIfTI scans.
"""

import sys
import os
import argparse
import numpy as np
import torch
import torch.nn.functional as F

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.models.registry import build_model
from src.data.nifti_utils import load_nifti, calculate_voxel_volume_ml
from src.data.preprocessing import normalize_intensity, resize_or_pad_2d, restore_prediction_to_orig_size
from src.biomarkers.volume import compute_discrete_volume_ml
from src.biomarkers.ejection_fraction import compute_ejection_fraction, compute_stroke_volume


def run_patient_inference(
    ed_nii_path: str,
    es_nii_path: str,
    model_name: str = "proposed_biomarker",
    checkpoint_path: str = None,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
    mc_samples: int = 10,
) -> dict:
    # 1. Load model
    model = build_model(model_name).to(device)
    if checkpoint_path and os.path.exists(checkpoint_path):
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        print(f"Loaded checkpoint from {checkpoint_path}")
    model.eval()

    # 2. Process ED and ES scans
    ed_img_vol, ed_zooms, _ = load_nifti(ed_nii_path)
    es_img_vol, es_zooms, _ = load_nifti(es_nii_path)

    ed_voxel_ml = calculate_voxel_volume_ml(ed_zooms)
    es_voxel_ml = calculate_voxel_volume_ml(es_zooms)

    def segment_stack(img_vol):
        pred_stack = []
        unc_stack = []
        for s in range(img_vol.shape[2]):
            sl = normalize_intensity(img_vol[:, :, s])
            p_sl, _, orig_shape = resize_or_pad_2d(sl, (256, 256))
            t_in = torch.from_numpy(p_sl).float().unsqueeze(0).unsqueeze(0).to(device)

            if model_name == "proposed_biomarker":
                mc_res = model.predict_mc_dropout(t_in, num_samples=mc_samples)
                probs = mc_res["mean_probs"].squeeze(0).cpu().numpy()
                entropy = mc_res["predictive_entropy"].squeeze(0).cpu().numpy()
                restored_p = restore_prediction_to_orig_size(probs, orig_shape)
                restored_u = restore_prediction_to_orig_size(entropy[np.newaxis, ...], orig_shape)[0]
                pred_mask = np.argmax(restored_p, axis=0)
                pred_stack.append(pred_mask)
                unc_stack.append(restored_u)
            else:
                with torch.no_grad():
                    logits = model(t_in)
                    probs = F.softmax(logits, dim=1).squeeze(0).cpu().numpy()
                restored_p = restore_prediction_to_orig_size(probs, orig_shape)
                pred_mask = np.argmax(restored_p, axis=0)
                pred_stack.append(pred_mask)
                unc_stack.append(1.0 - np.max(restored_p, axis=0))

        return np.stack(pred_stack, axis=2), np.stack(unc_stack, axis=2)

    pred_ed_3d, unc_ed_3d = segment_stack(ed_img_vol)
    pred_es_3d, unc_es_3d = segment_stack(es_img_vol)

    # 3. Calculate clinical biomarkers
    lvedv = compute_discrete_volume_ml(pred_ed_3d, ed_voxel_ml, class_idx=3)
    lvesv = compute_discrete_volume_ml(pred_es_3d, es_voxel_ml, class_idx=3)
    lvsv = compute_stroke_volume(lvedv, lvesv)
    lvef = compute_ejection_fraction(lvedv, lvesv)

    rvedv = compute_discrete_volume_ml(pred_ed_3d, ed_voxel_ml, class_idx=1)
    rvesv = compute_discrete_volume_ml(pred_es_3d, es_voxel_ml, class_idx=1)
    rvef = compute_ejection_fraction(rvedv, rvesv)

    from src.uncertainty.uncertainty_maps import aggregate_patient_uncertainty
    patient_uncertainty = 0.5 * (
        aggregate_patient_uncertainty(unc_ed_3d, pred_ed_3d) +
        aggregate_patient_uncertainty(unc_es_3d, pred_es_3d)
    )

    results = {
        "lvedv_ml": round(lvedv, 2),
        "lvesv_ml": round(lvesv, 2),
        "lvsv_ml": round(lvsv, 2),
        "lvef_percent": round(lvef, 2),
        "rvedv_ml": round(rvedv, 2),
        "rvesv_ml": round(rvesv, 2),
        "rvef_percent": round(rvef, 2),
        "patient_uncertainty": round(patient_uncertainty, 4),
        "referral_recommended": bool(patient_uncertainty > 0.69), # Top 10% uncertainty threshold
    }

    print("\n--- Clinical Inference Results ---")
    for k, v in results.items():
        print(f"  {k}: {v}")

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ed", type=str, required=True, help="Path to ED NIfTI image")
    parser.add_argument("--es", type=str, required=True, help="Path to ES NIfTI image")
    parser.add_argument("--ckpt", type=str, default=None, help="Path to model checkpoint")
    args = parser.parse_args()

    run_patient_inference(args.ed, args.es, checkpoint_path=args.ckpt)
