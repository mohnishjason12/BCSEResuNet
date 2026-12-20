"""
Full Held-Out Test Evaluation Pipeline
Evaluates a model across all 50 held-out test patients (patient101 to patient150),
reconstructing predictions in physical space and computing clinical biomarkers.
"""

import os
import json
import yaml
from typing import Dict, Any, List
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from src.models.registry import build_model
from src.training.checkpoint_manager import CheckpointManager
from src.data.dataset import discover_all_patients, ACDCPatientPairDataset, load_nifti
from src.data.preprocessing import restore_prediction_to_orig_size
from src.evaluation.segmentation_metrics import compute_patient_segmentation_metrics
from src.biomarkers.patient_metrics import compute_patient_biomarker_metrics
from src.uncertainty.uncertainty_maps import aggregate_patient_uncertainty


def evaluate_test_cohort(
    model_name: str,
    project_root: str,
    db_root: str,
    device: str = "cuda",
) -> Dict[str, Any]:
    """
    Run full patient-level evaluation on the 50 test patients.
    """
    exp_dir = os.path.join(project_root, "experiments", "fresh_seed42")
    metrics_dir = os.path.join(exp_dir, "metrics")
    preds_dir = os.path.join(exp_dir, "predictions", model_name)
    os.makedirs(metrics_dir, exist_ok=True)
    os.makedirs(preds_dir, exist_ok=True)

    # 1. Load Model Config & Weights
    config_path = os.path.join(project_root, "configs", "models", f"{model_name}.yaml")
    with open(config_path, "r") as f:
        model_cfg = yaml.safe_load(f)

    model = build_model(model_name).to(device)
    ckpt_mgr = CheckpointManager(os.path.join(exp_dir, "checkpoints"), model_name)
    loaded = ckpt_mgr.load_best_checkpoint(model, device=device)
    if not loaded:
        print(f"[{model_name}] Warning: No valid checkpoint found. Evaluating initialized weights.")

    model.eval()
    is_proposed = (model_name == "proposed_biomarker")
    is_3d = (model_cfg.get("dimension") == "3D")

    # 2. Discover test patients
    all_patients = discover_all_patients(db_root)
    test_pids = [f"patient{i:03d}" for i in range(101, 151)]
    test_records = [all_patients[pid] for pid in test_pids if pid in all_patients]

    patient_results = []
    all_confidences = []
    all_accuracies = []

    for rec in test_records:
        pid = rec["patient_id"]

        # Load raw ED & ES NIfTI data
        ed_vol, ed_zooms, _ = load_nifti(rec["ed"]["image_path"])
        ed_gt, _, _ = load_nifti(rec["ed"]["gt_path"])
        ed_voxel_vol = float(np.prod(ed_zooms)) / 1000.0

        es_vol, es_zooms, _ = load_nifti(rec["es"]["image_path"])
        es_gt, _, _ = load_nifti(rec["es"]["gt_path"])
        es_voxel_vol = float(np.prod(es_zooms)) / 1000.0

        num_ed_slices = ed_vol.shape[2]
        num_es_slices = es_vol.shape[2]

        pred_ed_stack = []
        pred_es_stack = []
        ed_unc_stack = []
        es_unc_stack = []

        if is_3d:
            # 3D model inference
            from src.data.preprocessing import normalize_intensity, resize_volume_3d
            for phase, raw_vol, pred_stack in [("ed", ed_vol, pred_ed_stack), ("es", es_vol, pred_es_stack)]:
                vol_dhw = np.transpose(raw_vol, (2, 0, 1))
                norm_v = normalize_intensity(vol_dhw)
                proc_v, _, orig_shape = resize_volume_3d(norm_v, target_size=(16, 256, 256))
                t_in = torch.from_numpy(proc_v).float().unsqueeze(0).unsqueeze(0).to(device)
                with torch.no_grad():
                    logits_3d = model(t_in) # (1, 4, 16, 256, 256)
                # Resample back to original (D, H, W)
                restored_3d = F.interpolate(logits_3d, size=orig_shape, mode="trilinear", align_corners=False)
                pred_vol = torch.argmax(restored_3d.squeeze(0), dim=0).cpu().numpy() # (D, H, W)
                # Transpose back to (H, W, D)
                pred_hwd = np.transpose(pred_vol, (1, 2, 0))
                pred_stack.append(pred_hwd)

            pred_ed_3d = pred_ed_stack[0]
            pred_es_3d = pred_es_stack[0]
            patient_uncertainty = 0.0

        else:
            # 2D slice inference
            from src.data.preprocessing import normalize_intensity, resize_or_pad_2d

            for phase, raw_vol, gt_vol, pred_stack, unc_stack in [
                ("ed", ed_vol, ed_gt, pred_ed_stack, ed_unc_stack),
                ("es", es_vol, es_gt, pred_es_stack, es_unc_stack),
            ]:
                num_s = raw_vol.shape[2]
                for s in range(num_s):
                    sl = normalize_intensity(raw_vol[:, :, s])
                    p_sl, _, orig_shape = resize_or_pad_2d(sl, (256, 256))
                    t_in = torch.from_numpy(p_sl).float().unsqueeze(0).unsqueeze(0).to(device)

                    if is_proposed:
                        # Stochastic MC Dropout (T=10)
                        mc_res = model.predict_mc_dropout(t_in, num_samples=10)
                        probs = mc_res["mean_probs"].squeeze(0).cpu().numpy() # (4, 256, 256)
                        entropy = mc_res["predictive_entropy"].squeeze(0).cpu().numpy() # (256, 256)
                        # Restore to original slice shape
                        restored_probs = restore_prediction_to_orig_size(probs, orig_shape)
                        restored_entropy = restore_prediction_to_orig_size(
                            entropy[np.newaxis, ...], orig_shape
                        )[0]
                        pred_mask = np.argmax(restored_probs, axis=0)
                        pred_stack.append(pred_mask)
                        unc_stack.append(restored_entropy)
                    else:
                        with torch.no_grad():
                            logits = model(t_in)
                            probs = F.softmax(logits, dim=1).squeeze(0).cpu().numpy()
                        restored_probs = restore_prediction_to_orig_size(probs, orig_shape)
                        pred_mask = np.argmax(restored_probs, axis=0)
                        pred_stack.append(pred_mask)
                        # Standard confidence = 1.0 - max_p
                        max_p = np.max(restored_probs, axis=0)
                        unc_stack.append(1.0 - max_p)

            pred_ed_3d = np.stack(pred_ed_stack, axis=2) # (H, W, D)
            pred_es_3d = np.stack(pred_es_stack, axis=2)
            unc_ed_3d = np.stack(ed_unc_stack, axis=2)
            unc_es_3d = np.stack(es_unc_stack, axis=2)

            # Combined patient uncertainty
            combined_unc = 0.5 * (
                aggregate_patient_uncertainty(unc_ed_3d, pred_ed_3d) +
                aggregate_patient_uncertainty(unc_es_3d, pred_es_3d)
            )
            patient_uncertainty = float(combined_unc)

        # 3. Compute Metrics
        ed_seg = compute_patient_segmentation_metrics(pred_ed_3d, ed_gt, ed_zooms)
        es_seg = compute_patient_segmentation_metrics(pred_es_3d, es_gt, es_zooms)
        mean_seg = {
            "dice_lv": (ed_seg["dice_lv"] + es_seg["dice_lv"]) / 2.0,
            "dice_rv": (ed_seg["dice_rv"] + es_seg["dice_rv"]) / 2.0,
            "dice_myo": (ed_seg["dice_myo"] + es_seg["dice_myo"]) / 2.0,
            "dice_mean": (ed_seg["dice_mean"] + es_seg["dice_mean"]) / 2.0,
            "iou_lv": (ed_seg["iou_lv"] + es_seg["iou_lv"]) / 2.0,
            "iou_rv": (ed_seg["iou_rv"] + es_seg["iou_rv"]) / 2.0,
            "iou_myo": (ed_seg["iou_myo"] + es_seg["iou_myo"]) / 2.0,
            "iou_mean": (ed_seg["iou_mean"] + es_seg["iou_mean"]) / 2.0,
            "hd95_lv": (ed_seg["hd95_lv_mm"] + es_seg["hd95_lv_mm"]) / 2.0,
            "hd95_rv": (ed_seg["hd95_rv_mm"] + es_seg["hd95_rv_mm"]) / 2.0,
            "hd95_myo": (ed_seg["hd95_myo_mm"] + es_seg["hd95_myo_mm"]) / 2.0,
            "hd95_mean": (ed_seg["hd95_mean_mm"] + es_seg["hd95_mean_mm"]) / 2.0,
            "sens_mean": (ed_seg["sens_mean"] + es_seg["sens_mean"]) / 2.0,
            "spec_mean": (ed_seg["spec_mean"] + es_seg["spec_mean"]) / 2.0,
        }

        bio_metrics = compute_patient_biomarker_metrics(
            pred_ed_mask=pred_ed_3d,
            pred_es_mask=pred_es_3d,
            ref_ed_mask=ed_gt,
            ref_es_mask=es_gt,
            ed_voxel_volume_ml=ed_voxel_vol,
            es_voxel_volume_ml=es_voxel_vol,
            patient_id=pid,
        )

        patient_rec = {
            "patient_id": pid,
            "patient_uncertainty": patient_uncertainty,
            **mean_seg,
            **bio_metrics,
        }
        patient_results.append(patient_rec)

    # 4. Save Patient Results DataFrame
    df_results = pd.DataFrame(patient_results)
    csv_path = os.path.join(metrics_dir, f"{model_name}_patient_metrics.csv")
    df_results.to_csv(csv_path, index=False)

    # 5. Cohort Summary
    summary = {
        "model_name": model_name,
        "sample_size": len(df_results),
        "mean_dice_lv": round(float(df_results["dice_lv"].mean()), 4),
        "mean_dice_rv": round(float(df_results["dice_rv"].mean()), 4),
        "mean_dice_myo": round(float(df_results["dice_myo"].mean()), 4),
        "mean_dice_foreground": round(float(df_results["dice_mean"].mean()), 4),
        "mean_iou_foreground": round(float(df_results["iou_mean"].mean()), 4),
        "mean_sensitivity": round(float(df_results["sens_mean"].mean()), 4),
        "mean_specificity": round(float(df_results["spec_mean"].mean()), 4),
        "mean_hd95_lv": round(float(df_results["hd95_lv"].mean()), 2),
        "mean_hd95_rv": round(float(df_results["hd95_rv"].mean()), 2),
        "mean_hd95_myo": round(float(df_results["hd95_myo"].mean()), 2),
        "mean_hd95": round(float(df_results["hd95_mean"].mean()), 2),
        "edv_mae_ml": round(float(df_results["lvedv_ae_ml"].mean()), 2),
        "esv_mae_ml": round(float(df_results["lvesv_ae_ml"].mean()), 2),
        "ef_mae_percent": round(float(df_results["lvef_ae_percent"].mean()), 2),
        "ef_mean_bias_percent": round(float(df_results["lvef_bias_percent"].mean()), 2),
    }

    json_path = os.path.join(metrics_dir, f"{model_name}_summary.json")
    with open(json_path, "w") as f:
        json.dump(summary, f, indent=2)

    print(
        f"[{model_name}] Eval Complete (N=50) | Dice: {summary['mean_dice_foreground']:.4f} | "
        f"EF MAE: {summary['ef_mae_percent']:.2f}% | EDV MAE: {summary['edv_mae_ml']:.2f}mL"
    )

    return summary
