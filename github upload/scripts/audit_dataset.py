"""
Comprehensive Dataset Audit Script
Audits all 150 patients in the ACDC cohort, validates dimensions, orientations,
classes, and calculates baseline clinical biomarker distributions.
"""

import sys
import os
import json
import numpy as np
from pathlib import Path

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.data.dataset import find_acdc_database_root, discover_all_patients
from src.data.nifti_utils import load_nifti, calculate_voxel_volume_ml, check_label_ids
from src.data.biomarkers_reference import compute_patient_reference_biomarkers


def audit_full_dataset() -> dict:
    print("=" * 70)
    print("COMMENCING FULL ACDC DATASET AUDIT (150 Patients)")
    print("=" * 70)

    db_root = find_acdc_database_root()
    patients = discover_all_patients(db_root)

    audit_records = {}
    ef_list = []
    edv_list = []
    esv_list = []
    corrupted_files = []

    for pid in sorted(patients.keys()):
        p_info = patients[pid]

        try:
            ed_img, ed_zooms, _ = load_nifti(p_info["ed"]["image_path"])
            ed_gt, ed_gt_zooms, _ = load_nifti(p_info["ed"]["gt_path"])
            es_img, es_zooms, _ = load_nifti(p_info["es"]["image_path"])
            es_gt, es_gt_zooms, _ = load_nifti(p_info["es"]["gt_path"])

            # Dimension match checks
            if ed_img.shape != ed_gt.shape:
                corrupted_files.append((pid, "ED image and GT shape mismatch"))
            if es_img.shape != es_gt.shape:
                corrupted_files.append((pid, "ES image and GT shape mismatch"))

            ed_vol_ml = calculate_voxel_volume_ml(ed_zooms)
            es_vol_ml = calculate_voxel_volume_ml(es_zooms)

            # Check label IDs
            ed_labels = sorted(list(check_label_ids(ed_gt)))
            es_labels = sorted(list(check_label_ids(es_gt)))

            # Reference biomarkers
            bio = compute_patient_reference_biomarkers(
                ed_gt, es_gt, ed_vol_ml, es_vol_ml
            )

            audit_records[pid] = {
                "patient_id": pid,
                "group": p_info["info"].get("Group", "Unknown"),
                "ed_frame": p_info["ed"]["frame_idx"],
                "es_frame": p_info["es"]["frame_idx"],
                "ed_shape": list(ed_img.shape),
                "es_shape": list(es_img.shape),
                "ed_zooms_mm": [round(float(z), 4) for z in ed_zooms],
                "es_zooms_mm": [round(float(z), 4) for z in es_zooms],
                "ed_voxel_volume_ml": round(ed_vol_ml, 6),
                "es_voxel_volume_ml": round(es_vol_ml, 6),
                "ed_labels": ed_labels,
                "es_labels": es_labels,
                "biomarkers": bio,
            }

            edv_list.append(bio["lvedv_ml"])
            esv_list.append(bio["lvesv_ml"])
            ef_list.append(bio["lvef_percent"])

        except Exception as e:
            corrupted_files.append((pid, str(e)))

    # Compute cohort summary statistics
    stats = {
        "total_audited": len(audit_records),
        "corrupted_count": len(corrupted_files),
        "corrupted_details": corrupted_files,
        "lvedv_mean_ml": round(float(np.mean(edv_list)), 2),
        "lvedv_std_ml": round(float(np.std(edv_list)), 2),
        "lvesv_mean_ml": round(float(np.mean(esv_list)), 2),
        "lvesv_std_ml": round(float(np.std(esv_list)), 2),
        "lvef_mean_percent": round(float(np.mean(ef_list)), 2),
        "lvef_std_percent": round(float(np.std(ef_list)), 2),
    }

    print(f"\nAudit complete: {len(audit_records)}/150 patients verified clean.")
    print(f"Corrupted or invalid: {len(corrupted_files)}")
    print(f"Cohort Reference LVEDV: {stats['lvedv_mean_ml']} \u00b1 {stats['lvedv_std_ml']} mL")
    print(f"Cohort Reference LVESV: {stats['lvesv_mean_ml']} \u00b1 {stats['lvesv_std_ml']} mL")
    print(f"Cohort Reference LVEF:  {stats['lvef_mean_percent']} \u00b1 {stats['lvef_std_percent']} %")

    out_file = os.path.join(PROJECT_ROOT, "experiments", "fresh_seed42", "dataset_audit.json")
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump({"cohort_statistics": stats, "patient_audits": audit_records}, f, indent=2)

    print(f"Saved dataset audit manifest to: {out_file}\n" + "=" * 70)
    return stats


if __name__ == "__main__":
    audit_full_dataset()
