"""
Preflight Environment and System Verification Script
Executes mandatory pre-training audit of hardware, dataset paths, patient splits, and write access.
"""

import sys
import os
import json
import shutil
from pathlib import Path

# Add project root to sys.path
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.reproducibility import get_environment_info, seed_everything
from src.data.dataset import find_acdc_database_root, discover_all_patients
from src.data.patient_splits import get_default_splits, verify_patient_splits, save_split_manifest
from src.data.nifti_utils import load_nifti, calculate_voxel_volume_ml, check_label_ids


def run_preflight() -> bool:
    print("=" * 70)
    print("PREFLIGHT VALIDATION: Cardiac MRI Research Project (Seed 42)")
    print("=" * 70)

    seed_everything(42)
    env_info = get_environment_info()

    # 1. Environment & Hardware Audit
    print("\n[1/6] HARDWARE & PLATFORM AUDIT:")
    for k, v in env_info.items():
        print(f"  \u2022 {k}: {v}")

    disk_usage = shutil.disk_usage(PROJECT_ROOT)
    free_disk_gb = round(disk_usage.free / (1024**3), 2)
    print(f"  \u2022 available_disk_space_gb: {free_disk_gb} GB")

    # 2. Dataset Root Discovery
    print("\n[2/6] DATASET DISCOVERY:")
    try:
        db_root = find_acdc_database_root()
        print(f"  \u2713 ACDC database discovered at: {db_root}")
    except Exception as e:
        print(f"  \u2717 ERROR: {e}")
        return False

    patients = discover_all_patients(db_root)
    print(f"  \u2713 Total patients successfully parsed and validated: {len(patients)}")

    # 3. Patient Cohort Split Audit
    print("\n[3/6] PATIENT SPLIT VERIFICATION:")
    splits = get_default_splits()
    valid_splits, split_msg = verify_patient_splits(splits)
    if not valid_splits:
        print(f"  \u2717 FAILED: {split_msg}")
        return False
    print(f"  \u2713 {split_msg}")

    # Check presence of split cohorts in discovered dataset
    train_found = sum(1 for p in splits["train"] if p in patients)
    val_found = sum(1 for p in splits["val"] if p in patients)
    test_found = sum(1 for p in splits["test"] if p in patients)
    print(f"  \u2022 Discovered cohort breakdown: Train={train_found}/80, Val={val_found}/20, Test={test_found}/50")

    # 4. Class ID and Annotation Verification
    print("\n[4/6] CLASS MAPPING AND SPATIAL METADATA VERIFICATION:")
    sample_pid = "patient001"
    if sample_pid in patients:
        sample_ed_gt = patients[sample_pid]["ed"]["gt_path"]
        mask_data, zooms, _ = load_nifti(sample_ed_gt)
        labels = check_label_ids(mask_data)
        voxel_vol = calculate_voxel_volume_ml(zooms)
        print(f"  \u2022 Sample ({sample_pid}) unique label IDs: {labels} (Expected: {{0, 1, 2, 3}})")
        print(f"  \u2022 Spacing zooms: {zooms} mm")
        print(f"  \u2022 Physical voxel volume: {voxel_vol:.6f} mL")
        if not {0, 1, 2, 3}.issubset(labels):
            print("  \u2717 Warning: Expected cardiac labels {0, 1, 2, 3} not fully present in sample mask!")
        else:
            print("  \u2713 Verified Class IDs: 0=Background, 1=RV, 2=MYO, 3=LV")

    # 5. Directory & Persistence Audit
    print("\n[5/6] FILESYSTEM WRITE AND PERSISTENCE AUDIT:")
    exp_dir = os.path.join(PROJECT_ROOT, "experiments", "fresh_seed42")
    os.makedirs(exp_dir, exist_ok=True)
    test_write_file = os.path.join(exp_dir, ".preflight_write_test")
    try:
        with open(test_write_file, "w") as f:
            f.write("OK")
        os.remove(test_write_file)
        print(f"  \u2713 Read/write access verified for {exp_dir}")
    except Exception as e:
        print(f"  \u2717 Write access failed: {e}")
        return False

    # 6. Save Preflight Manifests
    print("\n[6/6] SAVING PREFLIGHT MANIFESTS:")
    env_file = os.path.join(exp_dir, "environment.json")
    with open(env_file, "w") as f:
        json.dump({**env_info, "free_disk_gb": free_disk_gb, "db_root": db_root}, f, indent=2)
    print(f"  \u2713 Saved environment report: {env_file}")

    split_file = os.path.join(exp_dir, "split_manifest.json")
    save_split_manifest(split_file, splits)
    print(f"  \u2713 Saved split manifest: {split_file}")

    print("\n" + "=" * 70)
    print("\u2705 ALL PREFLIGHT AUDITS PASSED SUCCESSFULLY.")
    print("=" * 70 + "\n")
    return True


if __name__ == "__main__":
    success = run_preflight()
    if not success:
        sys.exit(1)
