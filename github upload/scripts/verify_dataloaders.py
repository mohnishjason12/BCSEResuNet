"""
Verification Script: Dataset and DataLoader Batch Loading
Validates instantiation and batch loading across 2D slice, paired patient, and 3D volume datasets.
"""

import os
import sys
import torch
from torch.utils.data import DataLoader

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.data.dataset import (
    find_acdc_database_root,
    discover_all_patients,
    ACDCSliceDataset,
    ACDCPatientPairDataset,
    ACDC3DVolumeDataset,
)
from src.data.patient_splits import load_split_manifest, save_split_manifest


def verify_datasets(preferred_root: str = None):
    print("=" * 70)
    print("DATALOADER & DATASET INGESTION VERIFICATION")
    print("=" * 70)

    db_root = find_acdc_database_root(preferred_root)
    print(f"Target Database Root: {db_root}")

    all_discovered = discover_all_patients(db_root)
    print(f"Total Discovered Patients: {len(all_discovered)}")

    split_manifest_path = os.path.join(PROJECT_ROOT, "experiments", "fresh_seed42", "split_manifest.json")
    if not os.path.exists(split_manifest_path):
        save_split_manifest(split_manifest_path)
    splits = load_split_manifest(split_manifest_path)

    train_records = [all_discovered[pid] for pid in splits["train"] if pid in all_discovered]
    val_records = [all_discovered[pid] for pid in splits["val"] if pid in all_discovered]
    print(f"Cohort Split Counts -> Train Records: {len(train_records)}, Val Records: {len(val_records)}")

    # 1. 2D Slice Dataset (Train & Val)
    print("\n[1/3] Instantiating ACDCSliceDataset...")
    train_slice_ds = ACDCSliceDataset(train_records, target_size=(256, 256), is_training=True)
    val_slice_ds = ACDCSliceDataset(val_records, target_size=(256, 256), is_training=False)
    print(f"  • Train slice samples: {len(train_slice_ds)}")
    print(f"  • Val slice samples:   {len(val_slice_ds)}")

    train_slice_loader = DataLoader(train_slice_ds, batch_size=4, shuffle=True, num_workers=0)
    val_slice_loader = DataLoader(val_slice_ds, batch_size=4, shuffle=False, num_workers=0)

    batch_2d = next(iter(train_slice_loader))
    val_batch_2d = next(iter(val_slice_loader))

    assert batch_2d["image"].shape == (4, 1, 256, 256), f"Unexpected 2D image shape: {batch_2d['image'].shape}"
    assert batch_2d["mask"].shape == (4, 256, 256), f"Unexpected 2D mask shape: {batch_2d['mask'].shape}"
    assert batch_2d["image"].dtype == torch.float32, "2D Image should be float32"
    assert batch_2d["mask"].dtype == torch.int64, "2D Mask should be int64"
    unique_labels = torch.unique(batch_2d["mask"]).tolist()
    assert all(label in [0, 1, 2, 3] for label in unique_labels), f"Invalid label values: {unique_labels}"
    print(f"  ✓ Train 2D Slice Batch: Image shape={list(batch_2d['image'].shape)}, Mask shape={list(batch_2d['mask'].shape)}, Labels={unique_labels}")
    print(f"  ✓ Val 2D Slice Batch:   Image shape={list(val_batch_2d['image'].shape)}, Mask shape={list(val_batch_2d['mask'].shape)}")

    # 2. Paired Patient Dataset (Train & Val)
    print("\n[2/3] Instantiating ACDCPatientPairDataset...")
    train_pair_ds = ACDCPatientPairDataset(train_records, target_size=(256, 256), is_training=True)
    val_pair_ds = ACDCPatientPairDataset(val_records, target_size=(256, 256), is_training=False)
    print(f"  • Train pair samples: {len(train_pair_ds)}")
    print(f"  • Val pair samples:   {len(val_pair_ds)}")

    train_pair_loader = DataLoader(train_pair_ds, batch_size=1, shuffle=True, num_workers=0)
    batch_pair = next(iter(train_pair_loader))

    assert "ed_images" in batch_pair and "es_images" in batch_pair, "Missing ED/ES images"
    assert "ed_masks" in batch_pair and "es_masks" in batch_pair, "Missing ED/ES masks"
    print(f"  ✓ Paired Patient Batch: Patient={batch_pair['patient_id'][0]}, ED Slices={batch_pair['ed_images'].shape[1]}, ES Slices={batch_pair['es_images'].shape[1]}")

    # 3. 3D Volume Dataset (Train & Val)
    print("\n[3/3] Instantiating ACDC3DVolumeDataset...")
    train_3d_ds = ACDC3DVolumeDataset(train_records, target_size=(16, 256, 256), is_training=True)
    val_3d_ds = ACDC3DVolumeDataset(val_records, target_size=(16, 256, 256), is_training=False)
    print(f"  • Train 3D samples: {len(train_3d_ds)}")
    print(f"  • Val 3D samples:   {len(val_3d_ds)}")

    train_3d_loader = DataLoader(train_3d_ds, batch_size=2, shuffle=True, num_workers=0)
    batch_3d = next(iter(train_3d_loader))

    assert batch_3d["image"].shape == (2, 1, 16, 256, 256), f"Unexpected 3D image shape: {batch_3d['image'].shape}"
    assert batch_3d["mask"].shape == (2, 16, 256, 256), f"Unexpected 3D mask shape: {batch_3d['mask'].shape}"
    print(f"  ✓ 3D Volume Batch: Image shape={list(batch_3d['image'].shape)}, Mask shape={list(batch_3d['mask'].shape)}")

    print("\n" + "=" * 70)
    print("✅ ALL DATASETS & DATALOADERS VALIDATED SUCCESSFULLY.")
    print("=" * 70 + "\n")
    return True


if __name__ == "__main__":
    preferred = sys.argv[1] if len(sys.argv) > 1 else None
    success = verify_datasets(preferred)
    if not success:
        sys.exit(1)
