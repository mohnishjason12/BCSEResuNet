"""
Patient Cohort Splitting and Verification
Enforces strict 80 / 20 / 50 patient partitioning with programmatic zero-leakage verification.
"""

import json
import os
from typing import Dict, List, Tuple


def get_patient_ids_in_range(start_idx: int, end_idx: int) -> List[str]:
    """Generate zero-padded patient IDs: e.g. patient001 to patient080."""
    return [f"patient{i:03d}" for i in range(start_idx, end_idx + 1)]


def get_default_splits() -> Dict[str, List[str]]:
    """
    Returns the exact 80/20/50 patient split:
    Train: patient001 - patient080 (80 patients)
    Val:   patient081 - patient100 (20 patients)
    Test:  patient101 - patient150 (50 patients)
    """
    return {
        "train": get_patient_ids_in_range(1, 80),
        "val": get_patient_ids_in_range(81, 100),
        "test": get_patient_ids_in_range(101, 150),
    }


def verify_patient_splits(splits: Dict[str, List[str]]) -> Tuple[bool, str]:
    """
    Validate that splits satisfy exact count requirements and zero-patient overlap.
    """
    train_set = set(splits.get("train", []))
    val_set = set(splits.get("val", []))
    test_set = set(splits.get("test", []))

    if len(train_set) != 80:
        return False, f"Train set must contain 80 patients, found {len(train_set)}"
    if len(val_set) != 20:
        return False, f"Val set must contain 20 patients, found {len(val_set)}"
    if len(test_set) != 50:
        return False, f"Test set must contain 50 patients, found {len(test_set)}"

    # Check overlaps
    train_val_overlap = train_set.intersection(val_set)
    train_test_overlap = train_set.intersection(test_set)
    val_test_overlap = val_set.intersection(test_set)

    if train_val_overlap:
        return False, f"Leakage between Train and Val: {train_val_overlap}"
    if train_test_overlap:
        return False, f"Leakage between Train and Test: {train_test_overlap}"
    if val_test_overlap:
        return False, f"Leakage between Val and Test: {val_test_overlap}"

    total_patients = len(train_set) + len(val_set) + len(test_set)
    if total_patients != 150:
        return False, f"Total unique patients must be 150, got {total_patients}"

    return True, "Patient splits verified: 80 Train / 20 Val / 50 Test with zero leakage."


def save_split_manifest(output_path: str, splits: Dict[str, List[str]] = None) -> None:
    """Save the verified split manifest as a JSON file."""
    if splits is None:
        splits = get_default_splits()

    valid, msg = verify_patient_splits(splits)
    if not valid:
        raise ValueError(f"Cannot save invalid splits: {msg}")

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    manifest = {
        "verified": True,
        "counts": {
            "train": len(splits["train"]),
            "val": len(splits["val"]),
            "test": len(splits["test"]),
            "total": sum(len(v) for v in splits.values()),
        },
        "splits": splits,
    }
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)


def load_split_manifest(input_path: str) -> Dict[str, List[str]]:
    """Load and verify a saved split manifest."""
    with open(input_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    splits = manifest["splits"]
    valid, msg = verify_patient_splits(splits)
    if not valid:
        raise ValueError(f"Loaded split manifest failed validation: {msg}")
    return splits
