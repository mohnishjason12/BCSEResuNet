"""
Patient Split Generation Script
Generates and validates the canonical 80/20/50 patient split manifests.
"""

import sys
import os

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.data.patient_splits import save_split_manifest, get_default_splits, verify_patient_splits


def main():
    splits = get_default_splits()
    valid, msg = verify_patient_splits(splits)
    if not valid:
        print(f"Error: {msg}")
        sys.exit(1)

    out_paths = [
        os.path.join(PROJECT_ROOT, "experiments", "fresh_seed42", "split_manifest.json"),
        os.path.join(PROJECT_ROOT, "data", "splits", "split_manifest.json"),
    ]

    for p in out_paths:
        save_split_manifest(p, splits)
        print(f"Saved verified split manifest to: {p}")


if __name__ == "__main__":
    main()
