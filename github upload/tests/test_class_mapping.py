"""
Unit Tests: Class ID Mapping and Anatomical Semantics
"""

import unittest
import sys
import os

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.data.dataset import find_acdc_database_root, discover_all_patients
from src.data.nifti_utils import load_nifti, check_label_ids


class TestClassMapping(unittest.TestCase):
    def test_canonical_class_labels(self):
        db_root = find_acdc_database_root()
        patients = discover_all_patients(db_root)
        self.assertIn("patient001", patients)

        sample_gt = patients["patient001"]["ed"]["gt_path"]
        data, _, _ = load_nifti(sample_gt)
        labels = check_label_ids(data)

        # Expected classes: 0 (BG), 1 (RV), 2 (MYO), 3 (LV)
        self.assertEqual(labels, {0, 1, 2, 3})


if __name__ == "__main__":
    unittest.main()
