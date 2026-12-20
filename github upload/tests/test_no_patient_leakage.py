"""
Unit Tests: Strict Zero Patient Leakage Guarantee
"""

import unittest
import sys
import os

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.data.patient_splits import get_default_splits, verify_patient_splits


class TestNoPatientLeakage(unittest.TestCase):
    def test_pairwise_disjoint_cohorts(self):
        splits = get_default_splits()
        train_s = set(splits["train"])
        val_s = set(splits["val"])
        test_s = set(splits["test"])

        self.assertEqual(len(train_s.intersection(val_s)), 0)
        self.assertEqual(len(train_s.intersection(test_s)), 0)
        self.assertEqual(len(val_s.intersection(test_s)), 0)

        # Confirm all 150 unique IDs
        all_patients = train_s.union(val_s).union(test_s)
        self.assertEqual(len(all_patients), 150)

    def test_strict_verification_pass(self):
        splits = get_default_splits()
        valid, msg = verify_patient_splits(splits)
        self.assertTrue(valid)


if __name__ == "__main__":
    unittest.main()
