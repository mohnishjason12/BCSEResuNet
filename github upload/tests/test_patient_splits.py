"""
Unit Tests: Patient Splits Validation
"""

import unittest
import sys
import os

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.data.patient_splits import get_default_splits, verify_patient_splits


class TestPatientSplits(unittest.TestCase):
    def test_split_counts(self):
        splits = get_default_splits()
        self.assertEqual(len(splits["train"]), 80)
        self.assertEqual(len(splits["val"]), 20)
        self.assertEqual(len(splits["test"]), 50)

    def test_split_ranges(self):
        splits = get_default_splits()
        self.assertEqual(splits["train"][0], "patient001")
        self.assertEqual(splits["train"][-1], "patient080")
        self.assertEqual(splits["val"][0], "patient081")
        self.assertEqual(splits["val"][-1], "patient100")
        self.assertEqual(splits["test"][0], "patient101")
        self.assertEqual(splits["test"][-1], "patient150")

    def test_zero_leakage(self):
        splits = get_default_splits()
        valid, msg = verify_patient_splits(splits)
        self.assertTrue(valid, msg)


if __name__ == "__main__":
    unittest.main()
