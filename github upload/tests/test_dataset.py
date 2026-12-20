"""
Unit Tests: Dataset Discovery and Loaders
"""

import unittest
import sys
import os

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


class TestDataset(unittest.TestCase):
    def test_database_discovery(self):
        db_root = find_acdc_database_root()
        self.assertTrue(os.path.isdir(db_root))

    def test_patient_count(self):
        db_root = find_acdc_database_root()
        patients = discover_all_patients(db_root)
        self.assertGreaterEqual(len(patients), 1)

    def test_sample_slice_dataset(self):
        db_root = find_acdc_database_root()
        patients = discover_all_patients(db_root)
        sample_records = [patients[list(patients.keys())[0]]]
        
        # Test eval mode (is_training=False)
        ds_val = ACDCSliceDataset(sample_records, target_size=(256, 256), is_training=False)
        self.assertGreater(len(ds_val), 0)
        s_val = ds_val[0]
        self.assertEqual(s_val["image"].shape, (1, 256, 256))
        self.assertEqual(s_val["mask"].shape, (256, 256))
        self.assertIn("voxel_volume_ml", s_val)

        # Test train mode (is_training=True)
        ds_train = ACDCSliceDataset(sample_records, target_size=(256, 256), is_training=True)
        s_train = ds_train[0]
        self.assertEqual(s_train["image"].shape, (1, 256, 256))
        self.assertEqual(s_train["mask"].shape, (256, 256))

    def test_sample_pair_and_3d_datasets(self):
        db_root = find_acdc_database_root()
        patients = discover_all_patients(db_root)
        sample_records = [patients[list(patients.keys())[0]]]

        ds_pair = ACDCPatientPairDataset(sample_records, is_training=True)
        self.assertGreater(len(ds_pair), 0)
        s_pair = ds_pair[0]
        self.assertIn("ed_images", s_pair)
        self.assertIn("es_images", s_pair)

        ds_3d = ACDC3DVolumeDataset(sample_records, is_training=True)
        self.assertGreater(len(ds_3d), 0)
        s_3d = ds_3d[0]
        self.assertEqual(s_3d["image"].shape, (1, 16, 256, 256))


if __name__ == "__main__":
    unittest.main()
