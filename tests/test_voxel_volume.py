"""
Unit Tests: Physical Voxel Volume Calculation
"""

import unittest
import sys
import os

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.data.nifti_utils import calculate_voxel_volume_ml


class TestVoxelVolume(unittest.TestCase):
    def test_voxel_volume_cube_10mm(self):
        # 10mm x 10mm x 10mm = 1000 mm^3 = 1.0 mL
        zooms = (10.0, 10.0, 10.0)
        vol_ml = calculate_voxel_volume_ml(zooms)
        self.assertAlmostEqual(vol_ml, 1.0, places=5)

    def test_voxel_volume_clinical_spacing(self):
        # Clinical spacing: 1.5625mm x 1.5625mm x 10.0mm = 24.4140625 mm^3 = 0.024414 mL
        zooms = (1.5625, 1.5625, 10.0)
        vol_ml = calculate_voxel_volume_ml(zooms)
        self.assertAlmostEqual(vol_ml, 0.0244140625, places=6)


if __name__ == "__main__":
    unittest.main()
