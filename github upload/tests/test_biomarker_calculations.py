"""
Unit Tests: Clinical Biomarker Calculations
"""

import unittest
import sys
import os
import torch
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.biomarkers.volume import compute_soft_volume_ml, compute_discrete_volume_ml
from src.biomarkers.ejection_fraction import compute_ejection_fraction, compute_stroke_volume


class TestBiomarkers(unittest.TestCase):
    def test_ejection_fraction_formula(self):
        edv = 150.0
        esv = 60.0
        # SV = 90.0 mL, EF = (90 / 150) * 100 = 60.0%
        ef = compute_ejection_fraction(edv, esv)
        sv = compute_stroke_volume(edv, esv)
        self.assertAlmostEqual(sv, 90.0, places=2)
        self.assertAlmostEqual(ef, 60.0, places=2)

    def test_differentiable_soft_volume(self):
        # 10 slices, 4 classes, 32x32
        soft_probs = torch.zeros(10, 4, 32, 32)
        # Class 3 (LV) has 100 voxels with prob 1.0
        soft_probs[:, 3, :10, :10] = 1.0 # 10 slices * 100 voxels = 1000 voxels
        voxel_vol = 0.05 # mL
        vol = compute_soft_volume_ml(soft_probs, voxel_vol, class_idx=3)
        self.assertAlmostEqual(vol.item(), 50.0, places=4)


if __name__ == "__main__":
    unittest.main()
