"""
Unit Tests: Loss Functions, Gradients, and Phase Monotonicity
"""

import unittest
import sys
import os
import torch

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.losses.segmentation_losses import SoftDiceLoss, BaselineSegmentationLoss
from src.losses.biomarker_loss import DifferentiableBiomarkerLoss
from src.losses.uncertainty_loss import AleatoricUncertaintyLoss
from src.losses.phase_consistency import PhaseConsistencyLoss, ProposedModelLoss


class TestLosses(unittest.TestCase):
    def test_baseline_segmentation_loss_gradients(self):
        logits = torch.randn(2, 4, 32, 32, requires_grad=True)
        targets = torch.randint(0, 4, (2, 32, 32))
        criterion = BaselineSegmentationLoss()
        loss = criterion(logits, targets)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertIsNotNone(logits.grad)
        self.assertFalse(torch.isnan(logits.grad).any())

    def test_biomarker_loss_finite(self):
        ed_p = torch.softmax(torch.randn(5, 4, 32, 32), dim=1)
        es_p = torch.softmax(torch.randn(5, 4, 32, 32), dim=1)
        ed_gt = torch.randint(0, 4, (5, 32, 32))
        es_gt = torch.randint(0, 4, (5, 32, 32))
        crit = DifferentiableBiomarkerLoss()
        loss = crit(ed_p, es_p, 0.02, 0.02, ed_gt, es_gt)
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(loss.item(), 0.0)

    def test_phase_consistency_penalty(self):
        phase_crit = PhaseConsistencyLoss(tolerance_ml=5.0)
        # Normal physiological: EDV = 100 mL, ESV = 50 mL -> No penalty
        ed_p_norm = torch.zeros(1, 4, 10, 10)
        ed_p_norm[:, 3, :, :] = 1.0 # 100 voxels * 1.0 mL = 100 mL
        es_p_norm = torch.zeros(1, 4, 10, 10)
        es_p_norm[:, 3, :5, :] = 1.0 # 50 voxels * 1.0 mL = 50 mL
        p_loss_normal = phase_crit(ed_p_norm, es_p_norm, 1.0, 1.0)
        self.assertEqual(p_loss_normal.item(), 0.0)

        # Inversion violation: EDV = 50 mL, ESV = 100 mL -> Violation = 100 - 50 + 5 = 55.0
        p_loss_violation = phase_crit(es_p_norm, ed_p_norm, 1.0, 1.0)
        self.assertAlmostEqual(p_loss_violation.item(), 55.0, places=2)


if __name__ == "__main__":
    unittest.main()
