"""
Unit Tests: Uncertainty Quantification and Calibration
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

from src.models.proposed_biomarker import ProposedBiomarkerNet
from src.uncertainty.mc_dropout import run_mc_dropout_inference
from src.uncertainty.calibration import compute_ece
from src.uncertainty.selective_prediction import compute_uncertainty_error_correlations


class TestUncertainty(unittest.TestCase):
    def test_mc_dropout_stochastic_passes(self):
        model = ProposedBiomarkerNet(in_channels=1, out_channels=4, features=[16, 32, 64, 128, 256])
        x = torch.randn(1, 1, 64, 64)
        res = run_mc_dropout_inference(model, x, num_samples=3, is_proposed=True)

        self.assertIn("mean_probs", res)
        self.assertIn("predictive_entropy", res)
        self.assertIn("epistemic_var", res)
        self.assertIn("aleatoric_var", res)
        self.assertEqual(res["mean_probs"].shape, (1, 4, 64, 64))
        self.assertEqual(res["predictive_entropy"].shape, (1, 64, 64))

    def test_ece_computation(self):
        confidences = np.array([0.9, 0.8, 0.7, 0.6, 0.5])
        accuracies = np.array([1, 1, 1, 0, 0])
        ece, rel_dict = compute_ece(confidences, accuracies, num_bins=5)
        self.assertGreaterEqual(ece, 0.0)
        self.assertLessEqual(ece, 1.0)
        self.assertEqual(len(rel_dict["bin_confs"]), 5)

    def test_correlation_calculation(self):
        u = [0.1, 0.2, 0.3, 0.4, 0.5]
        e = [1.0, 2.0, 3.0, 4.0, 5.0]
        corrs = compute_uncertainty_error_correlations(u, e)
        self.assertAlmostEqual(corrs["pearson_r"], 1.0, places=4)
        self.assertAlmostEqual(corrs["spearman_rho"], 1.0, places=4)


if __name__ == "__main__":
    unittest.main()
