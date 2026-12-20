"""
Unit Tests: Model Shape and Forward Pass Integrity
"""

import unittest
import sys
import os
import torch

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.models.registry import build_model


class TestModelShapes(unittest.TestCase):
    def test_2d_unet_shape(self):
        m = build_model("unet")
        x = torch.randn(1, 1, 64, 64)
        out = m(x)
        self.assertEqual(out.shape, (1, 4, 64, 64))

    def test_proposed_biomarker_shape(self):
        m = build_model("proposed_biomarker", features=[16, 32, 64, 128, 256])
        x = torch.randn(1, 1, 64, 64)
        logits, log_var = m(x)
        self.assertEqual(logits.shape, (1, 4, 64, 64))
        self.assertEqual(log_var.shape, (1, 1, 64, 64))


if __name__ == "__main__":
    unittest.main()
