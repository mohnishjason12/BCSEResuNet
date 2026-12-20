"""
Unit Tests: Atomic Checkpoint Saving and Resume
"""

import unittest
import sys
import os
import shutil
import torch

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.models.registry import build_model
from src.training.checkpoint_manager import CheckpointManager


class TestCheckpointResume(unittest.TestCase):
    def setUp(self):
        self.test_dir = os.path.join(PROJECT_ROOT, "experiments", ".test_checkpoints")
        os.makedirs(self.test_dir, exist_ok=True)

    def tearDown(self):
        if os.path.exists(self.test_dir):
            shutil.rmtree(self.test_dir)

    def test_save_and_load_checkpoint(self):
        model = build_model("unet", features=[16, 32, 64, 128, 256])
        opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
        scaler = torch.amp.GradScaler("cpu", enabled=False)

        mgr = CheckpointManager(self.test_dir, "test_unet")
        mgr.save_checkpoint(
            model=model,
            optimizer=opt,
            scheduler=None,
            scaler=scaler,
            epoch=5,
            best_metric=0.885,
            early_stopping_state={"counter": 0},
            config={"lr": 1e-4},
            is_best=True,
        )

        # Perturb model weights
        with torch.no_grad():
            for p in model.parameters():
                p.add_(1.0)

        # Restore from checkpoint
        new_model = build_model("unet", features=[16, 32, 64, 128, 256])
        loaded = mgr.load_latest_checkpoint(new_model)

        self.assertIsNotNone(loaded)
        self.assertEqual(loaded["epoch"], 5)
        self.assertEqual(loaded["best_metric"], 0.885)


if __name__ == "__main__":
    unittest.main()
