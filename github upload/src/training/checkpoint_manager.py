"""
Atomic Checkpoint Management and Integrity Verification
Guarantees safe state persistence across resumable Kaggle GPU sessions.
"""

import os
import random
import numpy as np
import torch
from typing import Dict, Any, Optional


class CheckpointManager:
    """
    Manages atomic writing and loading of model checkpoints with RNG state preservation.
    """
    def __init__(self, checkpoints_root: str, model_name: str):
        self.model_name = model_name
        self.latest_dir = os.path.join(checkpoints_root, "latest")
        self.best_dir = os.path.join(checkpoints_root, "best")
        os.makedirs(self.latest_dir, exist_ok=True)
        os.makedirs(self.best_dir, exist_ok=True)

        self.latest_path = os.path.join(self.latest_dir, f"{model_name}_latest.pt")
        self.best_path = os.path.join(self.best_dir, f"{model_name}_best.pt")

    @staticmethod
    def capture_rng_states() -> Dict[str, Any]:
        """Capture all random number generator states."""
        return {
            "python_rng": random.getstate(),
            "numpy_rng": np.random.get_state(),
            "torch_cpu_rng": torch.get_rng_state(),
            "torch_cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        }

    @staticmethod
    def restore_rng_states(states: Dict[str, Any]) -> None:
        """Restore all random number generator states."""
        if not states:
            return
        try:
            if states.get("python_rng") is not None:
                random.setstate(states["python_rng"])
            if states.get("numpy_rng") is not None:
                np.random.set_state(states["numpy_rng"])
            if states.get("torch_cpu_rng") is not None:
                cpu_rng = states["torch_cpu_rng"]
                if isinstance(cpu_rng, torch.Tensor):
                    cpu_rng = cpu_rng.cpu().to(torch.uint8)
                torch.set_rng_state(cpu_rng)
            if states.get("torch_cuda_rng") is not None and torch.cuda.is_available():
                cuda_rngs = states["torch_cuda_rng"]
                if isinstance(cuda_rngs, list):
                    cuda_rngs = [t.cpu().to(torch.uint8) if isinstance(t, torch.Tensor) else t for t in cuda_rngs]
                elif isinstance(cuda_rngs, torch.Tensor):
                    cuda_rngs = cuda_rngs.cpu().to(torch.uint8)
                torch.cuda.set_rng_state_all(cuda_rngs)
        except Exception as e:
            print(f"[CheckpointManager] Non-fatal RNG state notice: {e}")

    def verify_checkpoint(self, path: str) -> bool:
        """Verify checkpoint file exists and can be loaded by PyTorch."""
        if not os.path.isfile(path) or os.path.getsize(path) == 0:
            return False
        try:
            ckpt = torch.load(path, map_location="cpu", weights_only=False)
            required_keys = ["model_state", "epoch", "best_metric"]
            return all(k in ckpt for k in required_keys)
        except Exception:
            return False

    def save_checkpoint(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: Any,
        scaler: Any,
        epoch: int,
        best_metric: float,
        early_stopping_state: Dict[str, Any],
        config: Dict[str, Any],
        is_best: bool = False,
    ) -> None:
        """Atomically save checkpoint using a temporary file and replace."""
        state = {
            "model_name": self.model_name,
            "epoch": epoch,
            "best_metric": best_metric,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict() if scheduler else None,
            "scaler_state": scaler.state_dict() if scaler else None,
            "early_stopping_state": early_stopping_state,
            "rng_states": self.capture_rng_states(),
            "config": config,
        }

        # 1. Save latest checkpoint atomically
        tmp_latest = f"{self.latest_path}.tmp"
        torch.save(state, tmp_latest)
        if self.verify_checkpoint(tmp_latest):
            os.replace(tmp_latest, self.latest_path)
        else:
            if os.path.exists(tmp_latest):
                os.remove(tmp_latest)
            raise IOError(f"Failed checkpoint verification on {tmp_latest}")

        # 2. If new best metric, save best checkpoint atomically
        if is_best:
            tmp_best = f"{self.best_path}.tmp"
            torch.save(state, tmp_best)
            if self.verify_checkpoint(tmp_best):
                os.replace(tmp_best, self.best_path)
            else:
                if os.path.exists(tmp_best):
                    os.remove(tmp_best)
                raise IOError(f"Failed checkpoint verification on {tmp_best}")

    def load_latest_checkpoint(
        self,
        model: torch.nn.Module,
        optimizer: Optional[torch.optim.Optimizer] = None,
        scheduler: Optional[Any] = None,
        scaler: Optional[Any] = None,
        device: str = "cpu",
    ) -> Optional[Dict[str, Any]]:
        """Load latest valid checkpoint if available."""
        if not os.path.exists(self.latest_path) or not self.verify_checkpoint(self.latest_path):
            return None

        ckpt = torch.load(self.latest_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        model.to(device)

        if optimizer and ckpt.get("optimizer_state"):
            optimizer.load_state_dict(ckpt["optimizer_state"])
        if scheduler and ckpt.get("scheduler_state"):
            scheduler.load_state_dict(ckpt["scheduler_state"])
        if scaler and ckpt.get("scaler_state"):
            scaler.load_state_dict(ckpt["scaler_state"])

        self.restore_rng_states(ckpt.get("rng_states", {}))

        return {
            "epoch": ckpt["epoch"],
            "best_metric": ckpt["best_metric"],
            "early_stopping_state": ckpt.get("early_stopping_state", {}),
            "config": ckpt.get("config", {}),
        }

    def load_best_checkpoint(
        self,
        model: torch.nn.Module,
        device: str = "cpu",
    ) -> bool:
        """Load weights from best validation checkpoint."""
        if not os.path.exists(self.best_path) or not self.verify_checkpoint(self.best_path):
            # Fallback to latest
            if os.path.exists(self.latest_path) and self.verify_checkpoint(self.latest_path):
                ckpt = torch.load(self.latest_path, map_location="cpu", weights_only=False)
                model.load_state_dict(ckpt["model_state"])
                model.to(device)
                return True
            return False

        ckpt = torch.load(self.best_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        model.to(device)
        return True
