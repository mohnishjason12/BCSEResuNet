"""
Early Stopping Logic
Tracks validation metric performance with configurable patience and delta.
"""

from typing import Dict, Any, Optional


class EarlyStopping:
    def __init__(
        self,
        patience: int = 15,
        min_delta: float = 1e-4,
        mode: str = "max",
        min_epochs: int = 60,
        burn_in_epochs: Optional[int] = None,
        **kwargs,
    ):
        if burn_in_epochs is not None:
            min_epochs = burn_in_epochs
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.min_epochs = min_epochs
        self.burn_in_epochs = min_epochs
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.best_epoch = 0

    def step(self, current_score: float, epoch: int) -> bool:
        """
        Evaluate current metric.
        Returns:
            is_best (bool): True if current score improved upon best_score.
        """
        if self.best_score is None:
            self.best_score = current_score
            self.best_epoch = epoch
            return True

        if self.mode == "max":
            improved = current_score > (self.best_score + self.min_delta)
        else:
            improved = current_score < (self.best_score - self.min_delta)

        if improved:
            self.best_score = current_score
            self.best_epoch = epoch
            self.counter = 0
            return True
        else:
            # Patience countdown only begins from min_epochs (epoch 60) onward
            if epoch >= self.min_epochs:
                self.counter += 1
                if self.counter >= self.patience:
                    self.early_stop = True
            else:
                self.counter = 0
            return False

    def state_dict(self) -> Dict[str, Any]:
        return {
            "counter": self.counter,
            "best_score": self.best_score,
            "best_epoch": self.best_epoch,
            "early_stop": self.early_stop,
            "patience": self.patience,
            "mode": self.mode,
            "min_epochs": self.min_epochs,
            "burn_in_epochs": self.burn_in_epochs,
        }

    def load_state_dict(self, state: Dict[str, Any], current_epoch: Optional[int] = None) -> None:
        self.best_score = state.get("best_score", None)
        self.best_epoch = state.get("best_epoch", 0)
        self.mode = state.get("mode", self.mode)
        # Note: We intentionally preserve self.patience (15) and self.min_epochs (60)
        # from __init__ so that stale checkpoint values (e.g. 25) do not override the new policy.

        # Determine last completed epoch
        if current_epoch is not None:
            last_epoch = current_epoch
        else:
            last_epoch = state.get("epoch", self.best_epoch + state.get("counter", 0))

        # Re-evaluate counter under min_epochs policy
        if last_epoch < self.min_epochs:
            self.counter = 0
            self.early_stop = False
        else:
            effective_start = max(self.min_epochs - 1, self.best_epoch)
            self.counter = max(0, last_epoch - effective_start)
            self.early_stop = (self.counter >= self.patience)


