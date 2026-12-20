"""
Uncertainty Calibration and Reliability Analysis
Computes Expected Calibration Error (ECE), reliability diagrams, and temperature scaling
strictly fitted on the validation cohort.
"""

from typing import Dict, List, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim


def compute_ece(
    confidences: np.ndarray,
    accuracies: np.ndarray,
    num_bins: int = 10,
) -> Tuple[float, Dict[str, np.ndarray]]:
    """
    Compute Expected Calibration Error (ECE) across uniform confidence bins [0, 1].
    ECE = sum_{m=1}^M (|B_m| / N) * |acc(B_m) - conf(B_m)|
    """
    conf = np.clip(np.asarray(confidences).flatten(), 0.0, 1.0)
    acc = np.clip(np.asarray(accuracies).flatten(), 0.0, 1.0)

    bin_boundaries = np.linspace(0.0, 1.0, num_bins + 1)
    bin_lowers = bin_boundaries[:-1]
    bin_uppers = bin_boundaries[1:]

    ece = 0.0
    bin_confs = []
    bin_accs = []
    bin_counts = []

    n_samples = len(conf)

    for lower, upper in zip(bin_lowers, bin_uppers):
        in_bin = (conf > lower) & (conf <= upper)
        prop_in_bin = np.mean(in_bin)

        if prop_in_bin > 0:
            avg_acc = np.mean(acc[in_bin])
            avg_conf = np.mean(conf[in_bin])
            ece += np.abs(avg_acc - avg_conf) * prop_in_bin

            bin_confs.append(float(avg_conf))
            bin_accs.append(float(avg_acc))
            bin_counts.append(int(np.sum(in_bin)))
        else:
            bin_confs.append(float((lower + upper) / 2.0))
            bin_accs.append(0.0)
            bin_counts.append(0)

    reliability_data = {
        "bin_centers": (bin_lowers + bin_uppers) / 2.0,
        "bin_confs": np.array(bin_confs),
        "bin_accs": np.array(bin_accs),
        "bin_counts": np.array(bin_counts),
        "ece": float(ece),
    }

    return float(ece), reliability_data


class ModelWithTemperature(nn.Module):
    """
    Post-hoc Temperature Scaling to calibrate logits on validation set.
    """
    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model
        self.temperature = nn.Parameter(torch.ones(1) * 1.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.model(x)
        if isinstance(logits, tuple):
            logits = logits[0]
        return logits / self.temperature

    def fit_temperature(self, val_loader, device="cpu", max_iters=50):
        """Fit temperature parameter strictly on validation cohort using NLL."""
        self.model.eval()
        nll_criterion = nn.CrossEntropyLoss()
        optimizer = optim.LBFGS([self.temperature], lr=0.01, max_iter=max_iters)

        logits_list = []
        labels_list = []

        with torch.no_grad():
            for batch in val_loader:
                imgs = batch["image"].to(device)
                labels = batch["mask"].to(device)
                out = self.model(imgs)
                if isinstance(out, tuple):
                    out = out[0]
                logits_list.append(out)
                labels_list.append(labels)

        logits_all = torch.cat(logits_list, dim=0)
        labels_all = torch.cat(labels_list, dim=0)

        def eval_step():
            optimizer.zero_grad()
            loss = nll_criterion(logits_all / self.temperature, labels_all)
            loss.backward()
            return loss

        optimizer.step(eval_step)
        return float(self.temperature.item())
