"""
Aleatoric Uncertainty Attenuation Loss
Implements heteroscedastic loss attenuation:
L_seg_uncertainty = 0.5 * exp(-s) * L_base + 0.5 * s
where s = log(sigma^2) is predicted by the variance network head.
"""

from typing import Tuple, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.losses.segmentation_losses import SoftDiceLoss


class AleatoricUncertaintyLoss(nn.Module):
    """
    Heteroscedastic Aleatoric Loss with spatial log-variance attenuation.
    Clamps log-variance s to prevent numerical instability or runaway variance.
    """
    def __init__(
        self,
        clamp_range: Tuple[float, float] = (-5.0, 5.0),
        dice_weight: float = 1.0,
    ):
        super().__init__()
        self.clamp_range = clamp_range
        self.dice_loss_fn = SoftDiceLoss()
        self.dice_weight = dice_weight

    def forward(
        self,
        logits: torch.Tensor,       # (B, C, H, W)
        log_var: torch.Tensor,      # (B, 1, H, W)
        targets: torch.Tensor,      # (B, H, W)
    ) -> torch.Tensor:
        # Clamp log variance s = log(sigma^2)
        s = torch.clamp(log_var, min=self.clamp_range[0], max=self.clamp_range[1])
        s_squeezed = s.squeeze(1) # (B, H, W)

        # Pixel-wise Cross-Entropy Loss map
        ce_map = F.cross_entropy(logits, targets, reduction="none") # (B, H, W)

        # Heteroscedastic attenuation: 0.5 * exp(-s) * CE + 0.5 * s
        attenuated_ce = 0.5 * torch.exp(-s_squeezed) * ce_map + 0.5 * s_squeezed
        mean_attenuated_ce = torch.mean(attenuated_ce)

        # Dice loss component (global structure regularization)
        dice_term = self.dice_loss_fn(logits, targets)

        return mean_attenuated_ce + self.dice_weight * dice_term
