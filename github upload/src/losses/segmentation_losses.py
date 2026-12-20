"""
Baseline Segmentation Losses
Implements multi-class Soft Dice Loss, Cross-Entropy Loss, and their sum: L_seg = L_Dice + L_CE.
"""

from typing import List, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F


class SoftDiceLoss(nn.Module):
    """
    Multi-class Soft Dice Loss.
    Computes Dice score over specified classes (default foreground classes: 1, 2, 3).
    """
    def __init__(
        self,
        classes: Optional[List[int]] = None,
        eps: float = 1e-5,
    ):
        super().__init__()
        self.classes = classes if classes is not None else [1, 2, 3] # RV, MYO, LV
        self.eps = eps

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        logits: (B, C, H, W) or (B, C, D, H, W)
        targets: (B, H, W) or (B, D, H, W) integer class labels
        """
        num_classes = logits.shape[1]
        probs = F.softmax(logits, dim=1)

        # One-hot encode targets: (B, C, ...)
        dims = list(range(2, logits.dim()))
        targets_one_hot = F.one_hot(targets.clamp(0, num_classes - 1), num_classes=num_classes)
        # Move channel dimension to dim 1
        if logits.dim() == 4:
            targets_one_hot = targets_one_hot.permute(0, 3, 1, 2).float()
        elif logits.dim() == 5:
            targets_one_hot = targets_one_hot.permute(0, 4, 1, 2, 3).float()

        dice_per_class = []
        for c in self.classes:
            p_c = probs[:, c, ...]
            t_c = targets_one_hot[:, c, ...]
            spatial_dims = list(range(1, p_c.dim()))
            intersection = torch.sum(p_c * t_c, dim=spatial_dims)
            cardinality = torch.sum(p_c + t_c, dim=spatial_dims)
            dice_c = (2.0 * intersection + self.eps) / (cardinality + self.eps)
            dice_per_class.append(dice_c)

        # Stack over evaluated classes: (num_classes, B)
        dice_tensor = torch.stack(dice_per_class, dim=0)
        # Mean across classes and batch
        mean_dice = torch.mean(dice_tensor)
        return 1.0 - mean_dice


class BaselineSegmentationLoss(nn.Module):
    """
    Standard composite segmentation loss: L_seg = L_Dice + L_CE
    """
    def __init__(
        self,
        foreground_classes: Optional[List[int]] = None,
        dice_weight: float = 1.0,
        ce_weight: float = 1.0,
    ):
        super().__init__()
        self.dice_loss = SoftDiceLoss(classes=foreground_classes)
        self.ce_loss = nn.CrossEntropyLoss()
        self.dice_weight = dice_weight
        self.ce_weight = ce_weight

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        l_dice = self.dice_loss(logits, targets)
        l_ce = self.ce_loss(logits, targets)
        return self.dice_weight * l_dice + self.ce_weight * l_ce
