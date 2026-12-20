"""
Differentiable Biomarker Consistency Loss
Computes normalized clinical volume and ejection fraction errors between
soft model predictions and ground-truth cardiac stacks.
"""

import torch
import torch.nn as nn
from src.biomarkers.volume import compute_soft_volume_ml
from src.biomarkers.ejection_fraction import compute_ejection_fraction


class DifferentiableBiomarkerLoss(nn.Module):
    """
    Normalized Biomarker Loss:
    L_bio = |EDV_pred - EDV_gt| / (EDV_gt + eps)
          + |ESV_pred - ESV_gt| / (ESV_gt + eps)
          + |EF_pred - EF_gt| / 100.0
    """
    def __init__(self, lv_class_idx: int = 3, eps: float = 1e-4):
        super().__init__()
        self.lv_class_idx = lv_class_idx
        self.eps = eps

    def forward(
        self,
        ed_soft_probs: torch.Tensor, # (N_ed, C, H, W)
        es_soft_probs: torch.Tensor, # (N_es, C, H, W)
        ed_voxel_volume_ml: float,
        es_voxel_volume_ml: float,
        ed_gt_masks: torch.Tensor,   # (N_ed, H, W)
        es_gt_masks: torch.Tensor,   # (N_es, H, W)
    ) -> torch.Tensor:
        # Predicted continuous volumes in mL
        edv_pred = compute_soft_volume_ml(ed_soft_probs, ed_voxel_volume_ml, self.lv_class_idx)
        esv_pred = compute_soft_volume_ml(es_soft_probs, es_voxel_volume_ml, self.lv_class_idx)
        ef_pred = compute_ejection_fraction(edv_pred, esv_pred, eps=self.eps)

        # Reference ground-truth volumes in mL
        edv_gt = torch.sum(ed_gt_masks == self.lv_class_idx).float() * ed_voxel_volume_ml
        esv_gt = torch.sum(es_gt_masks == self.lv_class_idx).float() * es_voxel_volume_ml
        ef_gt = compute_ejection_fraction(edv_gt, esv_gt, eps=self.eps)

        # Normalized errors
        loss_edv = torch.abs(edv_pred - edv_gt) / (edv_gt + self.eps)
        loss_esv = torch.abs(esv_pred - esv_gt) / (esv_gt + self.eps)
        loss_ef = torch.abs(ef_pred - ef_gt) / 100.0

        total_bio_loss = loss_edv + loss_esv + loss_ef
        return total_bio_loss
