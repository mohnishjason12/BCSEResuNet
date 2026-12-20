"""
Phase Consistency Loss and Composite Proposed Objective
Enforces physiological volume monotonicity between End-Diastole and End-Systole:
L_phase = ReLU(ESV_pred - EDV_pred + tolerance_ml)
and combines all terms into the master proposed objective.
"""

import torch
import torch.nn as nn
from typing import Optional, Tuple, Dict, Any
from src.losses.uncertainty_loss import AleatoricUncertaintyLoss
from src.losses.biomarker_loss import DifferentiableBiomarkerLoss
from src.biomarkers.volume import compute_soft_volume_ml


class PhaseConsistencyLoss(nn.Module):
    """
    Penalizes non-physiological volume inversion:
    L_phase = ReLU(ESV_pred - EDV_pred + tolerance_ml)
    Default tolerance: 5.0 mL
    """
    def __init__(self, tolerance_ml: float = 5.0, lv_class_idx: int = 3):
        super().__init__()
        self.tolerance_ml = tolerance_ml
        self.lv_class_idx = lv_class_idx

    def forward(
        self,
        ed_soft_probs: torch.Tensor, # (N_ed, C, H, W)
        es_soft_probs: torch.Tensor, # (N_es, C, H, W)
        ed_voxel_volume_ml: float,
        es_voxel_volume_ml: float,
    ) -> torch.Tensor:
        edv_pred = compute_soft_volume_ml(ed_soft_probs, ed_voxel_volume_ml, self.lv_class_idx)
        esv_pred = compute_soft_volume_ml(es_soft_probs, es_voxel_volume_ml, self.lv_class_idx)

        # Violation occurs if ESV > EDV - tolerance
        violation = esv_pred - edv_pred + self.tolerance_ml
        penalty = torch.relu(violation)
        return penalty


class ProposedModelLoss(nn.Module):
    """
    Complete proposed objective function:
    L_total = L_seg_uncertainty + lambda_bio * L_bio + lambda_phase * L_phase
    """
    def __init__(
        self,
        lambda_bio: float = 0.1,
        lambda_phase: float = 0.05,
        phase_tolerance_ml: float = 5.0,
        log_var_clamp: tuple = (-5.0, 5.0),
    ):
        super().__init__()
        self.lambda_bio = lambda_bio
        self.lambda_phase = lambda_phase
        self.uncertainty_loss_fn = AleatoricUncertaintyLoss(clamp_range=log_var_clamp)
        self.biomarker_loss_fn = DifferentiableBiomarkerLoss()
        self.phase_loss_fn = PhaseConsistencyLoss(tolerance_ml=phase_tolerance_ml)

    def forward(
        self,
        ed_logits: torch.Tensor,
        ed_log_var: Optional[torch.Tensor] = None,
        ed_targets: Optional[torch.Tensor] = None,
        es_logits: Optional[torch.Tensor] = None,
        es_log_var: Optional[torch.Tensor] = None,
        es_targets: Optional[torch.Tensor] = None,
        ed_voxel_volume_ml: Optional[float] = None,
        es_voxel_volume_ml: Optional[float] = None,
        *args,
        **kwargs,
    ):
        # 0. Single-input fallback (e.g. from slice-level validation)
        if es_logits is None or es_targets is None:
            if ed_log_var is not None and ed_targets is not None:
                return self.uncertainty_loss_fn(ed_logits, ed_log_var, ed_targets)
            elif ed_log_var is not None:
                return self.uncertainty_loss_fn(ed_logits, torch.zeros_like(ed_logits[:, :1]), ed_log_var)
            return torch.tensor(0.0, device=ed_logits.device)

        # 1. Aleatoric uncertainty segmentation loss for both ED and ES stacks
        l_unc_ed = self.uncertainty_loss_fn(ed_logits, ed_log_var, ed_targets)
        l_unc_es = self.uncertainty_loss_fn(es_logits, es_log_var, es_targets)
        l_seg_unc = 0.5 * (l_unc_ed + l_unc_es)


        # 2. Soft probabilities for biomarker terms
        ed_probs = torch.softmax(ed_logits, dim=1)
        es_probs = torch.softmax(es_logits, dim=1)

        # 3. Differentiable Biomarker Loss
        l_bio = self.biomarker_loss_fn(
            ed_probs, es_probs, ed_voxel_volume_ml, es_voxel_volume_ml, ed_targets, es_targets
        )

        # 4. Phase-consistency loss
        l_phase = self.phase_loss_fn(
            ed_probs, es_probs, ed_voxel_volume_ml, es_voxel_volume_ml
        )

        # Total combined loss
        l_total = l_seg_unc + self.lambda_bio * l_bio + self.lambda_phase * l_phase

        return {
            "loss_total": l_total,
            "loss_seg_unc": l_seg_unc,
            "loss_bio": l_bio,
            "loss_phase": l_phase,
        }
