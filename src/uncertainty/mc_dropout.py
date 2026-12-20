"""
Monte Carlo Dropout Inference Engine
Executes stochastic forward passes with test-time dropout to quantify epistemic uncertainty.
"""

from typing import Dict, List, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F


def enable_dropout_in_eval(model: nn.Module) -> None:
    """Force all Dropout and Dropout2d/3d layers into training mode while keeping BatchNorm in eval mode."""
    for m in model.modules():
        if isinstance(m, (nn.Dropout, nn.Dropout2d, nn.Dropout3d)):
            m.train()


def run_mc_dropout_inference(
    model: nn.Module,
    x: torch.Tensor,
    num_samples: int = 10,
    is_proposed: bool = False,
) -> Dict[str, torch.Tensor]:
    """
    Run T stochastic passes through the network.
    x: (B, 1, H, W)
    Returns:
        mean_probs: (B, 4, H, W)
        predictive_entropy: (B, H, W)
        epistemic_var: (B, H, W)
        mutual_info: (B, H, W)
        aleatoric_var: Optional (B, 1, H, W) if is_proposed
    """
    model.eval()
    enable_dropout_in_eval(model)

    prob_samples = []
    log_var_samples = []
    sample_entropies = []

    eps = 1e-8
    with torch.no_grad():
        for _ in range(num_samples):
            if is_proposed:
                logits, log_var = model(x)
                log_var_samples.append(log_var)
            else:
                logits = model(x)

            probs = F.softmax(logits, dim=1)
            prob_samples.append(probs)

            # Shannon entropy of individual sample
            ent = -torch.sum(probs * torch.log(probs + eps), dim=1) # (B, H, W)
            sample_entropies.append(ent)

    # Stack: (T, B, C, H, W)
    stacked_probs = torch.stack(prob_samples, dim=0)

    # 1. Predictive Mean Probability: (B, C, H, W)
    mean_probs = torch.mean(stacked_probs, dim=0)

    # 2. Total Predictive Entropy: H(\bar{p})
    predictive_entropy = -torch.sum(mean_probs * torch.log(mean_probs + eps), dim=1) # (B, H, W)

    # 3. Expected Sample Entropy: E[H(p_t)]
    expected_sample_entropy = torch.mean(torch.stack(sample_entropies, dim=0), dim=0) # (B, H, W)

    # 4. Mutual Information (Epistemic Uncertainty): H(\bar{p}) - E[H(p_t)]
    mutual_info = torch.clamp(predictive_entropy - expected_sample_entropy, min=0.0) # (B, H, W)

    # 5. Variance of class probabilities across MC samples: (B, H, W)
    epistemic_var = torch.mean(torch.var(stacked_probs, dim=0), dim=1)

    result = {
        "mean_probs": mean_probs,
        "predictive_entropy": predictive_entropy,
        "epistemic_var": epistemic_var,
        "mutual_info": mutual_info,
    }

    if is_proposed and log_var_samples:
        stacked_log_vars = torch.stack(log_var_samples, dim=0)
        # Aleatoric variance: mean exp(s)
        aleatoric_var = torch.mean(torch.exp(stacked_log_vars), dim=0) # (B, 1, H, W)
        result["aleatoric_var"] = aleatoric_var

    return result
