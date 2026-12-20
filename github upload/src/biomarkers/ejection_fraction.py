"""
Ejection Fraction and Stroke Volume Formulas
Implements clinical cardiac function formulas compatible with both PyTorch
differentiable autograd graphs and standard numerical arrays.
"""

from typing import Union
import torch
import numpy as np


def compute_ejection_fraction(
    edv: Union[float, torch.Tensor, np.ndarray],
    esv: Union[float, torch.Tensor, np.ndarray],
    eps: float = 1e-4,
) -> Union[float, torch.Tensor, np.ndarray]:
    """
    Compute Ejection Fraction in percentage (%):
    EF = ((EDV - ESV) / (EDV + 1e-4)) * 100.0
    """
    sv = edv - esv
    if isinstance(edv, torch.Tensor):
        return (sv / (edv + eps)) * 100.0
    else:
        return (sv / (edv + eps)) * 100.0


def compute_stroke_volume(
    edv: Union[float, torch.Tensor, np.ndarray],
    esv: Union[float, torch.Tensor, np.ndarray],
) -> Union[float, torch.Tensor, np.ndarray]:
    """
    Compute Stroke Volume in mL:
    SV = EDV - ESV
    """
    return edv - esv
