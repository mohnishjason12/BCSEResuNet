"""
UNETR: Transformers for 3D Medical Image Segmentation (Hatamizadeh et al., WACV 2022)
Connects a Vision Transformer (ViT) encoder to a 3D CNN decoder via multi-scale skip connections.
"""

from typing import Tuple, List, Union
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from monai.networks.nets import UNETR as MonaiUNETR
    MONAI_UNETR_AVAILABLE = True
except ImportError:
    MONAI_UNETR_AVAILABLE = False


class UNETR(nn.Module):
    """
    3D UNETR model wrapping MONAI implementation with custom configuration fallbacks.
    """
    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 4,
        img_size: Union[Tuple[int, int, int], List[int]] = (16, 256, 256),
        feature_size: int = 16,
        hidden_size: int = 256,
        mlp_dim: int = 512,
        num_heads: int = 4,
        dropout_rate: float = 0.1,
    ):
        super().__init__()
        self.img_size = tuple(img_size)
        if MONAI_UNETR_AVAILABLE:
            self.model = MonaiUNETR(
                in_channels=in_channels,
                out_channels=out_channels,
                img_size=self.img_size,
                feature_size=feature_size,
                hidden_size=hidden_size,
                mlp_dim=mlp_dim,
                num_heads=num_heads,
                dropout_rate=dropout_rate,
            )
        else:
            raise ImportError("MONAI is required for UNETR. Please install monai>=1.3.0")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)
