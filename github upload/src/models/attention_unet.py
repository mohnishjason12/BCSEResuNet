"""
Attention U-Net (Oktay et al., MIDL 2018)
Integrates soft attention gates on skip connections to filter salient anatomical features.
"""

from typing import List
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.unet import DoubleConv


class AttentionGate(nn.Module):
    """
    Additive Attention Gate.
    Filters the skip connection x using gating signal g from coarser decoder level.
    """
    def __init__(self, f_g: int, f_l: int, f_int: int):
        super().__init__()
        self.w_g = nn.Sequential(
            nn.Conv2d(f_g, f_int, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(f_int),
        )
        self.w_x = nn.Sequential(
            nn.Conv2d(f_l, f_int, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(f_int),
        )
        self.psi = nn.Sequential(
            nn.Conv2d(f_int, 1, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(1),
            nn.Sigmoid(),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, g: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        # Align spatial dimensions if necessary
        if g.shape[2:] != x.shape[2:]:
            g = F.interpolate(g, size=x.shape[2:], mode="bilinear", align_corners=False)

        g1 = self.w_g(g)
        x1 = self.w_x(x)
        psi = self.relu(g1 + x1)
        psi = self.psi(psi)
        return x * psi


class AttentionUNet(nn.Module):
    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 4,
        features: List[int] = None,
        dropout_rate: float = 0.0,
    ):
        super().__init__()
        if features is None:
            features = [32, 64, 128, 256, 512]

        self.downs = nn.ModuleList()
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.dropout = nn.Dropout2d(dropout_rate) if dropout_rate > 0 else nn.Identity()

        curr_in = in_channels
        for feat in features[:-1]:
            self.downs.append(DoubleConv(curr_in, feat))
            curr_in = feat

        self.bottleneck = DoubleConv(features[-2], features[-1])

        self.up_convs = nn.ModuleList()
        self.attn_gates = nn.ModuleList()
        self.decoders = nn.ModuleList()

        for feat in reversed(features[:-1]):
            self.up_convs.append(
                nn.ConvTranspose2d(feat * 2, feat, kernel_size=2, stride=2)
            )
            self.attn_gates.append(
                AttentionGate(f_g=feat, f_l=feat, f_int=feat // 2)
            )
            self.decoders.append(DoubleConv(feat * 2, feat))

        self.final_conv = nn.Conv2d(features[0], out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips = []
        for down in self.downs:
            x = down(x)
            skips.append(x)
            x = self.pool(x)

        x = self.bottleneck(x)
        x = self.dropout(x)
        skips = skips[::-1]

        for i in range(len(self.up_convs)):
            x = self.up_convs[i](x)
            skip = skips[i]
            if x.shape[2:] != skip.shape[2:]:
                x = F.interpolate(x, size=skip.shape[2:], mode="bilinear", align_corners=False)
            skip_attn = self.attn_gates[i](g=x, x=skip)
            x = torch.cat([skip_attn, x], dim=1)
            x = self.decoders[i](x)

        return self.final_conv(x)
