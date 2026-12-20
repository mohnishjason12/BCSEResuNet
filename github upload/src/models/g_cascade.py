"""
G-CASCADE (Gated Axial Cascaded Attention Network, Rahman & Marculescu, MICCAI 2023)
Combines gated axial self-attention with cascaded multi-scale feature aggregation for medical image segmentation.
"""

from typing import List
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.unet import DoubleConv


class GatedAxialAttention(nn.Module):
    """
    Axial attention along Height and Width axes with gating mechanism.
    """
    def __init__(self, in_dim: int, num_heads: int = 4):
        super().__init__()
        self.in_dim = in_dim
        self.num_heads = num_heads
        head_dim = in_dim // num_heads

        self.q_h = nn.Conv2d(in_dim, in_dim, kernel_size=1)
        self.k_h = nn.Conv2d(in_dim, in_dim, kernel_size=1)
        self.v_h = nn.Conv2d(in_dim, in_dim, kernel_size=1)

        self.q_w = nn.Conv2d(in_dim, in_dim, kernel_size=1)
        self.k_w = nn.Conv2d(in_dim, in_dim, kernel_size=1)
        self.v_w = nn.Conv2d(in_dim, in_dim, kernel_size=1)

        self.gate = nn.Sequential(
            nn.Conv2d(in_dim * 2, in_dim, kernel_size=1),
            nn.BatchNorm2d(in_dim),
            nn.Sigmoid(),
        )
        self.out_proj = nn.Conv2d(in_dim, in_dim, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape

        # Height attention
        qh = self.q_h(x).view(b, self.num_heads, c // self.num_heads, h, w).permute(0, 4, 1, 3, 2) # (B, W, heads, H, head_dim)
        kh = self.k_h(x).view(b, self.num_heads, c // self.num_heads, h, w).permute(0, 4, 1, 3, 2)
        vh = self.v_h(x).view(b, self.num_heads, c // self.num_heads, h, w).permute(0, 4, 1, 3, 2)
        attn_h = torch.softmax((qh @ kh.transpose(-2, -1)) * ((c // self.num_heads) ** -0.5), dim=-1)
        out_h = (attn_h @ vh).permute(0, 2, 4, 3, 1).reshape(b, c, h, w)

        # Width attention
        qw = self.q_w(x).view(b, self.num_heads, c // self.num_heads, h, w).permute(0, 3, 1, 4, 2) # (B, H, heads, W, head_dim)
        kw = self.k_w(x).view(b, self.num_heads, c // self.num_heads, h, w).permute(0, 3, 1, 4, 2)
        vw = self.v_w(x).view(b, self.num_heads, c // self.num_heads, h, w).permute(0, 3, 1, 4, 2)
        attn_w = torch.softmax((qw @ kw.transpose(-2, -1)) * ((c // self.num_heads) ** -0.5), dim=-1)
        out_w = (attn_w @ vw).permute(0, 2, 3, 4, 1).reshape(b, c, h, w)

        # Gated fusion
        g = self.gate(torch.cat([out_h, out_w], dim=1))
        fused = g * out_h + (1.0 - g) * out_w
        return x + self.out_proj(fused)


class GCASCADE(nn.Module):
    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 4,
        features: List[int] = None,
        dropout_rate: float = 0.1,
    ):
        super().__init__()
        if features is None:
            features = [32, 64, 128, 256]

        self.downs = nn.ModuleList()
        self.axial_attns = nn.ModuleList()
        self.pool = nn.MaxPool2d(2, 2)

        curr_in = in_channels
        for feat in features:
            self.downs.append(DoubleConv(curr_in, feat))
            self.axial_attns.append(GatedAxialAttention(feat))
            curr_in = feat

        # Cascaded Decoder
        self.ups = nn.ModuleList()
        self.decoders = nn.ModuleList()

        for feat in reversed(features[:-1]):
            self.ups.append(nn.ConvTranspose2d(feat * 2, feat, kernel_size=2, stride=2))
            self.decoders.append(DoubleConv(feat * 2, feat))

        self.final_conv = nn.Conv2d(features[0], out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips = []
        for down, attn in zip(self.downs, self.axial_attns):
            x = down(x)
            x = attn(x)
            skips.append(x)
            x = self.pool(x)

        # Bottleneck is the last skip
        x = skips.pop()
        skips = skips[::-1]

        for i in range(len(self.ups)):
            x = self.ups[i](x)
            skip = skips[i]
            if x.shape[2:] != skip.shape[2:]:
                x = F.interpolate(x, size=skip.shape[2:], mode="bilinear", align_corners=False)
            x = torch.cat([skip, x], dim=1)
            x = self.decoders[i](x)

        return self.final_conv(x)
