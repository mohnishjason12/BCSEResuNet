"""
nnFormer 3D (Zhou et al., IEEE TMI 2023)
3D Medical Image Segmentation with Interleaved Local and Global Volume Transformer.
"""

from typing import List, Tuple, Union
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


class ConvBlock3D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv3d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm3d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class VolumeAttention3D(nn.Module):
    def __init__(self, dim: int, num_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.norm = nn.LayerNorm(dim)
        self.mha = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim),
            nn.Dropout(dropout),
        )
        self.norm2 = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, N, C)
        x_norm = self.norm(x)
        attn_out, _ = self.mha(x_norm, x_norm, x_norm)
        x = x + attn_out
        x = x + self.mlp(self.norm2(x))
        return x


class NNFormer(nn.Module):
    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 4,
        img_size: Union[Tuple[int, int, int], List[int]] = (16, 256, 256),
        features: List[int] = None,
        num_heads: List[int] = None,
        dropout_rate: float = 0.1,
    ):
        super().__init__()
        if features is None:
            features = [16, 32, 64, 128]
        if num_heads is None:
            num_heads = [2, 4, 8, 16]

        self.features = features

        # Stage 0: 3D stem
        self.stem = nn.Sequential(
            nn.Conv3d(in_channels, features[0], kernel_size=3, padding=1, bias=False),
            nn.BatchNorm3d(features[0]),
            nn.ReLU(inplace=True),
        )

        # Stage 1: Conv down
        self.down1 = nn.Sequential(
            nn.Conv3d(features[0], features[1], kernel_size=2, stride=2, bias=False),
            nn.BatchNorm3d(features[1]),
            nn.ReLU(inplace=True),
        )

        # Stage 2: Conv down
        self.down2 = nn.Sequential(
            nn.Conv3d(features[1], features[2], kernel_size=2, stride=2, bias=False),
            nn.BatchNorm3d(features[2]),
            nn.ReLU(inplace=True),
        )

        # Stage 3: Bottleneck 3D Transformer
        self.down3 = nn.Sequential(
            nn.Conv3d(features[2], features[3], kernel_size=2, stride=2, bias=False),
            nn.BatchNorm3d(features[3]),
            nn.ReLU(inplace=True),
        )
        self.transformer_block = VolumeAttention3D(dim=features[3], num_heads=num_heads[2], dropout=dropout_rate)

        # Decoder Stages
        self.up2 = nn.ConvTranspose3d(features[3], features[2], kernel_size=2, stride=2)
        self.dec2 = ConvBlock3D(features[2] * 2, features[2])

        self.up1 = nn.ConvTranspose3d(features[2], features[1], kernel_size=2, stride=2)
        self.dec1 = ConvBlock3D(features[1] * 2, features[1])

        self.up0 = nn.ConvTranspose3d(features[1], features[0], kernel_size=2, stride=2)
        self.dec0 = ConvBlock3D(features[0] * 2, features[0])

        self.final_conv = nn.Conv3d(features[0], out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, d, h, w = x.shape

        # Stem & Encoders
        s0 = self.stem(x)   # (B, 16, D, H, W)
        s1 = self.down1(s0) # (B, 32, D/2, H/2, W/2)
        s2 = self.down2(s1) # (B, 64, D/4, H/4, W/4)
        s3 = self.down3(s2) # (B, 128, D/8, H/8, W/8)

        # Transformer Bottleneck
        td, th, tw = s3.shape[2], s3.shape[3], s3.shape[4]
        tokens = rearrange(s3, "b c d h w -> b (d h w) c")
        tokens = self.transformer_block(tokens)
        s3_trans = rearrange(tokens, "b (d h w) c -> b c d h w", d=td, h=th, w=tw)

        # Decoders
        u2 = self.up2(s3_trans)
        if u2.shape[2:] != s2.shape[2:]:
            u2 = F.interpolate(u2, size=s2.shape[2:], mode="trilinear", align_corners=False)
        d2 = self.dec2(torch.cat([u2, s2], dim=1))

        u1 = self.up1(d2)
        if u1.shape[2:] != s1.shape[2:]:
            u1 = F.interpolate(u1, size=s1.shape[2:], mode="trilinear", align_corners=False)
        d1 = self.dec1(torch.cat([u1, s1], dim=1))

        u0 = self.up0(d1)
        if u0.shape[2:] != s0.shape[2:]:
            u0 = F.interpolate(u0, size=s0.shape[2:], mode="trilinear", align_corners=False)
        d0 = self.dec0(torch.cat([u0, s0], dim=1))

        out = self.final_conv(d0)
        if out.shape[2:] != (d, h, w):
            out = F.interpolate(out, size=(d, h, w), mode="trilinear", align_corners=False)

        return out
