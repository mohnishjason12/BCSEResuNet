"""
TransUNet (Chen et al., 2021)
Hybrid CNN-Transformer architecture combining CNN spatial features with ViT self-attention.
"""

from typing import List, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

from src.models.unet import DoubleConv


class ViTBlock(nn.Module):
    def __init__(self, embed_dim: int, num_heads: int, mlp_ratio: float = 4.0, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(embed_dim)
        mlp_hidden = int(embed_dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, mlp_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden, embed_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_norm = self.norm1(x)
        attn_out, _ = self.attn(x_norm, x_norm, x_norm)
        x = x + attn_out
        x = x + self.mlp(self.norm2(x))
        return x


class TransUNet(nn.Module):
    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 4,
        img_size: int = 256,
        patch_size: int = 16,
        embed_dim: int = 256,
        depth: int = 4,
        num_heads: int = 4,
        decoder_channels: List[int] = None,
        dropout_rate: float = 0.1,
    ):
        super().__init__()
        if decoder_channels is None:
            decoder_channels = [128, 64, 32, 16]

        self.img_size = img_size
        self.embed_dim = embed_dim

        # CNN Feature Extractor (ResNet-style stages)
        self.conv1 = DoubleConv(in_channels, 32)
        self.pool1 = nn.MaxPool2d(2, 2) # -> 128x128
        self.conv2 = DoubleConv(32, 64)
        self.pool2 = nn.MaxPool2d(2, 2) # -> 64x64
        self.conv3 = DoubleConv(64, 128)
        self.pool3 = nn.MaxPool2d(2, 2) # -> 32x32

        # Patch projection to transformer embed_dim
        # feature map is 128 x 32 x 32 -> patch 2x2 yields 16x16 tokens = 256 tokens
        self.patch_conv = nn.Conv2d(128, embed_dim, kernel_size=2, stride=2)
        num_patches = (img_size // 16) * (img_size // 16) # 16x16 = 256
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches, embed_dim))
        self.pos_drop = nn.Dropout(p=dropout_rate)

        # Transformer Encoder
        self.transformer_blocks = nn.ModuleList([
            ViTBlock(embed_dim=embed_dim, num_heads=num_heads, dropout=dropout_rate)
            for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(embed_dim)

        # Decoder Stages with Skip Connections
        self.decoder_conv0 = DoubleConv(embed_dim, decoder_channels[0]) # 16x16
        self.up1 = nn.ConvTranspose2d(decoder_channels[0], decoder_channels[1], kernel_size=2, stride=2) # 16->32
        self.decoder_conv1 = DoubleConv(decoder_channels[1] + 128, decoder_channels[1]) # concat conv3

        self.up2 = nn.ConvTranspose2d(decoder_channels[1], decoder_channels[2], kernel_size=2, stride=2) # 32->64
        self.decoder_conv2 = DoubleConv(decoder_channels[2] + 64, decoder_channels[2]) # concat conv2

        self.up3 = nn.ConvTranspose2d(decoder_channels[2], decoder_channels[3], kernel_size=2, stride=2) # 64->128
        self.decoder_conv3 = DoubleConv(decoder_channels[3] + 32, decoder_channels[3]) # concat conv1

        self.up4 = nn.ConvTranspose2d(decoder_channels[3], decoder_channels[3], kernel_size=2, stride=2) # 128->256
        self.final_conv = nn.Conv2d(decoder_channels[3], out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape

        # CNN Encoder
        c1 = self.conv1(x)               # (B, 32, 256, 256)
        c2 = self.conv2(self.pool1(c1))  # (B, 64, 128, 128)
        c3 = self.conv3(self.pool2(c2))  # (B, 128, 64, 64)
        feat = self.pool3(c3)            # (B, 128, 32, 32)

        # Tokenization
        tokens = self.patch_conv(feat)   # (B, embed_dim, 16, 16)
        gh, gw = tokens.shape[2], tokens.shape[3]
        tokens = rearrange(tokens, "b d h w -> b (h w) d")
        tokens = tokens + self.pos_embed[:, :tokens.shape[1], :]
        tokens = self.pos_drop(tokens)

        # Transformer Encoder
        for blk in self.transformer_blocks:
            tokens = blk(tokens)
        tokens = self.norm(tokens)

        # Reshape to 2D
        t_out = rearrange(tokens, "b (h w) d -> b d h w", h=gh, w=gw)

        # Cascaded Decoder
        d0 = self.decoder_conv0(t_out) # 16x16
        u1 = self.up1(d0)              # 32x32
        d1 = self.decoder_conv1(torch.cat([u1, F.interpolate(c3, size=u1.shape[2:])], dim=1))

        u2 = self.up2(d1)              # 64x64
        d2 = self.decoder_conv2(torch.cat([u2, F.interpolate(c2, size=u2.shape[2:])], dim=1))

        u3 = self.up3(d2)              # 128x128
        d3 = self.decoder_conv3(torch.cat([u3, F.interpolate(c1, size=u3.shape[2:])], dim=1))

        u4 = self.up4(d3)              # 256x256
        if u4.shape[2:] != (h, w):
            u4 = F.interpolate(u4, size=(h, w), mode="bilinear", align_corners=False)

        return self.final_conv(u4)
