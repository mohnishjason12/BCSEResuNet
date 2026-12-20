"""
SegFormer3D (Xie et al. NeurIPS 2021 3D Volumetric Formulation)
Hierarchical 3D Transformer with Overlapped 3D Patch Merging and Multi-Scale MLP Decoder.
"""

from typing import List
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


class MixFFN3D(nn.Module):
    def __init__(self, dim: int, mlp_ratio: float = 4.0, dropout: float = 0.1):
        super().__init__()
        hidden_dim = int(dim * mlp_ratio)
        self.fc1 = nn.Conv3d(dim, hidden_dim, kernel_size=1)
        self.dwconv = nn.Conv3d(hidden_dim, hidden_dim, kernel_size=3, padding=1, groups=hidden_dim)
        self.act = nn.GELU()
        self.fc2 = nn.Conv3d(hidden_dim, dim, kernel_size=1)
        self.drop = nn.Dropout3d(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.fc2(self.act(self.dwconv(self.fc1(x)))))


class EfficientAttention3D(nn.Module):
    def __init__(self, dim: int, num_heads: int = 4, sr_ratio: int = 2, dropout: float = 0.1):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5

        self.q = nn.Linear(dim, dim)
        self.sr_ratio = sr_ratio
        if sr_ratio > 1:
            self.sr = nn.Conv3d(dim, dim, kernel_size=sr_ratio, stride=sr_ratio)
            self.norm = nn.LayerNorm(dim)
        self.kv = nn.Linear(dim, dim * 2)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor, D: int, H: int, W: int) -> torch.Tensor:
        B, N, C = x.shape
        q = self.q(x).reshape(B, N, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3)

        if self.sr_ratio > 1:
            x_3d = x.permute(0, 2, 1).reshape(B, C, D, H, W)
            x_sr = self.sr(x_3d).reshape(B, C, -1).permute(0, 2, 1)
            x_sr = self.norm(x_sr)
            kv = self.kv(x_sr).reshape(B, -1, 2, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        else:
            kv = self.kv(x).reshape(B, -1, 2, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)

        k, v = kv[0], kv[1]
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)

        out = (attn @ v).permute(0, 2, 1, 3).reshape(B, N, C)
        out = self.proj(out)
        return out


class SegFormerStage3D(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, stride_3d: tuple = (1, 2, 2), num_heads: int = 4, sr_ratio: int = 2):
        super().__init__()
        # Overlapped 3D patch merging with specified stride
        self.patch_embed = nn.Conv3d(
            in_dim, out_dim,
            kernel_size=(3, 3, 3),
            stride=stride_3d,
            padding=1,
        )
        self.norm1 = nn.LayerNorm(out_dim)
        self.attn = EfficientAttention3D(dim=out_dim, num_heads=num_heads, sr_ratio=sr_ratio)
        self.norm2 = nn.BatchNorm3d(out_dim)
        self.ffn = MixFFN3D(dim=out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C_in, D, H, W)
        x_proj = self.patch_embed(x) # (B, C_out, D', H', W')
        B, C, D, H, W = x_proj.shape
        tokens = x_proj.flatten(2).transpose(1, 2) # (B, N, C)
        tokens_norm = self.norm1(tokens)
        attn_out = self.attn(tokens_norm, D, H, W)
        tokens = tokens + attn_out

        x_feat = tokens.transpose(1, 2).reshape(B, C, D, H, W)
        x_feat = x_feat + self.ffn(self.norm2(x_feat))
        return x_feat


class SegFormer3D(nn.Module):
    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 4,
        embed_dims: List[int] = None,
        decoder_dim: int = 64,
        dropout_rate: float = 0.1,
    ):
        super().__init__()
        if embed_dims is None:
            embed_dims = [16, 32, 64, 128]

        # 4 Hierarchical Stages with balanced strides:
        # Input (16, 256, 256)
        # Stage 1: stride (2, 4, 4) -> (8, 64, 64) -> tokens = 32,768, sr_ratio=4 -> k,v = 512
        self.stage1 = SegFormerStage3D(in_channels, embed_dims[0], stride_3d=(2, 4, 4), num_heads=2, sr_ratio=4)
        # Stage 2: stride (2, 2, 2) -> (4, 32, 32) -> tokens = 4,096, sr_ratio=2 -> k,v = 512
        self.stage2 = SegFormerStage3D(embed_dims[0], embed_dims[1], stride_3d=(2, 2, 2), num_heads=2, sr_ratio=2)
        # Stage 3: stride (2, 2, 2) -> (2, 16, 16) -> tokens = 512, sr_ratio=1
        self.stage3 = SegFormerStage3D(embed_dims[1], embed_dims[2], stride_3d=(2, 2, 2), num_heads=4, sr_ratio=1)
        # Stage 4: stride (1, 2, 2) -> (2, 8, 8) -> tokens = 128, sr_ratio=1
        self.stage4 = SegFormerStage3D(embed_dims[2], embed_dims[3], stride_3d=(1, 2, 2), num_heads=8, sr_ratio=1)

        # Multi-scale MLP/Conv Decoder
        self.dec_proj1 = nn.Conv3d(embed_dims[0], decoder_dim, kernel_size=1)
        self.dec_proj2 = nn.Conv3d(embed_dims[1], decoder_dim, kernel_size=1)
        self.dec_proj3 = nn.Conv3d(embed_dims[2], decoder_dim, kernel_size=1)
        self.dec_proj4 = nn.Conv3d(embed_dims[3], decoder_dim, kernel_size=1)

        self.fuse_conv = nn.Sequential(
            nn.Conv3d(decoder_dim * 4, decoder_dim, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm3d(decoder_dim),
            nn.ReLU(inplace=True),
            nn.Dropout3d(dropout_rate),
            nn.Conv3d(decoder_dim, out_channels, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, d, h, w = x.shape

        f1 = self.stage1(x)  # (B, 16, 8, 64, 64)
        f2 = self.stage2(f1) # (B, 32, 4, 32, 32)
        f3 = self.stage3(f2) # (B, 64, 2, 16, 16)
        f4 = self.stage4(f3) # (B, 128, 2, 8, 8)

        # Upsample all stages to stage1 resolution
        p1 = self.dec_proj1(f1)
        p2 = F.interpolate(self.dec_proj2(f2), size=f1.shape[2:], mode="trilinear", align_corners=False)
        p3 = F.interpolate(self.dec_proj3(f3), size=f1.shape[2:], mode="trilinear", align_corners=False)
        p4 = F.interpolate(self.dec_proj4(f4), size=f1.shape[2:], mode="trilinear", align_corners=False)

        fused = torch.cat([p1, p2, p3, p4], dim=1)
        out = self.fuse_conv(fused)

        if out.shape[2:] != (d, h, w):
            out = F.interpolate(out, size=(d, h, w), mode="trilinear", align_corners=False)

        return out
