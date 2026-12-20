"""
Swin-Unet (Cao et al., 2022)
Pure Transformer U-Net architecture based on hierarchical shifted window self-attention.
"""

from typing import List, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


def window_partition(x: torch.Tensor, window_size: int) -> Tuple[torch.Tensor, int, int]:
    """
    Partition feature map into non-overlapping windows.
    x: (B, H, W, C)
    Returns: windows (num_windows*B, window_size, window_size, C)
    """
    B, H, W, C = x.shape
    x = x.view(B, H // window_size, window_size, W // window_size, window_size, C)
    windows = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, window_size, window_size, C)
    return windows


def window_reverse(windows: torch.Tensor, window_size: int, H: int, W: int) -> torch.Tensor:
    """
    Reconstruct feature map from windows.
    windows: (num_windows*B, window_size, window_size, C)
    Returns: x (B, H, W, C)
    """
    B = int(windows.shape[0] / (H * W / window_size / window_size))
    x = windows.view(B, H // window_size, W // window_size, window_size, window_size, -1)
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H, W, -1)
    return x


class WindowAttention(nn.Module):
    def __init__(self, dim: int, window_size: int, num_heads: int, qkv_bias: bool = True):
        super().__init__()
        self.dim = dim
        self.window_size = window_size
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B_, N, C = x.shape
        qkv = self.qkv(x).reshape(B_, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        q = q * self.scale
        attn = (q @ k.transpose(-2, -1))
        attn = attn.softmax(dim=-1)

        out = (attn @ v).transpose(1, 2).reshape(B_, N, C)
        out = self.proj(out)
        return out


class SwinTransformerBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int, window_size: int = 8, shift_size: int = 0):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.window_size = window_size
        self.shift_size = shift_size

        self.norm1 = nn.LayerNorm(dim)
        self.attn = WindowAttention(dim=dim, window_size=window_size, num_heads=num_heads)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, 4 * dim),
            nn.GELU(),
            nn.Linear(4 * dim, dim),
        )

    def forward(self, x: torch.Tensor, H: int, W: int) -> torch.Tensor:
        B, L, C = x.shape
        shortcut = x
        x = self.norm1(x)
        x = x.view(B, H, W, C)

        # Pad to window multiple
        pad_r = (self.window_size - W % self.window_size) % self.window_size
        pad_b = (self.window_size - H % self.window_size) % self.window_size
        x = F.pad(x, (0, 0, 0, pad_r, 0, pad_b))
        _, Hp, Wp, _ = x.shape

        if self.shift_size > 0:
            shifted_x = torch.roll(x, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2))
        else:
            shifted_x = x

        x_windows = window_partition(shifted_x, self.window_size) # (nW*B, ws, ws, C)
        x_windows = x_windows.view(-1, self.window_size * self.window_size, C)

        attn_windows = self.attn(x_windows)
        attn_windows = attn_windows.view(-1, self.window_size, self.window_size, C)

        shifted_x = window_reverse(attn_windows, self.window_size, Hp, Wp)
        if self.shift_size > 0:
            x = torch.roll(shifted_x, shifts=(self.shift_size, self.shift_size), dims=(1, 2))
        else:
            x = shifted_x

        if pad_r > 0 or pad_b > 0:
            x = x[:, :H, :W, :].contiguous()

        x = x.view(B, H * W, C)
        x = shortcut + x
        x = x + self.mlp(self.norm2(x))
        return x


class PatchMerging(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.reduction = nn.Linear(4 * dim, 2 * dim, bias=False)
        self.norm = nn.LayerNorm(4 * dim)

    def forward(self, x: torch.Tensor, H: int, W: int) -> Tuple[torch.Tensor, int, int]:
        B, L, C = x.shape
        x = x.view(B, H, W, C)

        # Pad if odd
        if H % 2 != 0 or W % 2 != 0:
            x = F.pad(x, (0, 0, 0, W % 2, 0, H % 2))
            H, W = x.shape[1], x.shape[2]

        x0 = x[:, 0::2, 0::2, :]
        x1 = x[:, 1::2, 0::2, :]
        x2 = x[:, 0::2, 1::2, :]
        x3 = x[:, 1::2, 1::2, :]
        x = torch.cat([x0, x1, x2, x3], -1)
        x = x.view(B, -1, 4 * C)
        x = self.norm(x)
        x = self.reduction(x)
        return x, H // 2, W // 2


class PatchExpand(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.expand = nn.Linear(dim, 2 * dim, bias=False)
        self.norm = nn.LayerNorm(dim // 2)

    def forward(self, x: torch.Tensor, H: int, W: int) -> Tuple[torch.Tensor, int, int]:
        B, L, C = x.shape
        x = self.expand(x)
        x = rearrange(x, "b (h w) (p1 p2 c) -> b (h p1) (w p2) c", h=H, w=W, p1=2, p2=2, c=C // 2)
        H_out, W_out = H * 2, W * 2
        x = x.view(B, -1, C // 2)
        x = self.norm(x)
        return x, H_out, W_out


class SwinUnet(nn.Module):
    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 4,
        img_size: int = 256,
        patch_size: int = 4,
        embed_dim: int = 96,
        depths: List[int] = None,
        num_heads: List[int] = None,
        window_size: int = 8,
    ):
        super().__init__()
        if depths is None:
            depths = [2, 2, 2, 2]
        if num_heads is None:
            num_heads = [3, 6, 12, 24]

        self.img_size = img_size
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.window_size = window_size

        # Patch Embedding
        self.patch_embed = nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.pos_drop = nn.Dropout(p=0.0)

        # Encoder stages
        self.layers = nn.ModuleList()
        dim = embed_dim
        for i_layer in range(len(depths)):
            blocks = nn.ModuleList([
                SwinTransformerBlock(
                    dim=dim,
                    num_heads=num_heads[i_layer],
                    window_size=window_size,
                    shift_size=0 if (i % 2 == 0) else window_size // 2,
                )
                for i in range(depths[i_layer])
            ])
            downsample = PatchMerging(dim=dim) if (i_layer < len(depths) - 1) else None
            self.layers.append(nn.ModuleDict({"blocks": blocks, "downsample": downsample}))
            if i_layer < len(depths) - 1:
                dim = dim * 2

        # Decoder stages
        self.decoder_layers = nn.ModuleList()
        for i_layer in range(len(depths) - 1):
            dim_in = dim
            upsample = PatchExpand(dim=dim_in)
            dim_out = dim_in // 2
            # After concat with skip connection, dim is dim_out * 2 -> reduce to dim_out
            reduce_linear = nn.Linear(dim_out * 2, dim_out, bias=False)
            blocks = nn.ModuleList([
                SwinTransformerBlock(
                    dim=dim_out,
                    num_heads=num_heads[len(depths) - 2 - i_layer],
                    window_size=window_size,
                    shift_size=0 if (i % 2 == 0) else window_size // 2,
                )
                for i in range(depths[len(depths) - 2 - i_layer])
            ])
            self.decoder_layers.append(
                nn.ModuleDict({"upsample": upsample, "reduce": reduce_linear, "blocks": blocks})
            )
            dim = dim_out

        # Final projection to image space (patch_size expansion)
        self.final_expand = nn.ConvTranspose2d(embed_dim, embed_dim // 2, kernel_size=patch_size, stride=patch_size)
        self.final_conv = nn.Conv2d(embed_dim // 2, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        x_emb = self.patch_embed(x) # (B, embed_dim, H/4, W/4)
        gh, gw = x_emb.shape[2], x_emb.shape[3]
        x_tok = rearrange(x_emb, "b d h w -> b (h w) d")
        x_tok = self.pos_drop(x_tok)

        skips = []
        cur_h, cur_w = gh, gw
        # Forward encoder
        for i_layer, layer in enumerate(self.layers):
            for blk in layer["blocks"]:
                x_tok = blk(x_tok, cur_h, cur_w)
            skips.append((x_tok, cur_h, cur_w))
            if layer["downsample"] is not None:
                x_tok, cur_h, cur_w = layer["downsample"](x_tok, cur_h, cur_w)

        # Decoder
        skips = skips[:-1][::-1] # Skip connections excluding bottleneck
        for i_dec, dec in enumerate(self.decoder_layers):
            x_tok, cur_h, cur_w = dec["upsample"](x_tok, cur_h, cur_w)
            skip_tok, sh, sw = skips[i_dec]
            # Concat skip
            x_tok = torch.cat([x_tok, skip_tok], dim=-1)
            x_tok = dec["reduce"](x_tok)
            for blk in dec["blocks"]:
                x_tok = blk(x_tok, cur_h, cur_w)

        # Reshape to 2D feature map
        feat_map = rearrange(x_tok, "b (h w) d -> b d h w", h=cur_h, w=cur_w)
        out_dense = self.final_expand(feat_map)
        if out_dense.shape[2:] != (h, w):
            out_dense = F.interpolate(out_dense, size=(h, w), mode="bilinear", align_corners=False)

        return self.final_conv(out_dense)
