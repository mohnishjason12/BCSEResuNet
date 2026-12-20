"""
nnU-Net 2D Architecture (Isensee et al., Nature Methods 2021)
Self-configuring inspired plain convolutional network with Instance Normalization and LeakyReLU.
"""

from typing import List
import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvDropoutNormReLU(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=True)
        self.norm = nn.InstanceNorm2d(out_ch, affine=True)
        self.lrelu = nn.LeakyReLU(negative_slope=0.01, inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.lrelu(self.norm(self.conv(x)))


class StackedConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        self.block1 = ConvDropoutNormReLU(in_ch, out_ch, stride=stride)
        self.block2 = ConvDropoutNormReLU(out_ch, out_ch, stride=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block2(self.block1(x))


class NNUnet2D(nn.Module):
    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 4,
        features: List[int] = None,
        deep_supervision: bool = False,
    ):
        super().__init__()
        if features is None:
            features = [32, 64, 128, 256, 512]
        self.deep_supervision = deep_supervision

        self.encoders = nn.ModuleList()
        # Stage 0: initial stride 1
        self.encoders.append(StackedConvBlock(in_channels, features[0], stride=1))
        # Stages 1..4: strided convolutions for downsampling
        for i in range(1, len(features)):
            self.encoders.append(StackedConvBlock(features[i - 1], features[i], stride=2))

        self.up_convs = nn.ModuleList()
        self.decoders = nn.ModuleList()

        for i in reversed(range(len(features) - 1)):
            self.up_convs.append(
                nn.ConvTranspose2d(features[i + 1], features[i], kernel_size=2, stride=2, bias=False)
            )
            self.decoders.append(
                StackedConvBlock(features[i] * 2, features[i], stride=1)
            )

        self.final_seg = nn.Conv2d(features[0], out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips = []
        for i, enc in enumerate(self.encoders):
            x = enc(x)
            if i < len(self.encoders) - 1:
                skips.append(x)

        skips = skips[::-1]
        for i in range(len(self.up_convs)):
            x = self.up_convs[i](x)
            skip = skips[i]
            if x.shape[2:] != skip.shape[2:]:
                x = F.interpolate(x, size=skip.shape[2:], mode="bilinear", align_corners=False)
            x = torch.cat([x, skip], dim=1)
            x = self.decoders[i](x)

        return self.final_seg(x)
