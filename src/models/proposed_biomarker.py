"""
Proposed Model: Dual-Head SE-ResUNet with Aleatoric Attenuation and MC Dropout
Implements a 4-level Residual Encoder with Squeeze-and-Excitation blocks,
a segmentation decoder head, an aleatoric log-variance uncertainty head,
and stochastic Monte Carlo Dropout inference.
"""

from typing import List, Tuple, Dict
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.residual_unet import ResidualBlock


class SqueezeAndExcitation(nn.Module):
    """
    Squeeze-and-Excitation (SE) channel attention module (Hu et al., CVPR 2018).
    Adaptively recalibrates channel-wise feature responses.
    """
    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        reduced = max(channels // reduction, 4)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(channels, reduced, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(reduced, channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _, _ = x.shape
        w = self.fc(x).view(b, c, 1, 1)
        return x * w


class SEResidualBlock(nn.Module):
    """
    Residual convolutional block integrated with Squeeze-and-Excitation attention and dropout.
    """
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1, dropout_rate: float = 0.2):
        super().__init__()
        self.res_block = ResidualBlock(in_ch, out_ch, stride=stride)
        self.se = SqueezeAndExcitation(out_ch)
        self.dropout = nn.Dropout2d(p=dropout_rate) if dropout_rate > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.res_block(x)
        x = self.se(x)
        x = self.dropout(x)
        return x


class ProposedBiomarkerNet(nn.Module):
    """
    Dual-Head Biomarker-Calibrated Uncertainty Network.
    Head 1: Segmentation Logits (B, 4, H, W)
    Head 2: Aleatoric Log-Variance Map s = log(sigma^2) (B, 1, H, W)
    """
    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 4,
        features: List[int] = None,
        dropout_rate: float = 0.2,
        se_reduction: int = 16,
    ):
        super().__init__()
        if features is None:
            features = [32, 64, 128, 256, 512]

        self.features = features
        self.dropout_rate = dropout_rate

        # 4-Level SE-Residual Encoder
        self.downs = nn.ModuleList()
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        curr_in = in_channels
        for feat in features[:-1]:
            self.downs.append(SEResidualBlock(curr_in, feat, dropout_rate=dropout_rate))
            curr_in = feat

        # Bottleneck
        self.bottleneck = SEResidualBlock(features[-2], features[-1], dropout_rate=dropout_rate)

        # Decoder for Segmentation
        self.ups = nn.ModuleList()
        self.decoders = nn.ModuleList()

        for feat in reversed(features[:-1]):
            self.ups.append(nn.ConvTranspose2d(feat * 2, feat, kernel_size=2, stride=2))
            self.decoders.append(SEResidualBlock(feat * 2, feat, dropout_rate=dropout_rate))

        # Head 1: Multi-Class Segmentation Logits
        self.seg_head = nn.Conv2d(features[0], out_channels, kernel_size=1)

        # Head 2: Aleatoric Log-Variance Uncertainty Map s = log(sigma^2)
        self.uncertainty_head = nn.Sequential(
            nn.Conv2d(features[0], features[0] // 2, kernel_size=3, padding=1),
            nn.BatchNorm2d(features[0] // 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(features[0] // 2, 1, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass.
        Returns:
            logits: (B, 4, H, W)
            log_var: (B, 1, H, W)
        """
        skips = []
        for down in self.downs:
            x = down(x)
            skips.append(x)
            x = self.pool(x)

        x = self.bottleneck(x)
        skips = skips[::-1]

        for i in range(len(self.ups)):
            x = self.ups[i](x)
            skip = skips[i]
            if x.shape[2:] != skip.shape[2:]:
                x = F.interpolate(x, size=skip.shape[2:], mode="bilinear", align_corners=False)
            x = torch.cat([skip, x], dim=1)
            x = self.decoders[i](x)

        logits = self.seg_head(x)
        log_var = self.uncertainty_head(x)
        return logits, log_var

    def predict_mc_dropout(
        self,
        x: torch.Tensor,
        num_samples: int = 10,
    ) -> Dict[str, torch.Tensor]:
        """
        Perform Monte Carlo Dropout inference by enabling dropout at test time.
        Preserves batch norm in eval mode while keeping dropout active.
        Returns:
            mean_probs: (B, 4, H, W)
            predictive_entropy: (B, H, W)
            epistemic_var: (B, H, W) (mean class probability variance)
            aleatoric_var: (B, 1, H, W) (exp(log_var))
        """
        self.eval()
        # Explicitly set all Dropout modules to train mode
        for m in self.modules():
            if isinstance(m, (nn.Dropout, nn.Dropout2d)):
                m.train()

        mc_probs = []
        mc_log_vars = []

        with torch.no_grad():
            for _ in range(num_samples):
                logits, log_var = self.forward(x)
                probs = F.softmax(logits, dim=1)
                mc_probs.append(probs)
                mc_log_vars.append(log_var)

        # Stack over stochastic passes: (T, B, C, H, W)
        stacked_probs = torch.stack(mc_probs, dim=0)
        stacked_log_vars = torch.stack(mc_log_vars, dim=0)

        # 1. Predictive Mean Probability: (B, C, H, W)
        mean_probs = torch.mean(stacked_probs, dim=0)

        # 2. Epistemic Uncertainty (Variance across MC passes): (B, H, W)
        epistemic_var = torch.mean(torch.var(stacked_probs, dim=0), dim=1)

        # 3. Predictive Shannon Entropy: -sum(p * log(p)) over classes
        eps = 1e-8
        predictive_entropy = -torch.sum(mean_probs * torch.log(mean_probs + eps), dim=1)

        # 4. Aleatoric Uncertainty: mean exp(s) across MC passes
        aleatoric_var = torch.mean(torch.exp(stacked_log_vars), dim=0)

        return {
            "mean_probs": mean_probs,
            "predictive_entropy": predictive_entropy,
            "epistemic_var": epistemic_var,
            "aleatoric_var": aleatoric_var,
        }
