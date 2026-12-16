"""CosmoLens lightweight 3-level Residual U-Net for linear astronomical denoising."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class _ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=True),
            nn.GroupNorm(num_groups=min(8, out_ch), num_channels=out_ch),
            nn.GELU(),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=True),
            nn.GroupNorm(num_groups=min(8, out_ch), num_channels=out_ch),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ResidualUNet(nn.Module):
    """
    3-level Residual U-Net predicting additive noise residual:
      Denoised Output = Noisy Input - model(Noisy Input)
    Encoder widths: [32, 64, 128], Bottleneck: 256 (for base_channels=32).
    """

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 3,
        base_channels: int = 32,
    ) -> None:
        super().__init__()
        if in_channels not in (1, 3) or out_channels != in_channels:
            raise ValueError(
                f"ResidualUNet requires matching 1 or 3 channels; got in={in_channels}, out={out_channels}."
            )
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.base_channels = base_channels

        c1, c2, c3, cb = base_channels, base_channels * 2, base_channels * 4, base_channels * 8

        self.enc1 = _ConvBlock(in_channels, c1)
        self.enc2 = _ConvBlock(c1, c2)
        self.enc3 = _ConvBlock(c2, c3)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        self.bottleneck = _ConvBlock(c3, cb)

        self.up3 = nn.Conv2d(cb, c3, kernel_size=1)
        self.dec3 = _ConvBlock(c3 * 2, c3)

        self.up2 = nn.Conv2d(c3, c2, kernel_size=1)
        self.dec2 = _ConvBlock(c2 * 2, c2)

        self.up1 = nn.Conv2d(c2, c1, kernel_size=1)
        self.dec1 = _ConvBlock(c1 * 2, c1)

        self.head = nn.Conv2d(c1, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Predict noise residual tensor of identical shape to x."""
        if x.shape[1] != self.in_channels:
            raise ValueError(
                f"Channel mismatch: model expects {self.in_channels} channels, got {x.shape[1]}."
            )
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))

        b = self.bottleneck(self.pool(e3))

        d3 = F.interpolate(b, size=e3.shape[-2:], mode="bilinear", align_corners=False)
        d3 = self.dec3(torch.cat([self.up3(d3), e3], dim=1))

        d2 = F.interpolate(d3, size=e2.shape[-2:], mode="bilinear", align_corners=False)
        d2 = self.dec2(torch.cat([self.up2(d2), e2], dim=1))

        d1 = F.interpolate(d2, size=e1.shape[-2:], mode="bilinear", align_corners=False)
        d1 = self.dec1(torch.cat([self.up1(d1), e1], dim=1))

        return self.head(d1)

    def denoise(self, noisy_input: torch.Tensor) -> torch.Tensor:
        return noisy_input - self.forward(noisy_input)
