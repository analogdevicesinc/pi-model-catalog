"""DS-CNN Large -- depthwise-separable CNN for keyword spotting.

Follows Zhang et al., "Hello Edge" (2017), ARM ML-KWS-for-MCU.
One initial 2D convolution followed by 5 depthwise-separable blocks,
all at 276 channels. 2D convolutions on a 40-band log-mel spectrogram.
413,736 parameters.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class _DWSepBlock(nn.Module):
    """Depthwise-separable block: DW conv + BN + ReLU + PW conv + BN + ReLU."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.dw = nn.Conv2d(
            channels, channels, kernel_size=3, padding=1,
            groups=channels, bias=False,
        )
        self.bn1 = nn.BatchNorm2d(channels)
        self.pw = nn.Conv2d(channels, channels, kernel_size=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.act(self.bn1(self.dw(x)))
        x = self.act(self.bn2(self.pw(x)))
        return x


class DSCNNLarge(nn.Module):
    """DS-CNN Large for 12-class keyword spotting.

    Input: (batch, 1, 49, 40) log-mel spectrogram.
    Output: (batch, 12) class logits.
    """

    def __init__(self, num_classes: int = 12, channels: int = 276) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, channels, kernel_size=(10, 4), stride=(2, 2),
                      bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )
        blocks: list[nn.Module] = []
        for _ in range(5):
            blocks.append(_DWSepBlock(channels))
        self.blocks = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Linear(channels, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.blocks(x)
        x = self.pool(x).flatten(1)
        return self.head(x)

    def count_params(self) -> int:
        return sum(p.numel() for p in self.parameters())
