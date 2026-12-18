# Copyright © 2026 Analog Devices, Inc.
"""ESC-CNN-Micro -- depthwise-separable CNN for environmental sound classification.

Follows Nordby (2020), designed for STM32-class microcontrollers.
A stem conv plus 4 DS-Conv blocks with stride-2 downsampling, global
average pool, linear head.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class _DSBlock(nn.Module):
    """Depthwise-separable conv2d block with optional stride for downsampling."""

    def __init__(self, in_ch: int, out_ch: int, kernel: int = 3,
                 stride: int = 1) -> None:
        super().__init__()
        pad = kernel // 2
        self.dw = nn.Conv2d(in_ch, in_ch, kernel, stride=stride, padding=pad,
                            groups=in_ch, bias=False)
        self.pw = nn.Conv2d(in_ch, out_ch, 1, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.pw(self.dw(x))))


class ESCCNN(nn.Module):
    """DS-CNN for environmental sound classification.

    Input: (batch, 1, 30, 40) log-mel spectrogram.
    Output: (batch, num_classes) class logits. The shipped checkpoint has
    30 classes, named in its `labels` entry.
    """

    def __init__(self, num_classes: int = 30) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, 48, 3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True),
        )
        self.blocks = nn.Sequential(
            _DSBlock(48, 48, kernel=3, stride=2),   # 30x40 -> 15x20
            _DSBlock(48, 96, kernel=3, stride=2),   # 15x20 -> 8x10
            _DSBlock(96, 96, kernel=3, stride=2),   # 8x10  -> 4x5
            _DSBlock(96, 96, kernel=3, stride=1),   # 4x5   -> 4x5
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Linear(96, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.blocks(x)
        x = self.pool(x).flatten(1)
        return self.head(x)

    def count_params(self) -> int:
        return sum(p.numel() for p in self.parameters())
