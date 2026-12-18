# Copyright © 2026 Analog Devices, Inc.
"""CP-Mobile architecture -- inverted-bottleneck MobileNet with broadcasting residual.

Follows Schmid, Koutini, & Widmer (DCASE 2023 Task 1 winner).
The shipped bc=30 build has a 30-class head.

Broadcasting residual: each block adds a frequency-pooled copy of its
input to its output. This stabilises gradient flow through the narrow
bottleneck without adding meaningful parameter count.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class BroadcastResBlock(nn.Module):
    """Inverted-bottleneck block with a broadcasting residual connection."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        expand: int = 2,
        stride: tuple[int, int] = (1, 1),
        kernel: tuple[int, int] = (3, 3),
    ) -> None:
        super().__init__()
        mid = in_ch * expand
        pad = (kernel[0] // 2, kernel[1] // 2)
        self.expand = nn.Sequential(
            nn.Conv2d(in_ch, mid, 1, bias=False),
            nn.BatchNorm2d(mid),
            nn.ReLU6(inplace=True),
        )
        self.dw = nn.Sequential(
            nn.Conv2d(mid, mid, kernel, stride=stride, padding=pad, groups=mid, bias=False),
            nn.BatchNorm2d(mid),
            nn.ReLU6(inplace=True),
        )
        self.project = nn.Sequential(
            nn.Conv2d(mid, out_ch, 1, bias=False),
            nn.BatchNorm2d(out_ch),
        )
        # Broadcasting residual: pool over frequency, broadcast back.
        self.need_broadcast = True
        self.bc_pool = nn.AdaptiveAvgPool2d((1, None))
        self.bc_conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 1, bias=False),
            nn.BatchNorm2d(out_ch),
        )
        self.stride = stride

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.project(self.dw(self.expand(x)))
        # Broadcasting residual: frequency-pooled input projected to match out_ch.
        bc = self.bc_pool(x)
        bc = self.bc_conv(bc)
        # Downsample time dim if stride > 1 on the time axis.
        if self.stride[1] > 1:
            bc = nn.functional.adaptive_avg_pool2d(bc, (1, out.shape[3]))
        bc = bc.expand_as(out)
        return nn.functional.relu6(out + bc)


class CPMobileASC(nn.Module):
    """CP-Mobile bc=30 for environmental sound classification.

    Input: (batch, 1, 256, 100) log-mel spectrogram.
    Output: (batch, num_classes) class logits (30 for the shipped checkpoint).
    """

    def __init__(self, num_classes: int = 30, bc: int = 30) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, bc, 3, stride=(2, 2), padding=1, bias=False),
            nn.BatchNorm2d(bc),
            nn.ReLU6(inplace=True),
        )
        self.blocks = nn.Sequential(
            BroadcastResBlock(bc, bc, expand=2, stride=(2, 2)),
            BroadcastResBlock(bc, bc * 2, expand=2, stride=(2, 2)),
            BroadcastResBlock(bc * 2, bc * 2, expand=2, stride=(1, 1)),
            BroadcastResBlock(bc * 2, bc * 2, expand=2, stride=(2, 2)),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Linear(bc * 2, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.blocks(x)
        x = self.pool(x).flatten(1)
        return self.head(x)

    def count_params(self) -> int:
        return sum(p.numel() for p in self.parameters())
