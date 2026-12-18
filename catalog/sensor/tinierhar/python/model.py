# Copyright © 2026 Analog Devices, Inc.
"""TinierHAR architecture: depthwise-separable Conv1d + 1-layer GRU."""
from __future__ import annotations

import torch
import torch.nn as nn


class DWSepBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1, kernel: int = 5) -> None:
        super().__init__()
        self.dw = nn.Conv1d(in_ch, in_ch, kernel, stride=stride, padding=kernel // 2, groups=in_ch)
        self.pw = nn.Conv1d(in_ch, out_ch, 1)
        self.bn = nn.BatchNorm1d(out_ch)
        self.act = nn.Hardswish()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.pw(self.dw(x))))


class TinierHAR(nn.Module):
    def __init__(self, in_channels: int = 6, num_classes: int = 3) -> None:
        super().__init__()
        self.b1 = DWSepBlock(in_channels, 16)
        self.b2 = DWSepBlock(16, 24, stride=2)
        self.b3 = DWSepBlock(24, 32, stride=2)
        self.b4 = DWSepBlock(32, 48)
        self.gru = nn.GRU(48, 32, batch_first=True)
        self.head = nn.Linear(32, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.b1(x)
        x = self.b2(x)
        x = self.b3(x)
        x = self.b4(x)
        y, _ = self.gru(x.transpose(1, 2))
        return self.head(y.mean(dim=1))
