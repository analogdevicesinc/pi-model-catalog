# Copyright © 2026 Analog Devices, Inc.
"""L2CS-Gaze: compact gaze regressor over a 224x224 face crop.

Upstream L2CS-Net is a ResNet-50 backbone (about 24M parameters) with
one head per angle, each trained with a binned classification loss plus
a regression loss on the expected angle. This model keeps only the
two-head layout: a compact depthwise-separable trunk (about 65K
parameters) feeds two direct regressors, one linear unit per angle
through tanh, with no bins.

Output: two scalars in degrees (pitch, yaw) in [-90, 90].
"""
from __future__ import annotations

import torch
import torch.nn as nn


class DWSep(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1) -> None:
        super().__init__()
        self.dw = nn.Conv2d(in_ch, in_ch, 3, stride=stride, padding=1,
                            groups=in_ch, bias=False)
        self.bn1 = nn.BatchNorm2d(in_ch)
        self.pw = nn.Conv2d(in_ch, out_ch, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.act = nn.ReLU6(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.act(self.bn1(self.dw(x)))
        return self.act(self.bn2(self.pw(x)))


class L2CSGaze(nn.Module):
    """Shared trunk + two regression heads for (pitch, yaw) in degrees."""

    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 16, 3, stride=2, padding=1, bias=False),  # 112
            nn.BatchNorm2d(16),
            nn.ReLU6(inplace=True),
        )
        self.trunk = nn.Sequential(
            DWSep(16, 32, stride=2),    # 56
            DWSep(32, 64, stride=2),    # 28
            DWSep(64, 96, stride=2),    # 14
            DWSep(96, 128),
            DWSep(128, 128, stride=2),  # 7
            DWSep(128, 160),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head_pitch = nn.Linear(160, 1)
        self.head_yaw = nn.Linear(160, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.trunk(x)
        x = self.pool(x).flatten(1)
        # Output in degrees; tanh * 90 keeps outputs in a plausible range.
        pitch = torch.tanh(self.head_pitch(x)) * 90.0
        yaw = torch.tanh(self.head_yaw(x)) * 90.0
        return torch.cat([pitch, yaw], dim=1)  # (B, 2)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
