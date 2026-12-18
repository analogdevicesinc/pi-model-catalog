"""Speech-Intent-Micro architecture -- 2D CNN with multi-head intent output."""
from __future__ import annotations

import torch
import torch.nn as nn


class SpeechIntentMicro(nn.Module):
    """2D CNN that maps MFCC features to action/object/location intent triples.

    Input: (batch, 1, 13, 50) -- 13 MFCC coefficients, 50 frames (1.6 s).
    Output: tuple of (action_logits, object_logits, location_logits).
    """

    def __init__(
        self,
        n_mfcc: int = 13,
        n_frames: int = 50,
        n_actions: int = 4,
        n_objects: int = 5,
        n_locations: int = 4,
    ) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.ReLU(),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.action_head = nn.Linear(32, n_actions)
        self.object_head = nn.Linear(32, n_objects)
        self.location_head = nn.Linear(32, n_locations)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        h = self.pool(self.conv(x)).squeeze(-1).squeeze(-1)
        return self.action_head(h), self.object_head(h), self.location_head(h)
