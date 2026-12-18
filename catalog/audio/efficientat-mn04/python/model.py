"""EfficientAT MN04 -- MobileNetV3 width-0.4 audio tagger.

Vendored from fschmid56/EfficientAT (MIT license, Schmid et al.,
"Efficient Large-Scale Audio Tagging via Transformer-to-CNN Knowledge
Distillation", ICASSP 2023). The 0.4 width variant is ~1 M parameters
trained on AudioSet (527 classes). Architecture preserved exactly so
the upstream `mn04_as_mAP_432.pt` checkpoint loads with strict matching.
"""
from __future__ import annotations

import math
from functools import partial
from typing import Callable, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torchvision.ops.misc import Conv2dNormActivation as ConvNormActivation


# --------------------------------------------------------------------------- #
# utils
# --------------------------------------------------------------------------- #


def _make_divisible(v: float, divisor: int, min_value: Optional[int] = None) -> int:
    if min_value is None:
        min_value = divisor
    new_v = max(min_value, int(v + divisor / 2) // divisor * divisor)
    if new_v < 0.9 * v:
        new_v += divisor
    return new_v


def _cnn_out_size(in_size: int, padding: int, dilation: int, kernel: int, stride: int) -> int:
    s = in_size + 2 * padding - dilation * (kernel - 1) - 1
    return math.floor(s / stride + 1)


# --------------------------------------------------------------------------- #
# blocks
# --------------------------------------------------------------------------- #


class _SqueezeExcitation(nn.Module):
    def __init__(
        self,
        input_dim: int,
        squeeze_dim: int,
        se_dim: int,
        activation: Callable[..., nn.Module] = nn.ReLU,
        scale_activation: Callable[..., nn.Module] = nn.Sigmoid,
    ) -> None:
        super().__init__()
        self.fc1 = nn.Linear(input_dim, squeeze_dim)
        self.fc2 = nn.Linear(squeeze_dim, input_dim)
        assert se_dim in [1, 2, 3]
        self.se_dim = [1, 2, 3]
        self.se_dim.remove(se_dim)
        self.activation = activation()
        self.scale_activation = scale_activation()

    def _scale(self, x: Tensor) -> Tensor:
        scale = torch.mean(x, self.se_dim, keepdim=True)
        shape = scale.size()
        scale = self.fc1(scale.squeeze(2).squeeze(2))
        scale = self.activation(scale)
        scale = self.fc2(scale)
        return self.scale_activation(scale).view(shape)

    def forward(self, x: Tensor) -> Tensor:
        return self._scale(x) * x


class _ConcurrentSEBlock(nn.Module):
    def __init__(self, c_dim: int, f_dim: int, t_dim: int, se_cnf: Dict) -> None:
        super().__init__()
        dims = [c_dim, f_dim, t_dim]
        self.conc_se_layers = nn.ModuleList()
        for d in se_cnf["se_dims"]:
            input_dim = dims[d - 1]
            squeeze_dim = _make_divisible(input_dim // se_cnf["se_r"], 8)
            self.conc_se_layers.append(_SqueezeExcitation(input_dim, squeeze_dim, d))
        agg = se_cnf["se_agg"]
        if agg == "max":
            self.agg_op = lambda x: torch.max(x, dim=0)[0]
        elif agg == "avg":
            self.agg_op = lambda x: torch.mean(x, dim=0)
        elif agg == "add":
            self.agg_op = lambda x: torch.sum(x, dim=0)
        elif agg == "min":
            self.agg_op = lambda x: torch.min(x, dim=0)[0]
        else:
            raise NotImplementedError(f"SE aggregation '{agg}' not implemented")

    def forward(self, x: Tensor) -> Tensor:
        outs = [se(x) for se in self.conc_se_layers]
        return self.agg_op(torch.stack(outs, dim=0))


class _InvertedResidualConfig:
    def __init__(
        self,
        input_channels: int,
        kernel: int,
        expanded_channels: int,
        out_channels: int,
        use_se: bool,
        activation: str,
        stride: int,
        dilation: int,
        width_mult: float,
    ) -> None:
        self.input_channels = self.adjust_channels(input_channels, width_mult)
        self.kernel = kernel
        self.expanded_channels = self.adjust_channels(expanded_channels, width_mult)
        self.out_channels = self.adjust_channels(out_channels, width_mult)
        self.use_se = use_se
        self.use_hs = activation == "HS"
        self.stride = stride
        self.dilation = dilation
        self.f_dim: Optional[int] = None
        self.t_dim: Optional[int] = None

    @staticmethod
    def adjust_channels(channels: int, width_mult: float) -> int:
        return _make_divisible(channels * width_mult, 8)

    def out_size(self, in_size: int) -> int:
        padding = (self.kernel - 1) // 2 * self.dilation
        return _cnn_out_size(in_size, padding, self.dilation, self.kernel, self.stride)


class _InvertedResidual(nn.Module):
    def __init__(
        self,
        cnf: _InvertedResidualConfig,
        se_cnf: Dict,
        norm_layer: Callable[..., nn.Module],
        depthwise_norm_layer: Callable[..., nn.Module],
    ) -> None:
        super().__init__()
        if not (1 <= cnf.stride <= 2):
            raise ValueError("illegal stride value")

        self.use_res_connect = (
            cnf.stride == 1 and cnf.input_channels == cnf.out_channels
        )
        layers: List[nn.Module] = []
        activation_layer = nn.Hardswish if cnf.use_hs else nn.ReLU

        # expand
        if cnf.expanded_channels != cnf.input_channels:
            layers.append(
                ConvNormActivation(
                    cnf.input_channels,
                    cnf.expanded_channels,
                    kernel_size=1,
                    norm_layer=norm_layer,
                    activation_layer=activation_layer,
                )
            )

        # depthwise
        stride = 1 if cnf.dilation > 1 else cnf.stride
        layers.append(
            ConvNormActivation(
                cnf.expanded_channels,
                cnf.expanded_channels,
                kernel_size=cnf.kernel,
                stride=stride,
                dilation=cnf.dilation,
                groups=cnf.expanded_channels,
                norm_layer=depthwise_norm_layer,
                activation_layer=activation_layer,
            )
        )
        if cnf.use_se and se_cnf["se_dims"] is not None:
            layers.append(_ConcurrentSEBlock(cnf.expanded_channels, cnf.f_dim, cnf.t_dim, se_cnf))

        # project
        layers.append(
            ConvNormActivation(
                cnf.expanded_channels,
                cnf.out_channels,
                kernel_size=1,
                norm_layer=norm_layer,
                activation_layer=None,
            )
        )

        self.block = nn.Sequential(*layers)
        self.out_channels = cnf.out_channels

    def forward(self, x: Tensor) -> Tensor:
        out = self.block(x)
        if self.use_res_connect:
            out = out + x
        return out


# --------------------------------------------------------------------------- #
# main model
# --------------------------------------------------------------------------- #


class EfficientATMN04(nn.Module):
    """MobileNetV3 width-0.4 audio tagger for 527 AudioSet classes.

    Input: (batch, 1, 128, T) log-mel spectrogram (T ~ 1000 frames for 10 s
    of 32 kHz audio with hop=10 ms). Output: (batch, 527) raw logits;
    apply sigmoid for multi-label probabilities.

    Forward returns ``(logits, features)`` to match the upstream signature;
    callers that just want logits should index ``[0]``.
    """

    def __init__(self, num_classes: int = 527, width_mult: float = 0.4,
                 input_dim_f: int = 128, input_dim_t: int = 1000) -> None:
        super().__init__()
        norm_layer = partial(nn.BatchNorm2d, eps=0.001, momentum=0.01)
        depthwise_norm_layer = norm_layer

        # MobileNetV3-Large block configuration, scaled by width_mult.
        bneck_conf = partial(_InvertedResidualConfig, width_mult=width_mult)
        adjust = partial(_InvertedResidualConfig.adjust_channels, width_mult=width_mult)
        strides = (2, 2, 2, 2)
        cfg: List[_InvertedResidualConfig] = [
            bneck_conf(16, 3, 16, 16, False, "RE", 1, 1),
            bneck_conf(16, 3, 64, 24, False, "RE", strides[0], 1),
            bneck_conf(24, 3, 72, 24, False, "RE", 1, 1),
            bneck_conf(24, 5, 72, 40, True, "RE", strides[1], 1),
            bneck_conf(40, 5, 120, 40, True, "RE", 1, 1),
            bneck_conf(40, 5, 120, 40, True, "RE", 1, 1),
            bneck_conf(40, 3, 240, 80, False, "HS", strides[2], 1),
            bneck_conf(80, 3, 200, 80, False, "HS", 1, 1),
            bneck_conf(80, 3, 184, 80, False, "HS", 1, 1),
            bneck_conf(80, 3, 184, 80, False, "HS", 1, 1),
            bneck_conf(80, 3, 480, 112, True, "HS", 1, 1),
            bneck_conf(112, 3, 672, 112, True, "HS", 1, 1),
            bneck_conf(112, 5, 672, 160, True, "HS", strides[3], 1),
            bneck_conf(160, 5, 960, 160, True, "HS", 1, 1),
            bneck_conf(160, 5, 960, 160, True, "HS", 1, 1),
        ]
        last_channel = adjust(1280)

        # Apply Squeeze-Excitation on the channel dimension only.
        se_conf = dict(se_dims=[1], se_agg="max", se_r=4)

        layers: List[nn.Module] = []
        firstconv_output_channels = cfg[0].input_channels
        layers.append(
            ConvNormActivation(
                1,
                firstconv_output_channels,
                kernel_size=3,
                stride=2,
                norm_layer=norm_layer,
                activation_layer=nn.Hardswish,
            )
        )
        f_dim = _cnn_out_size(input_dim_f, 1, 1, 3, 2)
        t_dim = _cnn_out_size(input_dim_t, 1, 1, 3, 2)
        for c in cfg:
            f_dim = c.out_size(f_dim)
            t_dim = c.out_size(t_dim)
            c.f_dim, c.t_dim = f_dim, t_dim
            layers.append(_InvertedResidual(c, se_conf, norm_layer, depthwise_norm_layer))

        last_input = cfg[-1].out_channels
        last_output = 6 * last_input
        layers.append(
            ConvNormActivation(
                last_input,
                last_output,
                kernel_size=1,
                norm_layer=norm_layer,
                activation_layer=nn.Hardswish,
            )
        )
        self.features = nn.Sequential(*layers)

        # MLP classifier head.
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(start_dim=1),
            nn.Linear(last_output, last_channel),
            nn.Hardswish(inplace=True),
            nn.Dropout(p=0.2, inplace=True),
            nn.Linear(last_channel, num_classes),
        )

    def forward(self, x: Tensor) -> Union[Tensor, Tuple[Tensor, Tensor]]:
        for layer in self.features:
            x = layer(x)
        features = F.adaptive_avg_pool2d(x, (1, 1)).squeeze()
        logits = self.classifier(x).squeeze()
        if features.dim() == 1 and logits.dim() == 1:
            features = features.unsqueeze(0)
            logits = logits.unsqueeze(0)
        return logits, features

    def count_params(self) -> int:
        return sum(p.numel() for p in self.parameters())
