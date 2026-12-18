"""EfficientSED fmn04+tf-104: frame-level sound event detection, 447 AudioSet Strong classes.

The architecture follows theMoro/EfficientSED (MIT, Morocutti et al., EUSIPCO 2025)
closely enough that the upstream checkpoint loads with strict key matching:

    16 kHz waveform
      -> compute_features: pre-emphasis 0.97, STFT 512 / hop 160 / 400-sample symmetric Hann,
         128 triangular mel bands (0-7000 Hz), natural log, (x + 4.5) / 5
      -> frame-wise MobileNetV3, width 0.4: 1000 mel frames -> 250 frames x 384 channels
      -> Linear 384 -> 104
      -> 2 x RoFormer block (4 heads x 26 dims, rotary positions, per-head sigmoid gate,
         RMSNorm, GELU MLP x4)
      -> RMSNorm -> Linear 104 -> 447 -> sigmoid

One call covers one 10 s window: 1000 mel frames at 10 ms in, 250 frames of independent class
probabilities at 40 ms out. ``EfficientSED(with_transformer=False)`` is the same backbone with
the class head directly on the 384 backbone channels, which is how the upstream ``fmn04`` model
is built.
"""
from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Front end
# ---------------------------------------------------------------------------
SAMPLE_RATE = 16000
N_FFT = 512
WIN_LENGTH = 400          # symmetric Hann, centred inside the 512-sample frame
HOP_LENGTH = 160                 # 10 ms
N_MELS = 128
FMIN_HZ = 0.0
FMAX_HZ = 7000.0          # the upstream front end stops 1 kHz below Nyquist
PREEMPHASIS = 0.97
LOG_EPS = 1e-7
NORM_OFFSET = 4.5
NORM_SCALE = 5.0

WINDOW_SAMPLES = 160000   # one call is 10 s of audio
N_FRAMES = 1000         # mel frames per call
OUT_FRAMES = 250          # output frames per call, 40 ms each
FRAME_SEC = WINDOW_SAMPLES / SAMPLE_RATE / OUT_FRAMES
# Samples of context read either side of a window. With them, mel frame k of the window is
# centred on window sample 160 * k, the same alignment the checkpoint was trained with, and the
# frame count comes out at exactly N_FRAMES without padding inside the front end.
CONTEXT = N_FFT // 2
BUFFER_SAMPLES = WINDOW_SAMPLES + 2 * CONTEXT


def kaldi_mel_banks(n_mels: int = N_MELS, n_fft: int = N_FFT, sr: int = SAMPLE_RATE,
                    fmin: float = FMIN_HZ, fmax: float = FMAX_HZ) -> np.ndarray:
    """Triangular mel filters, (n_mels, n_fft // 2 + 1), float32.

    Kaldi's construction: the triangles are linear on the mel scale 1127 ln(1 + f / 700), have
    unit peak and no area normalisation, and cover the first n_fft // 2 bins. The Nyquist bin
    gets a zero column. This is the filter bank the checkpoint was trained on; a Slaney-normalised
    bank is a different feature.
    """
    def mel(f):
        return 1127.0 * np.log(1.0 + np.asarray(f, dtype=np.float64) / 700.0)

    n_bins = n_fft // 2
    lo, hi = mel(fmin), mel(fmax)
    delta = (hi - lo) / (n_mels + 1)
    b = np.arange(n_mels, dtype=np.float64)[:, None]
    left, center, right = lo + b * delta, lo + (b + 1) * delta, lo + (b + 2) * delta
    m = mel((sr / n_fft) * np.arange(n_bins, dtype=np.float64))[None, :]
    up = (m - left) / (center - left)
    down = (right - m) / (right - center)
    bank = np.maximum(0.0, np.minimum(up, down))
    return np.pad(bank, ((0, 0), (0, 1))).astype(np.float32)


def analysis_window() -> np.ndarray:
    """The 512-sample analysis window: 56 zeros, a 400-sample symmetric Hann, 56 zeros."""
    k = np.arange(WIN_LENGTH, dtype=np.float64)
    hann = 0.5 - 0.5 * np.cos(2.0 * math.pi * k / (WIN_LENGTH - 1))
    left = (N_FFT - WIN_LENGTH) // 2
    return np.pad(hann, (left, N_FFT - WIN_LENGTH - left)).astype(np.float32)


_MEL_BANK = torch.from_numpy(kaldi_mel_banks())
_WINDOW = torch.from_numpy(analysis_window())


def compute_features(audio) -> torch.Tensor:
    """Normalised log-mel of a 16 kHz mono buffer, shape (1, 1, 128, n_frames).

    Pre-emphasis ``y[n] = x[n + 1] - 0.97 x[n]`` runs over the whole buffer first, then frames of
    512 samples advance by 160 with no centring and no padding, so a buffer of L samples gives
    ``(L - 1 - 512) // 160 + 1`` frames. A buffer of BUFFER_SAMPLES (10 s plus 256 samples of
    context either side) gives exactly N_FRAMES.
    """
    x = torch.as_tensor(np.asarray(audio, dtype=np.float32)).reshape(-1)
    y = x[1:] - PREEMPHASIS * x[:-1]
    if y.numel() < N_FFT:
        raise ValueError(f"need at least {N_FFT + 1} samples, got {x.numel()}")
    spec = torch.stft(y, n_fft=N_FFT, hop_length=HOP_LENGTH, win_length=N_FFT, window=_WINDOW,
                      center=False, return_complex=True)
    power = spec.real * spec.real + spec.imag * spec.imag          # (257, frames)
    mel = torch.matmul(_MEL_BANK, power)                            # (128, frames)
    logmel = torch.log(torch.clamp(mel, min=LOG_EPS))
    return ((logmel + NORM_OFFSET) / NORM_SCALE)[None, None]


def window_buffer(audio: np.ndarray, start: int) -> np.ndarray:
    """``audio[start - CONTEXT : start + WINDOW_SAMPLES + CONTEXT]``, zero outside the clip."""
    out = np.zeros(BUFFER_SAMPLES, dtype=np.float32)
    lo, hi = start - CONTEXT, start + WINDOW_SAMPLES + CONTEXT
    src_lo, src_hi = max(lo, 0), min(hi, len(audio))
    if src_hi > src_lo:
        out[src_lo - lo:src_hi - lo] = audio[src_lo:src_hi]
    return out


# ---------------------------------------------------------------------------
# Frame-wise MobileNetV3 (width 0.4)
# ---------------------------------------------------------------------------
def _make_divisible(v: float, divisor: int = 8) -> int:
    new_v = max(divisor, int(v + divisor / 2) // divisor * divisor)
    if new_v < 0.9 * v:
        new_v += divisor
    return new_v


class _ConvBNAct(nn.Sequential):
    """Conv2d (no bias) -> BatchNorm2d -> optional activation, keys 0 / 1 / 2."""

    def __init__(self, cin: int, cout: int, kernel: int, stride=(1, 1), groups: int = 1,
                 act: type[nn.Module] | None = None) -> None:
        layers: list[nn.Module] = [
            nn.Conv2d(cin, cout, kernel, stride=stride, padding=(kernel - 1) // 2,
                      groups=groups, bias=False),
            nn.BatchNorm2d(cout, eps=0.001, momentum=0.01),
        ]
        if act is not None:
            layers.append(act())
        super().__init__(*layers)


class _SqueezeExcitation(nn.Module):
    """Channel squeeze-excitation: mean over frequency and time, two linears, sigmoid gate."""

    def __init__(self, channels: int, squeeze: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(channels, squeeze)
        self.fc2 = nn.Linear(squeeze, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s = x.mean(dim=(2, 3))
        s = torch.sigmoid(self.fc2(F.relu(self.fc1(s))))
        return x * s[:, :, None, None]


class _ConcurrentSE(nn.Module):
    """The upstream container around one squeeze-excitation layer (channel dimension only)."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conc_se_layers = nn.ModuleList([_SqueezeExcitation(channels, _make_divisible(channels // 4))])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conc_se_layers[0](x)


class _InvertedResidual(nn.Module):
    def __init__(self, cin: int, kernel: int, expand: int, cout: int, use_se: bool,
                 hardswish: bool, stride: tuple[int, int]) -> None:
        super().__init__()
        act = nn.Hardswish if hardswish else nn.ReLU
        layers: list[nn.Module] = []
        if expand != cin:
            layers.append(_ConvBNAct(cin, expand, 1, act=act))
        layers.append(_ConvBNAct(expand, expand, kernel, stride=stride, groups=expand, act=act))
        if use_se:
            layers.append(_ConcurrentSE(expand))
        layers.append(_ConvBNAct(expand, cout, 1, act=None))
        self.block = nn.Sequential(*layers)
        self.use_res_connect = stride == (1, 1) and cin == cout

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.block(x)
        return out + x if self.use_res_connect else out


# (in, kernel, expanded, out, squeeze-excitation, hardswish) at width 1.0, then the
# (frequency, time) stride of each block. Time is downsampled by 2 in the stem and block 1 only,
# so 1000 mel frames become 250; frequency is downsampled 128x down to a single band.
_BLOCKS = (
    (16, 3, 16, 16, False, False), (16, 3, 64, 24, False, False), (24, 3, 72, 24, False, False),
    (24, 5, 72, 40, True, False), (40, 5, 120, 40, True, False), (40, 5, 120, 40, True, False),
    (40, 3, 240, 80, False, True), (80, 3, 200, 80, False, True), (80, 3, 184, 80, False, True),
    (80, 3, 184, 80, False, True), (80, 3, 480, 112, True, True), (112, 3, 672, 112, True, True),
    (112, 5, 672, 160, True, True), (160, 5, 960, 160, True, True), (160, 5, 960, 160, True, True),
)
_F_STRIDES = (1, 2, 2, 1, 1, 2, 1, 2, 1, 1, 2, 1, 1, 1, 2)
_T_STRIDES = (1, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1)


class FrameMobileNet(nn.Module):
    """(B, 1, 128, T) normalised log-mel -> (B, T / 4, 384) frame embeddings."""

    def __init__(self, width_mult: float = 0.4) -> None:
        super().__init__()
        w = lambda c: _make_divisible(c * width_mult)  # noqa: E731
        layers: list[nn.Module] = [_ConvBNAct(1, w(16), 3, stride=(2, 2), act=nn.Hardswish)]
        for (cin, k, exp, cout, se, hs), fs, ts in zip(_BLOCKS, _F_STRIDES, _T_STRIDES):
            layers.append(_InvertedResidual(w(cin), k, w(exp), w(cout), se, hs, (fs, ts)))
        last_in = w(_BLOCKS[-1][3])
        self.out_channels = 6 * last_in
        layers.append(_ConvBNAct(last_in, self.out_channels, 1, act=nn.Hardswish))
        self.features = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)                       # (B, 384, 1, T / 4)
        return x.squeeze(2).permute(0, 2, 1)       # (B, T / 4, 384)


# ---------------------------------------------------------------------------
# RoFormer sequence head
# ---------------------------------------------------------------------------
class RMSNorm(nn.Module):
    """``x / ||x|| * sqrt(dim) * gamma``, the upstream form (unit RMS times a learned gain)."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.scale = dim ** 0.5
        self.gamma = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(x, dim=-1) * self.scale * self.gamma


class RotaryPositions(nn.Module):
    """Rotary position encoding with interleaved pairs, 13 frequencies for a 26-dim head."""

    def __init__(self, dim_head: int, theta: float = 10000.0) -> None:
        super().__init__()
        freqs = 1.0 / (theta ** (torch.arange(0, dim_head, 2)[: dim_head // 2].float() / dim_head))
        self.freqs = nn.Parameter(freqs, requires_grad=False)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        """Rotate (B, H, T, D) queries or keys by their position along T."""
        n = t.shape[-2]
        pos = torch.arange(n, device=t.device, dtype=self.freqs.dtype)
        ang = (pos[:, None] * self.freqs[None, :]).repeat_interleave(2, dim=-1)   # (T, D)
        pairs = t.unflatten(-1, (-1, 2))
        rotated = torch.stack((-pairs[..., 1], pairs[..., 0]), dim=-1).flatten(-2)
        return t * ang.cos() + rotated * ang.sin()


class Attention(nn.Module):
    def __init__(self, dim: int, heads: int, dim_head: int) -> None:
        super().__init__()
        self.heads, self.dim_head = heads, dim_head
        self.pos_encoding = RotaryPositions(dim_head)
        self.norm = RMSNorm(dim)
        self.to_qkv = nn.Linear(dim, 3 * heads * dim_head, bias=False)
        self.to_gates = nn.Linear(dim, heads)
        self.to_out = nn.Sequential(nn.Linear(heads * dim_head, dim, bias=False))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, _ = x.shape
        x = self.norm(x)
        qkv = self.to_qkv(x).reshape(b, n, 3, self.heads, self.dim_head).permute(2, 0, 3, 1, 4)
        q = self.pos_encoding(qkv[0])
        k = self.pos_encoding(qkv[1])
        v = qkv[2]
        scores = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(self.dim_head)
        out = torch.matmul(torch.softmax(scores, dim=-1), v)                  # (B, H, T, D)
        gates = torch.sigmoid(self.to_gates(x)).permute(0, 2, 1)[..., None]   # (B, H, T, 1)
        out = (out * gates).permute(0, 2, 1, 3).reshape(b, n, self.heads * self.dim_head)
        return self.to_out(out)


class FeedForward(nn.Module):
    def __init__(self, dim: int, mult: int = 4) -> None:
        super().__init__()
        # Indices 3 and 5 are the upstream dropout slots, identity at inference.
        self.net = nn.Sequential(RMSNorm(dim), nn.Linear(dim, dim * mult), nn.GELU(),
                                 nn.Identity(), nn.Linear(dim * mult, dim), nn.Identity())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TransformerBlock(nn.Module):
    def __init__(self, dim: int, depth: int, heads: int, dim_head: int) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            [nn.ModuleList([Attention(dim, heads, dim_head), FeedForward(dim)]) for _ in range(depth)])
        self.norm = RMSNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for attn, ff in self.layers:
            x = attn(x) + x
            x = ff(x) + x
        return self.norm(x)


# ---------------------------------------------------------------------------
# Whole model
# ---------------------------------------------------------------------------
N_CLASSES = 447


class EfficientSED(nn.Module):
    """(B, 1, 128, 1000) normalised log-mel -> (B, 250, 447) frame-level class probabilities.

    Built with ``logits=True`` it returns the class-head logits instead, the output the compiled
    Ethos-U program ends at; the sigmoid over them is then the caller's.
    """

    def __init__(self, n_classes: int = N_CLASSES, with_transformer: bool = True,
                 seq_dim: int = 104, depth: int = 2, heads: int = 4, logits: bool = False) -> None:
        super().__init__()
        self.logits = logits
        self.model = FrameMobileNet(width_mult=0.4)
        embed = self.model.out_channels
        if with_transformer:
            self.seq_model = nn.Sequential(nn.Linear(embed, seq_dim),
                                           TransformerBlock(seq_dim, depth, heads, seq_dim // heads))
            feat = seq_dim
        else:
            self.seq_model = nn.Identity()
            feat = embed
        self.strong_head = nn.Linear(feat, n_classes)

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        x = self.model(mel)
        if x.shape[1] != OUT_FRAMES:
            # The head was trained on 250-frame sequences; resample any other length onto them.
            t = x.transpose(1, 2)
            t = (F.adaptive_avg_pool1d(t, OUT_FRAMES) if x.shape[1] > OUT_FRAMES
                 else F.interpolate(t, size=OUT_FRAMES, mode="linear"))
            x = t.transpose(1, 2)
        y = self.strong_head(self.seq_model(x))
        return y if self.logits else torch.sigmoid(y)

    def count_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


def from_upstream_state_dict(sd: dict) -> dict:
    """An upstream EfficientSED checkpoint (``net.*`` keys) as this module's state dict.

    The clip-level ``weak_head`` is dropped: sound event detection reads the frame-level head only.
    """
    out = {}
    for k, v in sd.items():
        k = k[len("net."):] if k.startswith("net.") else k
        if k.startswith("weak_head."):
            continue
        out[k] = v
    return out


def load_classes(path: Path) -> list[str]:
    """Display names in output order, from the ``index,mid,display_name`` vocabulary file."""
    with Path(path).open(newline="") as f:
        rows = sorted(csv.DictReader(f), key=lambda r: int(r["index"]))
    return [r["display_name"] for r in rows]


def load_mids(path: Path) -> list[str]:
    with Path(path).open(newline="") as f:
        rows = sorted(csv.DictReader(f), key=lambda r: int(r["index"]))
    return [r["mid"] for r in rows]
