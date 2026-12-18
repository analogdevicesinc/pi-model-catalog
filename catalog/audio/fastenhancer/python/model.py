"""FastEnhancer-S: a streaming speech enhancer for 16 kHz mono audio.

The network follows the upstream implementation module for module and parameter
name for parameter name, so the published state dict loads with ``strict=True``:
https://github.com/aask1357/fastenhancer, models/fastenhancer/default/model.py,
MIT License, Copyright (c) 2025 AHN Sung Hwan. The packaging differs in three
ways that change no arithmetic: there is no distributed-training branch,
activations and residual additions are out of place so the graph exports, and
the STFT is written as the per-hop operation a device runs rather than as a
module inside the network.

Signal path, one call per 256-sample hop (16 ms at 16 kHz):

    512-sample window (the previous hop and this one), periodic Hann
    rFFT to 257 bins, Nyquist bin dropped, 256 bins of (real, imag)
    power-law compression                  X * |X|^(0.3 - 1)
    network                                a complex mask per bin
    mask applied, magnitude re-expanded    Y * |Y|^(1/0.3 - 1)
    Nyquist bin restored as zero, irFFT, synthesis window, overlap-add

The output lags the input by one hop, 256 samples.

Network, per frame:

    encoder     a stride-4 convolution over frequency (2 -> 64 channels,
                256 -> 64 bins), then three 3-tap convolutions, SiLU
    pre-net     a fixed linear interpolation 64 -> 36 bins, 1x1 conv 64 -> 48
    3 blocks    GRU(48) along time for each of the 36 bins, its state carried
                from hop to hop, then 4-head self-attention across the 36 bins
                of the current frame; each sub-layer ends in a linear layer
                and a residual addition
    post-net    a fixed interpolation 36 -> 64 bins, 1x1 conv 48 -> 64
    decoder     three convolution pairs fed by encoder skips, then a
                transposed convolution to 256 bins x (real, imag)

The checkpoint stores the network in its training form, with weight
normalisation on the GRU and attention projections and a batch norm after
every convolution. ``load_model`` folds both into plain weights, which is the
form that runs and the form ``count_params`` counts.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.nn.utils.parametrizations import weight_norm as _weight_norm
from torch.nn.utils.parametrize import remove_parametrizations

SAMPLE_RATE = 16000
N_FFT = 512
HOP = 256
#: Bins the network sees. The Nyquist bin is dropped on the way in and
#: restored as zero on the way out.
N_BINS = N_FFT // 2
COMPRESSION = 0.3
MAG_FLOOR = 1.0e-5

CHANNELS = 64
KERNELS = (8, 3, 3, 3)
STRIDE = 4
RF_BLOCKS = 3
RF_CHANNELS = 48
RF_FREQ = 36
RF_HEADS = 4
RF_EPS = 1.0e-5


# --------------------------------------------------------------------- layers

class StridedConv1d(nn.Conv1d):
    """A stride-s convolution written as a reshape and a stride-1 convolution.

    The input's frequency axis is cut into groups of ``s`` bins, the groups are
    stacked as channels, and a kernel of ``k / s`` taps runs over them. The
    arithmetic equals a stride-s, k-tap convolution and the parameter layout is
    the checkpoint's.
    """

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int,
                 stride: int, padding: int) -> None:
        if kernel_size % stride:
            raise ValueError("kernel_size must be a multiple of stride")
        super().__init__(in_channels * stride, out_channels, kernel_size // stride,
                         bias=False)
        self.original_stride = stride
        self.original_padding = padding

    def forward(self, x: Tensor) -> Tensor:
        s, p = self.original_stride, self.original_padding
        x = F.pad(x, (p, p))
        b, c, t = x.shape
        x = x.view(b, c, t // s, s).permute(0, 3, 1, 2).reshape(b, c * s, t // s)
        return super().forward(x)


class ScaledConvTranspose1d(nn.ConvTranspose1d):
    """Transposed convolution whose weight is unit-norm times a learned scale."""

    def __init__(self, *args, normalize: bool = False, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.normalize = normalize
        self.scale = nn.Parameter(torch.ones(1))
        self.reparameterized = True

    @torch.no_grad()
    def fold(self) -> None:
        w = F.normalize(self.weight, dim=(0, 1, 2)) if self.normalize else self.weight
        self.weight.data.copy_(w * self.scale)
        self.reparameterized = False
        self.scale = None

    def forward(self, x: Tensor) -> Tensor:
        w = self.weight
        if self.reparameterized:
            w = (F.normalize(w, dim=(0, 1, 2)) if self.normalize else w) * self.scale
        return F.conv_transpose1d(x, w, self.bias, stride=self.stride,
                                  padding=self.padding,
                                  output_padding=self.output_padding,
                                  groups=self.groups, dilation=self.dilation)


class ChannelsLastBatchNorm(nn.BatchNorm1d):
    """Batch norm over the last axis of a [T, B, F, C] tensor."""

    def forward(self, x: Tensor) -> Tensor:
        t, b, f, c = x.shape
        return super().forward(x.reshape(t * b * f, c, 1)).reshape(t, b, f, c)


def positional_embedding(channels: int, freq: int) -> Tensor:
    """The sinusoidal table the first block's learned embedding started from."""
    f = torch.arange(1, freq + 1, dtype=torch.float32) * (torch.pi / freq)
    c = torch.linspace(0.0, float(np.log(freq - 1)), channels // 2).exp()
    grid = f.view(-1, 1) * c.view(1, -1)
    return torch.cat((grid.sin(), grid.cos()), dim=1)


class Attention(nn.Module):
    """Multi-head self-attention across the frequency bins of one frame."""

    def __init__(self, channels: int, num_heads: int) -> None:
        super().__init__()
        self.head_dim = channels // num_heads
        self.num_heads = num_heads
        self.scale = self.head_dim ** -0.5
        self.qkv = nn.Linear(channels, channels * 3, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        n, f, _ = x.shape                                   # [T*B, F, C]
        qkv = self.qkv(x).reshape(n, f, self.num_heads, -1).transpose(1, 2)
        d = self.head_dim
        q, k, v = qkv[..., :d], qkv[..., d:2 * d], qkv[..., 2 * d:]
        attn = torch.softmax(torch.matmul(q, k.transpose(-1, -2)) * self.scale, dim=-1)
        return torch.matmul(attn, v).transpose(1, 2).reshape(n, f, -1)


class RNNFormerBlock(nn.Module):
    """GRU along time per bin, then attention across bins, both residual."""

    def __init__(self, channels: int, freq: int, num_heads: int,
                 with_embedding: bool) -> None:
        super().__init__()
        self.rnn = nn.GRU(channels, channels, batch_first=False)
        self.rnn_fc = nn.Linear(channels, channels, bias=False)
        self.rnn_post_norm: nn.Module = ChannelsLastBatchNorm(channels, RF_EPS)
        self.attn = Attention(channels, num_heads)
        self.attn_fc = nn.Linear(channels, channels, bias=False)
        self.attn_post_norm: nn.Module = ChannelsLastBatchNorm(channels, RF_EPS)
        self.pe = nn.Parameter(positional_embedding(channels, freq)) if with_embedding else None
        self.rnn = _weight_norm(self.rnn, name="weight_ih_l0")
        self.rnn = _weight_norm(self.rnn, name="weight_hh_l0")
        self.attn.qkv = _weight_norm(self.attn.qkv)
        self.reparameterized = True

    @torch.no_grad()
    def fold(self) -> None:
        if self.reparameterized:
            with torch.enable_grad():
                remove_parametrizations(self.rnn, "weight_ih_l0")
                remove_parametrizations(self.rnn, "weight_hh_l0")
                remove_parametrizations(self.attn.qkv, "weight")
            self.reparameterized = False
        for fc, name in ((self.rnn_fc, "rnn_post_norm"), (self.attn_fc, "attn_post_norm")):
            norm = getattr(self, name)
            if isinstance(norm, nn.Identity):
                continue
            std = norm.running_var.add(norm.eps).sqrt()
            fc.weight.data *= (norm.weight / std).view(-1, 1)
            fc.bias = nn.Parameter(norm.bias - norm.running_mean * norm.weight / std)
            setattr(self, name, nn.Identity())

    def forward(self, x: Tensor, h: Tensor) -> tuple[Tensor, Tensor]:
        t, b, f, c = x.shape                                # [T, B, F, C]
        y, h = self.rnn(x.reshape(t, b * f, c), h)          # h: [1, B*F, C]
        x = x + self.rnn_post_norm(self.rnn_fc(y.reshape(t, b, f, c)))
        if self.pe is not None:
            x = x + self.pe
        y = self.attn(x.reshape(t * b, f, c)).reshape(t, b, f, c)
        return x + self.attn_post_norm(self.attn_fc(y)), h


def interpolation_pair(n_freq: int, n_filter: int) -> tuple[nn.Linear, nn.Linear]:
    """Fixed triangular interpolation between ``n_freq`` and ``n_filter`` bins.

    The weights are buffers, not learned parameters. The checkpoint carries its
    own copies, which load over the tables built here and are the ones the
    network was trained with; the two differ by up to 0.052 in a weight, so a
    network built without loading the checkpoint is not the published one.
    """
    delta = (n_freq - 1) / (n_filter - 1)
    f_filter = torch.linspace(0, n_freq - 1, n_filter)
    f_freqs = torch.linspace(0, n_freq - 1, n_freq)
    down = F.pad((f_filter[1:, None] - f_freqs[None, :]) / delta, (0, 0, 0, 1), value=1.0)
    up = F.pad((f_freqs[None, :] - f_filter[:-1, None]) / delta, (0, 0, 1, 0), value=1.0)
    pre_w = torch.clamp(torch.min(down, up), min=0.0)
    pre_w = pre_w / pre_w.sum(dim=1, keepdim=True)
    post_w = pre_w.transpose(0, 1)
    post_w = post_w / post_w.sum(dim=1, keepdim=True)
    pre = nn.Linear(n_freq, n_filter, bias=False)
    post = nn.Linear(n_filter, n_freq, bias=False)
    del pre.weight, post.weight
    pre.register_buffer("weight", pre_w.contiguous())
    post.register_buffer("weight", post_w.contiguous())
    return pre, post


# -------------------------------------------------------------------- network

class FastEnhancer(nn.Module):
    """Compressed spectrum and three GRU states in, complex mask and states out."""

    def __init__(self) -> None:
        super().__init__()
        c = CHANNELS
        k0 = KERNELS[0]
        self.enc_pre = nn.Sequential(
            StridedConv1d(2, c, k0, STRIDE, (k0 - STRIDE) // 2),
            nn.BatchNorm1d(c), nn.SiLU())
        self.encoder = nn.ModuleList(
            nn.Sequential(nn.Conv1d(c, c, k, padding=(k - 1) // 2, bias=False),
                          nn.BatchNorm1d(c), nn.SiLU())
            for k in KERNELS[1:])
        pre, post = interpolation_pair(N_BINS // STRIDE, RF_FREQ)
        self.rf_pre = nn.Sequential(pre, nn.Conv1d(c, RF_CHANNELS, 1, bias=False),
                                    nn.BatchNorm1d(RF_CHANNELS))
        self.rf_block = nn.ModuleList(
            RNNFormerBlock(RF_CHANNELS, RF_FREQ, RF_HEADS, with_embedding=(i == 0))
            for i in range(RF_BLOCKS))
        self.rf_post = nn.Sequential(post, nn.Conv1d(RF_CHANNELS, c, 1, bias=False),
                                     nn.BatchNorm1d(c))
        self.decoder = nn.ModuleList(
            nn.Sequential(nn.Conv1d(2 * c, c, 1, bias=False), nn.BatchNorm1d(c), nn.SiLU(),
                          nn.Conv1d(c, c, k, padding=(k - 1) // 2, bias=False),
                          nn.BatchNorm1d(c), nn.SiLU())
            for k in reversed(KERNELS[1:]))
        self.dec_post = nn.Sequential(
            nn.Conv1d(2 * c, c, 1, bias=False), nn.BatchNorm1d(c), nn.SiLU(),
            ScaledConvTranspose1d(c, 2, k0, stride=STRIDE, padding=(k0 - STRIDE) // 2,
                                  bias=True, normalize=True))

    @torch.no_grad()
    def fold(self) -> "FastEnhancer":
        """Fold weight normalisation and every batch norm into plain weights."""
        for blk in self.rf_block:
            blk.fold()
        tconv = self.dec_post[-1]
        if isinstance(tconv, ScaledConvTranspose1d) and tconv.reparameterized:
            tconv.fold()

        def merge(conv: nn.Conv1d, norm: nn.BatchNorm1d) -> nn.Conv1d:
            std = norm.running_var.add(norm.eps).sqrt()
            conv.weight.data *= (norm.weight / std).view(-1, 1, 1)
            conv.bias = nn.Parameter(norm.bias - norm.running_mean * norm.weight / std)
            return conv

        if len(self.enc_pre) == 3:
            self.enc_pre = nn.Sequential(merge(self.enc_pre[0], self.enc_pre[1]), self.enc_pre[2])
            self.encoder = nn.ModuleList(nn.Sequential(merge(m[0], m[1]), m[2])
                                         for m in self.encoder)
            self.rf_pre = nn.Sequential(self.rf_pre[0], merge(self.rf_pre[1], self.rf_pre[2]))
            self.rf_post = nn.Sequential(self.rf_post[0], merge(self.rf_post[1], self.rf_post[2]))
            self.decoder = nn.ModuleList(
                nn.Sequential(merge(m[0], m[1]), m[2], merge(m[3], m[4]), m[5])
                for m in self.decoder)
            self.dec_post = nn.Sequential(merge(self.dec_post[0], self.dec_post[1]),
                                          self.dec_post[2], self.dec_post[3])
        return self

    def forward(self, spec: Tensor, h0: Tensor, h1: Tensor, h2: Tensor
                ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """``spec`` [B, 256, T, 2] compressed (real, imag); each state [1, B*36, 48].

        Returns the complex mask [B, 256, T, 2] and the three states after the
        last frame. Every operation except the GRU acts on one frame at a time,
        so T frames in one call equal T calls of one frame with the states
        carried between them.
        """
        b, f, t, _ = spec.shape
        x = spec.permute(0, 2, 3, 1).reshape(b * t, 2, f)
        x = self.enc_pre(x)
        skips = [x]
        for m in self.encoder:
            x = m(x)
            skips.append(x)
        x = self.rf_pre(x)                                  # [B*T, 48, 36]
        _, ch, fr = x.shape
        x = x.reshape(b, t, ch, fr).permute(1, 0, 3, 2)     # [T, B, 36, 48]
        states = []
        for blk, h in zip(self.rf_block, (h0, h1, h2)):
            x, h = blk(x, h)
            states.append(h)
        x = x.permute(1, 0, 3, 2).reshape(b * t, ch, fr)
        x = self.rf_post(x)
        for m in self.decoder:
            x = m(torch.cat([x, skips.pop()], dim=1))
        x = self.dec_post(torch.cat([x, skips.pop()], dim=1))  # [B*T, 2, 256]
        mask = x.reshape(b, t, 2, f).permute(0, 3, 1, 2)
        return mask, states[0], states[1], states[2]


def count_params(net: nn.Module) -> int:
    return int(sum(p.numel() for p in net.parameters()))


def load_model(weights: Path | str) -> FastEnhancer:
    """Build the network, load the committed checkpoint strictly, fold, eval."""
    weights = Path(weights)
    if not weights.is_file():
        raise FileNotFoundError(
            f"expected committed weights at {weights}: run `git lfs pull` from the "
            f"repo root if this is an LFS pointer")
    state = torch.load(weights, map_location="cpu", weights_only=True)
    net = FastEnhancer()
    net.load_state_dict(state, strict=True)
    return net.eval().fold()


def initial_states(batch: int = 1) -> tuple[Tensor, Tensor, Tensor]:
    return tuple(torch.zeros(1, batch * RF_FREQ, RF_CHANNELS) for _ in range(RF_BLOCKS))


# ------------------------------------------------------------------------ DSP

def analysis_window() -> Tensor:
    return torch.hann_window(N_FFT)


def synthesis_window() -> Tensor:
    """Analysis window over the steady-state sum of squared overlapping windows.

    With it, analysis followed by synthesis reconstructs the input exactly
    wherever two frames overlap.
    """
    w = torch.hann_window(N_FFT)
    k = -(-N_FFT // HOP)
    acc = torch.zeros(HOP * (2 * k - 1) + (N_FFT - HOP))
    for j in range(2 * k - 1):
        acc[j * HOP:j * HOP + N_FFT] += w * w
    return w / acc[(k - 1) * HOP:(k - 1) * HOP + N_FFT]


WINDOW = analysis_window()
SYNTH_WINDOW = synthesis_window()


def compress(spec: Tensor) -> Tensor:
    """(real, imag) of every bin scaled so its magnitude becomes |X|^0.3."""
    mag = torch.linalg.norm(spec, dim=-1, keepdim=True).clamp(min=MAG_FLOOR)
    return spec * mag.pow(COMPRESSION - 1.0)


def apply_mask(spec_c: Tensor, mask: Tensor) -> Tensor:
    """Complex product of mask and compressed spectrum, magnitude re-expanded."""
    re, im = spec_c[..., 0], spec_c[..., 1]
    mr, mi = mask[..., 0], mask[..., 1]
    y = torch.stack([re * mr - im * mi, re * mi + im * mr], dim=-1)
    mag = torch.linalg.norm(y, dim=-1, keepdim=True)
    return y * mag.pow(1.0 / COMPRESSION - 1.0)


def frames_to_spectrum(frames: Tensor) -> Tensor:
    """[T, 512] windowed-and-transformed to [1, 256, T, 2] compressed input."""
    spec = torch.view_as_real(torch.fft.rfft(frames * WINDOW, dim=1))[:, :N_BINS]
    return compress(spec.permute(1, 0, 2).unsqueeze(0))


def spectrum_to_frames(y: Tensor) -> Tensor:
    """[1, 256, T, 2] enhanced spectrum to [T, 512] synthesis-windowed frames."""
    y = F.pad(y[0].permute(1, 0, 2), (0, 0, 0, 1))          # [T, 257, 2]
    return torch.fft.irfft(torch.view_as_complex(y.contiguous()), n=N_FFT, dim=1) * SYNTH_WINDOW


def _hops(n: int) -> int:
    """Hops a streaming loop runs to emit every one of ``n`` input samples."""
    return -(-(n + N_FFT - HOP) // HOP)


def compute_features(audio: np.ndarray) -> np.ndarray:
    """The network input for a whole clip: [T, 256, 2] compressed (real, imag).

    Frame t is the 512 samples ending at the end of hop t, with 256 zeros
    before the first sample, which is what the streaming loop sees.
    """
    x = torch.as_tensor(np.asarray(audio, dtype=np.float32)).reshape(-1)
    k = _hops(x.numel())
    padded = torch.zeros((k + 1) * HOP)
    padded[N_FFT - HOP:N_FFT - HOP + x.numel()] = x
    spec = frames_to_spectrum(padded.unfold(0, N_FFT, HOP))
    return spec[0].permute(1, 0, 2).contiguous().numpy()


@torch.inference_mode()
def enhance(net: FastEnhancer, audio: np.ndarray) -> np.ndarray:
    """Enhance a whole clip. Sample for sample what ``FastEnhancerStream`` emits,
    with the one-hop delay removed so output sample i lines up with input i."""
    x = np.asarray(audio, dtype=np.float32).reshape(-1)
    n = x.size
    if n == 0:
        return x.copy()
    k = _hops(n)
    spec_c = torch.from_numpy(compute_features(x)).permute(1, 0, 2).unsqueeze(0)
    mask, _, _, _ = net(spec_c, *initial_states())
    frames = spectrum_to_frames(apply_mask(spec_c, mask))   # [k, 512]
    ola = torch.zeros((k + 1) * HOP)
    for t in range(k):
        ola[t * HOP:t * HOP + N_FFT] += frames[t]
    return ola[N_FFT - HOP:N_FFT - HOP + n].numpy().astype(np.float32)


class FastEnhancerStream:
    """The device loop: 256 samples in, 256 samples out, state carried between.

    State is the previous hop of input (256 samples), the second half of the
    previous synthesis frame (256 samples) and one GRU state per block
    (36 x 48 values, three of them): 5,696 float32 values in all.
    """

    def __init__(self, net: FastEnhancer) -> None:
        self.net = net
        self.reset()

    def reset(self) -> None:
        self.prev = torch.zeros(N_FFT - HOP)
        self.tail = torch.zeros(N_FFT - HOP)
        self.states = initial_states()

    @torch.inference_mode()
    def step(self, hop: np.ndarray) -> np.ndarray:
        x = torch.as_tensor(np.asarray(hop, dtype=np.float32)).reshape(HOP)
        frame = torch.cat([self.prev, x])
        self.prev = frame[HOP:]
        spec_c = frames_to_spectrum(frame.unsqueeze(0))
        mask, *states = self.net(spec_c, *self.states)
        self.states = tuple(states)
        out = spectrum_to_frames(apply_mask(spec_c, mask))[0]
        y = out[:HOP] + self.tail
        self.tail = out[HOP:]
        return y.numpy().astype(np.float32)

    def process(self, audio: np.ndarray) -> np.ndarray:
        """Feed a whole clip hop by hop, then drop the one-hop delay."""
        x = np.asarray(audio, dtype=np.float32).reshape(-1)
        n = x.size
        k = _hops(n)
        padded = np.zeros(k * HOP, dtype=np.float32)
        padded[:n] = x
        self.reset()
        out = np.concatenate([self.step(padded[t * HOP:(t + 1) * HOP]) for t in range(k)])
        return out[N_FFT - HOP:N_FFT - HOP + n]
