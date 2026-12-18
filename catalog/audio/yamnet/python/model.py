"""YAMNet in PyTorch: the log-mel front end and the MobileNetV1 patch classifier.

The network is Google's YAMNet (MobileNetV1, 521 AudioSet classes), with the weights of
the upstream checkpoint as converted to ONNX by tf2onnx, batch norm already folded into
each convolution. `weights/yamnet.safetensors` holds them; nothing here is retrained.

Split the way the board runs it:

    waveform --[log_mel_patches: framing, Hann, 512-point FFT, 64 mel bins, log]--> patch[96, 64]
    patch[1, 1, 96, 64] --[YAMNet: 14 conv layers, global mean, dense]--> logits[521], embedding[1024]

`log_mel_patches` is the front end the Cortex-M55 computes (`arm/frontend.c` is the same
arithmetic in C), and `YAMNet.forward` is the graph the Ethos-U85 program is compiled from.
Scores are `sigmoid(logits)`; the sigmoid runs after the program, on the CPU.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

MODEL_DIR = Path(__file__).resolve().parent.parent
WEIGHTS = MODEL_DIR / "weights" / "yamnet.safetensors"

SAMPLE_RATE = 16000
WIN = 400            # 25 ms
HOP = 160            # 10 ms
N_FFT = 512
N_MELS = 64
MEL_LO_HZ = 125.0
MEL_HI_HZ = 7500.0
LOG_OFFSET = 0.001
PATCH_FRAMES = 96    # 0.96 s
PATCH_HOP_FRAMES = 48
PATCH_SAMPLES = 15600            # samples that make exactly one 96-frame patch
PATCH_HOP_SAMPLES = PATCH_HOP_FRAMES * HOP   # 7680, 0.48 s
NUM_CLASSES = 521
EMBED_DIM = 1024

# (kind, stride, out_channels) for the 14 layers, as in upstream yamnet.py.
LAYERS = (
    ("conv", 2, 32),
    ("sep", 1, 64), ("sep", 2, 128), ("sep", 1, 128), ("sep", 2, 256), ("sep", 1, 256),
    ("sep", 2, 512), ("sep", 1, 512), ("sep", 1, 512), ("sep", 1, 512), ("sep", 1, 512),
    ("sep", 1, 512), ("sep", 2, 1024), ("sep", 1, 1024),
)


# --------------------------------------------------------------------------- front end
def hann_periodic(n: int = WIN) -> np.ndarray:
    k = np.arange(n, dtype=np.float64)
    return (0.5 - 0.5 * np.cos(2.0 * np.pi * k / n)).astype(np.float32)


def mel_matrix() -> np.ndarray:
    """[257, 64] HTK-mel triangle weights, DC row zero (tf.signal.linear_to_mel_weight_matrix)."""
    def hz_to_mel(f):
        return 1127.0 * np.log1p(np.asarray(f, np.float64) / 700.0)
    n_bins = N_FFT // 2 + 1
    lin = np.linspace(0.0, SAMPLE_RATE / 2.0, n_bins)[1:]
    spec_mel = hz_to_mel(lin)[:, None]
    edges = np.linspace(hz_to_mel(MEL_LO_HZ), hz_to_mel(MEL_HI_HZ), N_MELS + 2)
    lo, ce, hi = edges[:-2], edges[1:-1], edges[2:]
    w = np.maximum(0.0, np.minimum((spec_mel - lo) / (ce - lo), (hi - spec_mel) / (hi - ce)))
    return np.concatenate([np.zeros((1, N_MELS)), w], axis=0).astype(np.float32)


def pad_waveform(wav: np.ndarray) -> np.ndarray:
    """Zero-pad at the end to at least one patch and then to a whole number of patch hops."""
    n = int(wav.shape[0])
    pad = max(0, PATCH_SAMPLES - n)
    n = max(n, PATCH_SAMPLES)
    after = n - PATCH_SAMPLES
    hops = -(-after // PATCH_HOP_SAMPLES)
    pad += hops * PATCH_HOP_SAMPLES - after
    return np.pad(wav.astype(np.float32), (0, pad))


def log_mel(wav: np.ndarray) -> np.ndarray:
    """[n_frames, 64] log mel magnitudes of a float waveform in [-1, 1] (no padding)."""
    wav = np.asarray(wav, np.float32)
    n_frames = 1 + (wav.shape[0] - WIN) // HOP
    idx = np.arange(WIN)[None, :] + HOP * np.arange(n_frames)[:, None]
    frames = wav[idx] * hann_periodic()[None, :]
    mag = np.abs(np.fft.rfft(frames, n=N_FFT, axis=1)).astype(np.float32)
    return np.log(mag @ mel_matrix() + np.float32(LOG_OFFSET)).astype(np.float32)


def log_mel_patches(wav: np.ndarray) -> np.ndarray:
    """[n_patches, 96, 64]: the network inputs for a whole clip, 0.48 s apart."""
    lm = log_mel(pad_waveform(wav))
    n = 1 + max(0, (lm.shape[0] - PATCH_FRAMES) // PATCH_HOP_FRAMES)
    return np.stack([lm[i * PATCH_HOP_FRAMES:i * PATCH_HOP_FRAMES + PATCH_FRAMES] for i in range(n)])


# --------------------------------------------------------------------------- network
class _ConvReLU(nn.Module):
    """Conv + ReLU with TensorFlow SAME padding (asymmetric, extra row/column at the end)."""

    def __init__(self, cin: int, cout: int, k: int, stride: int, groups: int = 1):
        super().__init__()
        self.stride = stride
        self.conv = nn.Conv2d(cin, cout, k, stride=stride, padding=(k // 2 if stride == 1 else 0),
                              groups=groups, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.stride == 2:
            x = F.pad(x, (0, 1, 0, 1))  # even H and W at every stride-2 layer here
        return torch.relu(self.conv(x))


class YAMNet(nn.Module):
    """patch[B, 1, 96, 64] -> (logits[B, 521], embedding[B, 1024])."""

    def __init__(self):
        super().__init__()
        layers = []
        cin = 1
        for i, (kind, s, cout) in enumerate(LAYERS):
            if kind == "conv":
                layers.append(_ConvReLU(cin, cout, 3, s))
            else:
                layers.append(nn.Sequential(_ConvReLU(cin, cin, 3, s, groups=cin),
                                            _ConvReLU(cin, cout, 1, 1)))
            cin = cout
        self.layers = nn.Sequential(*layers)
        self.classifier = nn.Linear(EMBED_DIM, NUM_CLASSES)

    def forward(self, patch: torch.Tensor):
        x = self.layers(patch)
        emb = x.mean(dim=(2, 3))
        return self.classifier(emb), emb


def load_yamnet(path: Path = WEIGHTS) -> YAMNet:
    from safetensors.torch import load_file
    net = YAMNet()
    net.load_state_dict(load_file(str(path)))
    return net.eval()


def scores(net: YAMNet, patches: np.ndarray, batch: int = 64):
    """(sigmoid scores [n, 521], embeddings [n, 1024]) for [n, 96, 64] patches, fp32."""
    out_s, out_e = [], []
    with torch.no_grad():
        for i in range(0, len(patches), batch):
            x = torch.from_numpy(np.ascontiguousarray(patches[i:i + batch]))[:, None]
            lg, emb = net(x)
            out_s.append(torch.sigmoid(lg).numpy())
            out_e.append(emb.numpy())
    return np.concatenate(out_s), np.concatenate(out_e)
