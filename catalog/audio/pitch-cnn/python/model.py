# Copyright © 2026 Analog Devices, Inc.
"""Pitch-CNN: the CREPE-tiny pitch estimator this entry deploys.

One 1024-sample window of 16 kHz mono audio (64 ms) goes in; 360 pitch-bin
activations come out, spanning 31.7 Hz to 2006 Hz at 20 cents per bin. The
network is CREPE-tiny (Kim et al., ICASSP 2018), trained from scratch by this
entry on NSynth, resynthesised LibriSpeech and VCTK speech, synthetic tones and
FSD50K noise; the weights ship at ``weights/pitch_cnn.pth`` (MIT).

The architecture is written out here rather than imported so that the laptop
demo, the browser demo, the ExecuTorch export and ``arm/pre_post.c`` all run the
same graph and the same decoder. ``load_model()`` is the single entry point that
returns the deployed network with the deployed weights.

Layer order inside a block is pad, convolution, ReLU, per-channel affine, max
pool. The normalisation sitting after the ReLU is the original CREPE ordering;
moving it changes the output, so it is kept where it is.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

MODEL_DIR = Path(__file__).resolve().parent.parent
WEIGHTS = MODEL_DIR / "weights" / "pitch_cnn.pth"

SAMPLE_RATE = 16000
WINDOW = 1024            # samples the network reads at once, 64 ms
HOP = 160                # 10 ms between successive estimates in a sliding trace

PITCH_BINS = 360
CENTS_PER_BIN = 20.0
CENTS_BIN0 = 1997.3794084376191   # bin 0 sits at 31.70 Hz
DECODE_HALF_WIDTH = 4             # bins either side of the peak that vote

FMIN_HZ = 50.0                    # bins below this are never selected
FMAX_HZ = 2006.0                  # the top of the model's own range
VOICED_THRESHOLD = 0.4            # peak activation below this reads as unvoiced


BN_EPS = 0.0010000000474974513   # the batch-norm epsilon the weights were trained with


class CrepeTiny(nn.Module):
    """Six 2-D convolution blocks into a 360-way pitch-bin classifier.

    The normalisation after each ReLU is a 1x1 depthwise convolution rather than
    a ``BatchNorm2d``. In inference mode batch norm is a per-channel affine map,
    ``y = scale * x + shift``, and a 1x1 depthwise convolution computes exactly
    that from exactly those two numbers. The difference is where it runs: the
    Ethos-U backend folds batch norm only when a convolution feeds it directly,
    and here a ReLU sits between them, so a ``BatchNorm2d`` would leave six
    operators outside the NPU partition. As a depthwise convolution the whole
    graph is one kind of operator the accelerator places.
    ``load_model()`` derives ``scale`` and ``shift`` from the checkpoint's batch
    norm statistics.
    """

    def __init__(self) -> None:
        super().__init__()
        in_ch = [1, 128, 16, 16, 16, 32]
        out_ch = [128, 16, 16, 16, 32, 64]
        kernels = [(512, 1)] + 5 * [(64, 1)]
        strides = [(4, 1)] + 5 * [(1, 1)]
        for i in range(6):
            setattr(self, f"conv{i + 1}", nn.Conv2d(in_ch[i], out_ch[i],
                                                    kernels[i], strides[i]))
            setattr(self, f"affine{i + 1}",
                    nn.Conv2d(out_ch[i], out_ch[i], 1, groups=out_ch[i]))
        self.classifier = nn.Linear(256, PITCH_BINS)

    @staticmethod
    def _block(x, conv, affine, pad):
        x = F.pad(x, pad)
        x = conv(x)
        x = F.relu(x)
        x = affine(x)
        return F.max_pool2d(x, (2, 1), (2, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(batch, 1024) normalised audio -> (batch, 360) bin activations."""
        x = x[:, None, :, None]
        x = self._block(x, self.conv1, self.affine1, (0, 0, 254, 254))
        x = self._block(x, self.conv2, self.affine2, (0, 0, 31, 32))
        x = self._block(x, self.conv3, self.affine3, (0, 0, 31, 32))
        x = self._block(x, self.conv4, self.affine4, (0, 0, 31, 32))
        x = self._block(x, self.conv5, self.affine5, (0, 0, 31, 32))
        x = self._block(x, self.conv6, self.affine6, (0, 0, 31, 32))
        x = x.permute(0, 2, 1, 3).reshape(-1, 256)
        return torch.sigmoid(self.classifier(x))


def state_dict_from_checkpoint(checkpoint: dict) -> dict:
    """Map the checkpoint (CREPE's key layout: convN, convN_BN, classifier) onto this module's parameters.

    Convolutions and the classifier are copied verbatim. Each ``convN_BN`` block
    collapses to the affine map it computes in inference mode,

        scale = gamma / sqrt(running_var + eps)
        shift = beta - running_mean * scale

    which is the depthwise convolution's weight and bias.
    """
    out: dict = {}
    for i in range(1, 7):
        out[f"conv{i}.weight"] = checkpoint[f"conv{i}.weight"]
        out[f"conv{i}.bias"] = checkpoint[f"conv{i}.bias"]
        gamma = checkpoint[f"conv{i}_BN.weight"]
        beta = checkpoint[f"conv{i}_BN.bias"]
        mean = checkpoint[f"conv{i}_BN.running_mean"]
        var = checkpoint[f"conv{i}_BN.running_var"]
        scale = gamma / torch.sqrt(var + BN_EPS)
        out[f"affine{i}.weight"] = scale.reshape(-1, 1, 1, 1)
        out[f"affine{i}.bias"] = beta - mean * scale
    out["classifier.weight"] = checkpoint["classifier.weight"]
    out["classifier.bias"] = checkpoint["classifier.bias"]
    return out


def load_model() -> CrepeTiny:
    """The deployed network with the deployed weights, in eval mode."""
    checkpoint = torch.load(WEIGHTS, map_location="cpu", weights_only=False)
    model = CrepeTiny()
    model.load_state_dict(state_dict_from_checkpoint(checkpoint))
    model.eval()
    return model


# --------------------------------------------------------------------------- #
# front end


def read_clip(path) -> np.ndarray:
    """Decode an audio file to mono float32 at 16 kHz."""
    import soundfile as sf
    data, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if data.ndim == 2:
        data = data.mean(axis=1)
    if sr != SAMPLE_RATE:
        import librosa
        data = librosa.resample(data, orig_sr=sr, target_sr=SAMPLE_RATE)
    return np.ascontiguousarray(data, dtype=np.float32)


def normalize(windows: np.ndarray) -> np.ndarray:
    """Mean-centre each window and divide by its unbiased standard deviation.

    This is the whole front end: the network reads time-domain samples, not a
    spectrogram. The 1e-10 floor keeps a silent window finite, which is why
    silence arrives as exact zeros rather than as a division by zero.
    ``pitch_cnn_normalize_frame`` in ``arm/pre_post.c`` computes the same thing.
    """
    w = np.asarray(windows, dtype=np.float32)
    w = w - w.mean(axis=-1, keepdims=True)
    std = w.std(axis=-1, ddof=1, keepdims=True)
    return (w / np.maximum(std, 1e-10)).astype(np.float32)


def frames(audio: np.ndarray, hop: int = HOP) -> np.ndarray:
    """Slice a clip into overlapping normalised windows, (n_frames, 1024)."""
    audio = np.asarray(audio, dtype=np.float32)
    if len(audio) < WINDOW:
        audio = np.pad(audio, (0, WINDOW - len(audio)))
    starts = range(0, len(audio) - WINDOW + 1, hop)
    return normalize(np.stack([audio[s:s + WINDOW] for s in starts]))


def preprocess(source) -> np.ndarray:
    """One network input, (1, 1024) float32, from a clip or a raw window.

    ``source`` is an audio path or a waveform. Given more audio than one window
    it returns the highest-energy window of the clip, which is the frame most
    likely to carry pitch.
    """
    if isinstance(source, (str, Path)):
        source = read_clip(source)
    audio = np.asarray(source, dtype=np.float32).reshape(-1)
    if len(audio) <= WINDOW:
        audio = np.pad(audio, (0, WINDOW - len(audio)))
        return normalize(audio[None, :])
    windows = np.stack([audio[s:s + WINDOW]
                        for s in range(0, len(audio) - WINDOW + 1, WINDOW // 2)])
    loudest = int(np.argmax((windows.astype(np.float64) ** 2).sum(axis=1)))
    return normalize(windows[loudest][None, :])


# --------------------------------------------------------------------------- #
# decoder

BIN_CENTS = CENTS_PER_BIN * np.arange(PITCH_BINS, dtype=np.float64) + CENTS_BIN0
BIN_LO = max(0, int(np.floor((1200 * np.log2(FMIN_HZ / 10.0) - CENTS_BIN0)
                             / CENTS_PER_BIN)))
BIN_HI = min(PITCH_BINS, int(np.ceil((1200 * np.log2(FMAX_HZ / 10.0) - CENTS_BIN0)
                                     / CENTS_PER_BIN)))


def decode(activations: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(n, 360) activations -> (f0 in Hz, confidence in [0, 1]) per frame.

    The peak bin picks the octave; the eight bins around it are averaged in
    cents, weighted by activation, to place the frequency inside the 20-cent
    bin. Confidence is the peak activation itself, which is what the voiced /
    unvoiced decision reads. ``postprocess_result`` in ``arm/pre_post.c``
    computes the same two numbers from the same 360 values.
    """
    p = np.asarray(activations, dtype=np.float64).reshape(-1, PITCH_BINS)
    masked = p.copy()
    masked[:, :BIN_LO] = -1.0
    masked[:, BIN_HI:] = -1.0
    peak = masked.argmax(axis=1)
    cents = np.empty(len(p), dtype=np.float64)
    for i, b in enumerate(peak):
        lo = max(0, b - DECODE_HALF_WIDTH)
        hi = min(PITCH_BINS, b + DECODE_HALF_WIDTH + 1)
        w = p[i, lo:hi]
        total = w.sum()
        cents[i] = (w * BIN_CENTS[lo:hi]).sum() / total if total > 0 else BIN_CENTS[b]
    f0 = 10.0 * 2.0 ** (cents / 1200.0)
    confidence = p[np.arange(len(p)), peak]
    return f0.astype(np.float32), confidence.astype(np.float32)


@torch.inference_mode()
def estimate(audio: np.ndarray, model: CrepeTiny | None = None,
             hop: int = HOP, batch: int = 256) -> tuple[np.ndarray, np.ndarray]:
    """Per-frame (f0 in Hz, confidence) for a whole clip."""
    model = load_model() if model is None else model
    x = frames(audio, hop)
    out = [model(torch.from_numpy(x[i:i + batch])).numpy()
           for i in range(0, len(x), batch)]
    return decode(np.concatenate(out))
