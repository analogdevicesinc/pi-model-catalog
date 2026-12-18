"""Speech-presence gate: does this window hold speech, before the model reads it.

The model is a closed-set classifier. Each of its three heads is a softmax over
a fixed word list, so every window it is given produces a triple, and on audio
that holds no command it can produce one at probability 1.0.

Reading the softmax instead of gating is not an alternative. Fitted by the same
criterion on the same data, a threshold on the mean of the three heads' top
probabilities turns away more real commands and accepts more non-speech than
this gate does. On sustained tones the confidence ranks the non-speech above the
commands: the model is more certain about a held chord than about a talker.

This gate asks the question the heads cannot. Running speech modulates its
amplitude at the syllable rate, roughly 2 to 12 Hz; steady sound (an engine, a
fan, a held note, a room's own noise floor) does not. The gate takes the log RMS
envelope of the raw window at 125 Hz and measures how much energy sits in that
band. Below ``THRESHOLD`` the answer is "no command detected" and the model is
not run.

    envelope    e[b]  = mean of x^2 over 128 samples, b = 0 .. 199
    floor       e[b] <- max(e[b], 1e-8 * max_b e[b])
    log         l[b]  = 0.5 * ln(e[b])
    detrend     z[b]  = (l[b] - mean l) * hann(200)[b]
    band power  P     = sum over bins 4..19 of |DFT(z)[k]|^2 / 200
    score             = sqrt(P)

Bin spacing is 125/200 = 0.625 Hz, so bins 4 to 19 are 2.500 to 11.875 Hz. The
envelope is floored relative to the window's own loudest block and then
mean-subtracted, so scaling the input by any constant leaves the score
unchanged and the gate does not have to be re-tuned for a different recording
level.

``arm/pre_post.c`` computes the same score from the same constants, so the
firmware and this module accept and reject the same windows.

Two things the gate does not do.

It cannot tell a command from other speech. Someone speaking words outside the
thirteen-word vocabulary produces exactly the syllable-rate modulation the gate
looks for, passes it, and gets a triple: most out-of-vocabulary utterances and
most continuous read speech are accepted.

It is a test for amplitude modulation, not a test for speech, so sound that is
modulated for another reason passes too. Music with a beat has energy in the
same band, and some music clips are accepted. What the gate is reliably right
about is steady sound: room tone, sustained tones and held chords.

The gate's rejection and acceptance rates on commands and non-speech, and the
set sizes, are in the gate rows of the entry's performance.yaml.
"""
from __future__ import annotations

import numpy as np

# The gate reads the same 1.6 s window the MFCC front end reads: 25,600 samples
# at 16 kHz, as 200 envelope blocks of 128 samples (a 125 Hz envelope rate).
BLOCK = 128
N_BLOCKS = 200
WINDOW = BLOCK * N_BLOCKS
ENVELOPE_HZ = 16000.0 / BLOCK

# Envelope floor, applied to the mean square and relative to the window's own
# loudest block. 1e-8 on the mean square is -80 dB on the RMS.
FLOOR_REL = 1e-8

# Modulation band, in DFT bins of 0.625 Hz: 2.500 Hz to 11.875 Hz.
BIN_LO = 4
BIN_HI = 19

# Where this number comes from. It is fitted on a set that shares nothing with
# the set the entry's accuracies are reported on: 600 commands composed from
# Speech Commands v2 validation-list talkers (CC BY 4.0) over MUSAN noise
# recordings (public domain or CC BY 3.0 per file), against 600 windows of MUSAN
# music limited to the tracks whose licence is public domain or CC BY and 600
# windows of those MUSAN noise recordings, levelled like a command. The chosen
# value is the one that maximises the share of commands accepted minus the share
# of non-speech accepted, so a missed command and a wrongly accepted non-speech
# window count the same; over the interval where that is flat, its midpoint is
# taken. No bundled demo clip is in the fit. The rates it reaches are in the gate
# rows of the entry's performance.yaml.
THRESHOLD = 2.8704

_HANN = 0.5 * (1.0 - np.cos(2.0 * np.pi * np.arange(N_BLOCKS) / (N_BLOCKS - 1)))
_COS = np.cos(2.0 * np.pi * np.arange(N_BLOCKS) / N_BLOCKS)
_SIN = np.sin(2.0 * np.pi * np.arange(N_BLOCKS) / N_BLOCKS)
_IDX = np.array([(k * np.arange(N_BLOCKS)) % N_BLOCKS
                 for k in range(BIN_LO, BIN_HI + 1)])


def window_samples(audio: np.ndarray) -> np.ndarray:
    """Crop or zero-pad to the ``WINDOW`` samples the model reads."""
    audio = np.ascontiguousarray(audio, dtype=np.float32).ravel()
    if len(audio) >= WINDOW:
        return audio[:WINDOW]
    return np.concatenate([audio, np.zeros(WINDOW - len(audio), dtype=np.float32)])


def modulation(audio: np.ndarray) -> float:
    """Energy in the 2.5 to 11.875 Hz band of the window's log RMS envelope."""
    w = window_samples(audio).astype(np.float64)
    ms = np.square(w).reshape(N_BLOCKS, BLOCK).mean(axis=1)
    ms = np.maximum(ms, FLOOR_REL * ms.max()) + 1e-30
    z = (0.5 * np.log(ms))
    z = (z - z.mean()) * _HANN
    re = z[None, :] @ _COS[_IDX].T
    im = z[None, :] @ _SIN[_IDX].T
    return float(np.sqrt((np.square(re) + np.square(im)).sum() / N_BLOCKS))


def speech_present(audio: np.ndarray, threshold: float = THRESHOLD) -> bool:
    """True when the window carries syllable-rate modulation, so worth classifying."""
    return modulation(audio) >= threshold
