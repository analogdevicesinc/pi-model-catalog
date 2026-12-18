# Copyright © 2026 Analog Devices, Inc.
"""RNNoise signal path: 48 kHz audio to the 65-dim feature, and band gains back to audio.

The network in ``model.py`` is only the middle of RNNoise. Around it sits a
fixed DSP chain that turns each 10 ms frame into the feature the network was
fitted on, and turns the 32 band gains it predicts back into audio. This module
is that chain, in NumPy, so the whole model runs on a laptop with no compiled
dependency. ``arm/rnnoise_dsp.c`` is the same chain in C99 and the two agree
numerically.

Analysis, per 10 ms frame of 48 kHz mono:

1. Second-order high-pass at about 48 Hz (DC and rumble blocker).
2. 960-sample window = previous frame followed by this frame, multiplied by the
   sine-power window, then a 960-point real DFT. 960 is not a power of two.
3. 32 band energies over the ERB-spaced bin edges in ``EBANDS``, with
   triangular weighting between neighbours.
4. Pitch: the last 1728 samples are low-passed and decimated by 2, an order-4
   LPC whitener is applied, and a two-stage normalised cross-correlation search
   plus an octave-error check give the pitch period. The signal delayed by that
   period is windowed and transformed the same way, and its per-band
   correlation with the current spectrum is the second half of the feature.
5. ``features[0:32]``  DCT of the log band energies, with a spectral floor that
   follows the loudest band; ``features[0] -= 12`` and ``features[1] -= 4``.
   ``features[32:64]`` DCT of the normalised band pitch correlation.
   ``features[64]``    the pitch period, as ``0.01 * (period - 300)``.

Synthesis applies the gains to the frame BEFORE the one they were predicted
from, so the gain for a frame is chosen with that frame's own spectrum already
observed. That costs one extra frame of delay: the algorithmic latency is 20 ms,
not 10 ms. Before the gains are applied, a comb filter mixes in the
pitch-delayed spectrum wherever the band correlation says the content is
periodic, band gains are floored at 0.6 times the previous frame's (a 135 ms
decay cap, so suppression cannot chatter), and the result is interpolated from
32 bands to 481 bins. The frame is then inverse-transformed, windowed again and
overlap-added.

A frame whose total band energy is below 0.04 is treated as silence: the
network is not run and the audio passes through unchanged, which is what keeps
the recurrent state from drifting during pauses.
"""
from __future__ import annotations

import numpy as np

FRAME = 480              # 10 ms at 48 kHz
WINDOW = 2 * FRAME       # analysis size, 960
FREQ = FRAME + 1         # 481 bins of the real DFT
NB_BANDS = 32
NB_FEATURES = 2 * NB_BANDS + 1

PITCH_MIN_PERIOD = 60
PITCH_MAX_PERIOD = 768
PITCH_FRAME_SIZE = 960
PITCH_BUF_SIZE = PITCH_MAX_PERIOD + PITCH_FRAME_SIZE

SILENCE_ENERGY = 0.04

#: FFT bin edges of the 32 bands, ERB-spaced from 20 kHz downward.
EBANDS = np.array([0, 2, 4, 6, 8, 10, 12, 15, 18, 21, 24, 28, 32, 36, 41, 47,
                   53, 60, 68, 77, 87, 98, 110, 124, 140, 157, 176, 198, 223,
                   251, 282, 317, 356, 400], dtype=np.int64)

_n = np.arange(FRAME, dtype=np.float64)
_HALF = np.sin(0.5 * np.pi * np.sin(0.5 * np.pi * (_n + 0.5) / FRAME) ** 2)
#: Sine-power analysis/synthesis window, applied on both analysis and overlap-add.
WINDOW_TAPS = np.concatenate([_HALF, _HALF[::-1]])

_i = np.arange(NB_BANDS)[:, None]
_j = np.arange(NB_BANDS)[None, :]
_DCT = np.cos((_i + 0.5) * _j * np.pi / NB_BANDS)
_DCT[:, 0] *= np.sqrt(0.5)
#: ``out = vec @ DCT_M`` is the 32-point DCT-II RNNoise uses, with its scaling.
DCT_M = _DCT * np.sqrt(2.0 / 22.0)

# The 32 band values are triangular-weighted sums over FFT bins. Both the
# forward map (bins to bands) and the reverse (bands to bins) are constant, so
# they are matrices rather than per-frame loops.
_BAND_W = np.zeros((NB_BANDS + 2, FREQ))
_INTERP = np.zeros((FREQ, NB_BANDS))
for _b in range(NB_BANDS + 1):
    _lo = int(EBANDS[_b])
    _sz = int(EBANDS[_b + 1]) - _lo
    _f = np.arange(_sz) / _sz
    _BAND_W[_b, _lo:_lo + _sz] += 1.0 - _f
    _BAND_W[_b + 1, _lo:_lo + _sz] += _f
    if 1 <= _b < NB_BANDS:
        _INTERP[_lo:_lo + _sz, _b - 1] += 1.0 - _f
        _INTERP[_lo:_lo + _sz, _b] += _f
_INTERP[0:int(EBANDS[1]), 0] = 1.0
_INTERP[int(EBANDS[NB_BANDS]):int(EBANDS[NB_BANDS + 1]), NB_BANDS - 1] = 1.0

# Second-order high-pass, as numerator/denominator for a direct-form filter.
HP_B = np.array([1.0, -2.0, 1.0])
HP_A = np.array([1.0, -1.99599, 0.99600])

_SECOND_CHECK = (0, 0, 3, 2, 3, 2, 5, 2, 3, 2, 3, 2, 5, 2, 3, 2)


def bands(power: np.ndarray) -> np.ndarray:
    """32 band sums of a per-bin quantity (energy, or a cross-correlation)."""
    s = _BAND_W @ power
    s[1] = (s[0] + s[1]) * 2.0 / 3.0
    s[NB_BANDS] = (s[NB_BANDS] + s[NB_BANDS + 1]) * 2.0 / 3.0
    return s[1:NB_BANDS + 1]


def interp_bands(band_gain: np.ndarray) -> np.ndarray:
    """32 band gains spread back over 481 bins. Bins above 20 kHz stay at 0."""
    return _INTERP @ band_gain


def forward_transform(x: np.ndarray) -> np.ndarray:
    """960 real samples to 481 bins, scaled by 1/960."""
    return np.fft.rfft(x) / WINDOW


def inverse_transform(X: np.ndarray) -> np.ndarray:
    """481 bins back to 960 real samples, undoing the 1/960."""
    return np.fft.irfft(X * WINDOW, WINDOW)


def _autocorr(x: np.ndarray, lag: int) -> np.ndarray:
    n = len(x)
    return np.array([float(np.dot(x[k:n], x[:n - k])) for k in range(lag + 1)])


def _levinson(ac: np.ndarray, order: int) -> np.ndarray:
    """Order-``order`` LPC from autocorrelation, stopping at 30 dB of gain."""
    lpc = np.zeros(order)
    error = float(ac[0])
    if ac[0] == 0:
        return lpc
    for i in range(order):
        rr = float(np.dot(lpc[:i], ac[i:0:-1])) + float(ac[i + 1])
        r = -rr / error
        lpc[i] = r
        for j in range((i + 1) >> 1):
            a, b = lpc[j], lpc[i - 1 - j]
            lpc[j] = a + r * b
            lpc[i - 1 - j] = b + r * a
        error -= r * r * error
        if error < 0.001 * ac[0]:
            break
    return lpc


def pitch_downsample(x: np.ndarray) -> np.ndarray:
    """Decimate by 2 and whiten, giving the buffer the pitch search runs on."""
    half = len(x) >> 1
    lp = np.empty(half)
    k = np.arange(1, half)
    lp[1:] = 0.5 * (0.5 * (x[2 * k - 1] + x[2 * k + 1]) + x[2 * k])
    lp[0] = 0.5 * (0.5 * x[1] + x[0])

    ac = _autocorr(lp, 4)
    ac[0] *= 1.0001                       # noise floor at -40 dB
    for i in range(1, 5):
        ac[i] -= ac[i] * (0.008 * i) ** 2  # lag window
    a = _levinson(ac, 4)
    a *= 0.9 ** np.arange(1, 5)           # bandwidth expansion
    num = np.array([a[0] + 0.8, a[1] + 0.8 * a[0], a[2] + 0.8 * a[1],
                    a[3] + 0.8 * a[2], 0.8 * a[3]])
    y = lp.copy()
    for d in range(1, 6):
        y[d:] += num[d - 1] * lp[:half - d]
    # The search below runs in float32, matching the C port. The correlation
    # peak of a near-periodic signal is flat enough that the two precisions
    # otherwise pick different lags on stationary input.
    return y.astype(np.float32)


def _best_two(xcorr: np.ndarray, y: np.ndarray, length: int, max_pitch: int):
    """The two lags with the highest normalised correlation, best first."""
    csum = np.concatenate([[np.float32(0.0)], np.cumsum(y * y, dtype=np.float32)])
    idx = np.arange(max_pitch)
    syy = np.maximum(1.0, 1.0 + csum[idx + length] - csum[idx])
    score = np.where(xcorr > 0, (xcorr * 1e-12) ** 2 / syy, -np.inf)
    if not np.any(score > -np.inf):
        return 0, 1
    b0 = int(np.argmax(score))
    score[b0] = -np.inf
    b1 = int(np.argmax(score)) if np.any(score > -np.inf) else (1 if b0 != 1 else 0)
    return b0, b1


def _interp_offset(a: float, b: float, c: float) -> int:
    if (c - a) > 0.7 * (b - a):
        return 1
    if (a - c) > 0.7 * (b - c):
        return -1
    return 0


def pitch_search(x_lp: np.ndarray, y: np.ndarray, length: int, max_pitch: int) -> int:
    """Coarse 4x-decimated search, refined at 2x, then interpolated to 1 sample."""
    x4 = x_lp[0:(length >> 1):2]
    y4 = y[0:((length + max_pitch) >> 1):2]
    win = np.lib.stride_tricks.sliding_window_view(y4, length >> 2)
    xc = (win[:max_pitch >> 2] @ x4[:length >> 2]).astype(np.float32)
    b0, b1 = _best_two(xc, y4, length >> 2, max_pitch >> 2)

    half = max_pitch >> 1
    xc2 = np.zeros(half, dtype=np.float32)
    idx = np.arange(half)
    near = idx[(np.abs(idx - 2 * b0) <= 2) | (np.abs(idx - 2 * b1) <= 2)]
    if near.size:
        L = length >> 1
        xd = x_lp[:L]
        xc2[near] = np.maximum(-1.0, [float(np.dot(xd, y[i:i + L])) for i in near])
    b0, _ = _best_two(xc2, y, length >> 1, half)

    off = _interp_offset(xc2[b0 - 1], xc2[b0], xc2[b0 + 1]) if 0 < b0 < half - 1 else 0
    return 2 * b0 - off


def remove_doubling(buf: np.ndarray, T0: int, prev_period: int, prev_gain: float):
    """Reject octave errors: prefer T/k where the correlation there is strong."""
    maxperiod = PITCH_MAX_PERIOD // 2
    minperiod = PITCH_MIN_PERIOD // 2
    N = PITCH_FRAME_SIZE // 2
    T0 = min(T0 // 2, maxperiod - 1)
    prev_period //= 2
    base = maxperiod

    def prod(off: int) -> float:
        return float(np.dot(buf[base:base + N], buf[base + off:base + off + N]))

    xx = prod(0)
    seg = buf[base - maxperiod:base + N]
    cs = np.concatenate([[np.float32(0.0)], np.cumsum(seg * seg, dtype=np.float32)])
    starts = maxperiod - np.arange(maxperiod + 1)
    yy_lookup = np.maximum(0.0, cs[starts + N] - cs[starts])
    yy_lookup[0] = xx

    def gain(xy: float, yy: float) -> float:
        return xy / np.sqrt(1.0 + xx * yy)

    T = T0
    best_xy = prod(-T0)
    best_yy = yy_lookup[T0]
    g = g0 = gain(best_xy, best_yy)

    for k in range(2, 16):
        T1 = (2 * T0 + k) // (2 * k)
        if T1 < minperiod:
            break
        if k == 2:
            T1b = T0 if (T1 + T0 > maxperiod) else (T0 + T1)
        else:
            T1b = (2 * _SECOND_CHECK[k] * T0 + k) // (2 * k)
        xy = 0.5 * (prod(-T1) + prod(-T1b))
        yy = 0.5 * (yy_lookup[T1] + yy_lookup[T1b])
        g1 = gain(xy, yy)
        if abs(T1 - prev_period) <= 1:
            cont = prev_gain
        elif abs(T1 - prev_period) <= 2 and 5 * k * k < T0:
            cont = 0.5 * prev_gain
        else:
            cont = 0.0
        # Short periods are biased against: short-term correlation alone can
        # clear a low threshold and it is not pitch.
        if T1 < 3 * minperiod:
            thresh = max(0.4, 0.85 * g0 - cont)
        elif T1 < 2 * minperiod:
            thresh = max(0.5, 0.9 * g0 - cont)
        else:
            thresh = max(0.3, 0.7 * g0 - cont)
        if g1 > thresh:
            best_xy, best_yy, T, g = xy, yy, T1, g1

    best_xy = max(0.0, best_xy)
    pg = 1.0 if best_yy <= best_xy else best_xy / (best_yy + 1.0)
    xc = [prod(-(T + k - 1)) for k in range(3)]
    off = _interp_offset(xc[0], xc[1], xc[2])
    return max(PITCH_MIN_PERIOD, 2 * T + off), float(min(pg, g))


class RNNoiseDSP:
    """The stateful signal path around the network. One instance per stream."""

    def __init__(self) -> None:
        self.analysis_mem = np.zeros(FRAME)
        self.synthesis_mem = np.zeros(FRAME)
        self.pitch_buf = np.zeros(PITCH_BUF_SIZE)
        self.last_period = 0
        self.last_gain = 0.0
        self.last_band_gain = np.zeros(NB_BANDS)
        self.hp_state = np.zeros(2)
        # The frame the next set of gains will be applied to, held back one hop.
        self.held_X = np.zeros(FREQ, dtype=np.complex128)
        self.held_P = np.zeros(FREQ, dtype=np.complex128)
        self.held_Ex = np.zeros(NB_BANDS)
        self.held_Ep = np.zeros(NB_BANDS)
        self.held_Exp = np.zeros(NB_BANDS)

    # -- analysis ----------------------------------------------------------
    def highpass(self, frame: np.ndarray) -> np.ndarray:
        from scipy.signal import lfilter
        y, self.hp_state = lfilter(HP_B, HP_A, frame, zi=self.hp_state)
        return y

    def features(self, frame: np.ndarray):
        """One 480-sample high-passed frame in; ``(features, spectra, silent)`` out."""
        x = np.concatenate([self.analysis_mem, frame])
        self.analysis_mem = frame.copy()
        X = forward_transform(x * WINDOW_TAPS)
        Ex = bands(X.real ** 2 + X.imag ** 2)

        self.pitch_buf[:PITCH_BUF_SIZE - FRAME] = self.pitch_buf[FRAME:]
        self.pitch_buf[PITCH_BUF_SIZE - FRAME:] = frame
        lp = pitch_downsample(self.pitch_buf)
        lag = pitch_search(lp[PITCH_MAX_PERIOD >> 1:], lp, PITCH_FRAME_SIZE,
                           PITCH_MAX_PERIOD - 3 * PITCH_MIN_PERIOD)
        period, pgain = remove_doubling(lp, PITCH_MAX_PERIOD - lag,
                                        self.last_period, self.last_gain)
        self.last_period, self.last_gain = period, pgain

        start = PITCH_BUF_SIZE - WINDOW - period
        P = forward_transform(self.pitch_buf[start:start + WINDOW] * WINDOW_TAPS)
        Ep = bands(P.real ** 2 + P.imag ** 2)
        Exp = bands(X.real * P.real + X.imag * P.imag) / np.sqrt(0.001 + Ex * Ep)

        feat = np.zeros(NB_FEATURES)
        feat[NB_BANDS:2 * NB_BANDS] = Exp @ DCT_M
        feat[2 * NB_BANDS] = 0.01 * (period - 300)

        # Log band energies, floored so a quiet band cannot sit more than 70 dB
        # under the loudest one nor fall faster than 15 dB per band.
        ly = np.log10(1e-2 + Ex)
        log_max = follow = -2.0
        for i in range(NB_BANDS):
            v = max(log_max - 7.0, follow - 1.5, ly[i])
            log_max = max(log_max, v)
            follow = max(follow - 1.5, v)
            ly[i] = v
        spectra = (X, P, Ex, Ep, Exp)
        if Ex.sum() < SILENCE_ENERGY:
            return np.zeros(NB_FEATURES), spectra, True
        feat[:NB_BANDS] = ly @ DCT_M
        feat[0] -= 12.0
        feat[1] -= 4.0
        return feat, spectra, False

    # -- synthesis ---------------------------------------------------------
    def _comb(self, g: np.ndarray) -> None:
        """Mix the pitch-delayed spectrum in where the band is periodic."""
        X, P = self.held_X, self.held_P
        Ex, Ep, Exp = self.held_Ex, self.held_Ep, self.held_Exp
        with np.errstate(invalid="ignore", divide="ignore"):
            r = np.where(Exp > g, 1.0,
                         Exp ** 2 * (1 - g ** 2) / (0.001 + g ** 2 * (1 - Exp ** 2)))
        r = np.sqrt(np.clip(r, 0.0, 1.0)) * np.sqrt(Ex / (1e-8 + Ep))
        Xn = X + interp_bands(r) * P
        # Re-normalise so the comb changes the spectral shape, not the level.
        norm = np.sqrt(Ex / (1e-8 + bands(Xn.real ** 2 + Xn.imag ** 2)))
        self.held_X = Xn * interp_bands(norm)

    def apply_gains(self, band_gain: np.ndarray, Ex: np.ndarray) -> None:
        """Apply one frame's predicted gains to the frame being held back."""
        self._comb(band_gain)
        g = np.maximum(band_gain, 0.6 * self.last_band_gain)
        self.last_band_gain = np.minimum(1.0, g * (self.held_Ex + 1e-3) / (Ex + 1e-3))
        self.held_X = self.held_X * interp_bands(g)

    def synthesise(self) -> np.ndarray:
        x = inverse_transform(self.held_X) * WINDOW_TAPS
        out = x[:FRAME] + self.synthesis_mem
        self.synthesis_mem = x[FRAME:].copy()
        return out

    def hold(self, spectra) -> None:
        """Take this frame's spectra as the ones the next gains will act on."""
        X, P, Ex, Ep, Exp = spectra
        self.held_X, self.held_P = X.copy(), P.copy()
        self.held_Ex, self.held_Ep, self.held_Exp = Ex.copy(), Ep.copy(), Exp.copy()
