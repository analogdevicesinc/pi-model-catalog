/* Copyright © 2026 Analog Devices, Inc. */
/* SPDX-License-Identifier: Apache-2.0
 * This file is licensed under the Apache License, Version 2.0
 * (https://www.apache.org/licenses/LICENSE-2.0), whatever licence covers
 * the directory it is copied into. */
/*
 * audio_stft.h -- single-frame STFT with windowing. Real-only input,
 * complex output.
 *
 * Two FFT paths share one context. A power-of-two n_fft runs a Cooley-Tukey
 * radix-2 FFT. Any other n_fft = 2^a * 5^b (a >= 1) runs a mixed-radix FFT
 * built from radix-2 and radix-5 stages, which covers 400 (2^4 * 5^2) and
 * 640 (2^7 * 5) without zero-padding the frame to a power of two.
 *
 * Static allocation only; the caller picks n_fft at compile time through
 * STFT_MAX_N_FFT. No heap, no setup malloc, safe to call from an ISR-free
 * audio worker thread on Cortex-M.
 */
#ifndef AUDIO_PIPELINES_STFT_H
#define AUDIO_PIPELINES_STFT_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Largest FFT size we support. 2048 covers 48 kHz, 42.6 ms frames.
 * Tunable by the integrator; must be a power of two. */
#ifndef STFT_MAX_N_FFT
#define STFT_MAX_N_FFT 2048
#endif

#define STFT_MAX_N_FREQ (STFT_MAX_N_FFT / 2 + 1)

/* Window types. Match the Python reference names. */
typedef enum {
    STFT_WIN_HANN_PERIODIC = 0,   /* "hann_periodic":  torch.hann_window(n) */
    STFT_WIN_HANN_SYMMETRIC = 1,  /* "hann_symmetric": torch.hann_window(n, periodic=False) */
    STFT_WIN_RECT = 2,            /* "rect" */
    STFT_WIN_HAMMING = 3,         /* "hamming": periodic, torch.hamming_window(n) */
    STFT_WIN_POVEY = 4,           /* "povey":   Kaldi, (0.5 - 0.5 cos(2 pi k / (n - 1)))^0.85 */
} stft_window_t;

/* Pre-computed window + FFT twiddles. One per (n_fft, window) pair.
 * Build once at boot, then call audio_stft_frame() on each hop. */
typedef struct {
    int32_t n_fft;
    stft_window_t window_type;
    /* n_fft analysis weights. A window shorter than n_fft sits centred in
     * zeros (see audio_stft_init_ex). */
    float window[STFT_MAX_N_FFT];
    /* twiddle_cos[k] = cos(2 pi k / n_fft), twiddle_sin[k] = sin(2 pi k / n_fft).
     * The radix-2 path reads k < n_fft/2; the mixed-radix path reads
     * k <= n_fft/2 and folds larger k through the symmetry of the circle.
     * Shared between forward and inverse. */
    float twiddle_cos[STFT_MAX_N_FFT / 2];
    float twiddle_sin[STFT_MAX_N_FFT / 2];
    /* Leaf permutation: bit reversal on the radix-2 path, mixed-radix digit
     * reversal on the other. */
    int32_t bitrev[STFT_MAX_N_FFT];
} audio_stft_ctx_t;

/* One-time setup with a window as long as the frame. Returns 0 on success,
 * -1 if n_fft is out of range or is not 2^a * 5^b with a >= 1. */
int audio_stft_init(audio_stft_ctx_t *ctx, int32_t n_fft, stft_window_t window);

/* One-time setup with a window of win_length samples (2 <= win_length <= n_fft)
 * centred inside n_fft zeros, starting at (n_fft - win_length) / 2. That is
 * the placement torch.stft(n_fft, win_length=win_length) uses. With
 * win_length == n_fft it is audio_stft_init(). Returns 0 or -1. */
int audio_stft_init_ex(audio_stft_ctx_t *ctx, int32_t n_fft, int32_t win_length,
                       stft_window_t window);

/* Fill w[0..n-1] with the named window, the same values the context stores.
 * Useful for a synthesis window or a window applied before the STFT.
 * Returns 0, or -1 on a null pointer or n < 2. */
int audio_stft_window(float *w, int32_t n, stft_window_t window);

/* Forward STFT of a single frame.
 *   in   : n_fft real samples.
 *   real : n_fft/2 + 1 real parts.
 *   imag : n_fft/2 + 1 imag parts.
 * The caller is responsible for feeding frames at the right hop rate.
 * Returns 0 on success. */
int audio_stft_frame(const audio_stft_ctx_t *ctx,
                     const float *in,
                     float *real,
                     float *imag);

/* Inverse STFT of a single frame -- emits n_fft real samples pre-window.
 * Caller applies the synthesis window and accumulates into an overlap-add
 * buffer of its own. */
int audio_istft_frame(const audio_stft_ctx_t *ctx,
                      const float *real,
                      const float *imag,
                      float *out);

#ifdef __cplusplus
}
#endif

#endif /* AUDIO_PIPELINES_STFT_H */
