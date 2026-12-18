/* Copyright © 2026 Analog Devices, Inc. */
/* SPDX-License-Identifier: Apache-2.0
 * This file is licensed under the Apache License, Version 2.0
 * (https://www.apache.org/licenses/LICENSE-2.0), whatever licence covers
 * the directory it is copied into. */
/*
 * audio_mel.h -- apply a precomputed mel weighting matrix to a power
 * spectrum. The matrix itself comes from the entry's Python front end
 * under python/ and ships beside the entry's sources as a C
 * array.
 *
 * Keeping the matrix out of this file means we don't ship two mel formulas
 * (Slaney vs HTK vs librosa-0.9-vs-1.0 bugs). The matrix is opaque data.
 */
#ifndef AUDIO_PIPELINES_MEL_H
#define AUDIO_PIPELINES_MEL_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Upper bounds for static scratch. Override per-project if needed. */
#ifndef MEL_MAX_N_FREQ
#define MEL_MAX_N_FREQ 1025   /* n_fft = 2048 */
#endif
#ifndef MEL_MAX_N_MELS
#define MEL_MAX_N_MELS 128
#endif

/* Power-spectrum -> mel energies for a single frame.
 *   real, imag  : n_freq bins from audio_stft_frame().
 *   weights     : row-major (n_mels, n_freq) float matrix.
 *   out         : n_mels mel energies.
 * Not log'd -- caller applies log10/logf if wanted. */
int audio_mel_apply(const float *real,
                    const float *imag,
                    const float *weights,
                    int32_t n_freq,
                    int32_t n_mels,
                    float *out);

/* Same but takes a pre-computed power spectrum (|X|^2). Useful when two
 * downstream stages (mel + ERB) share the same power spectrum. */
int audio_mel_apply_power(const float *power,
                          const float *weights,
                          int32_t n_freq,
                          int32_t n_mels,
                          float *out);

/* In-place natural log with a small floor to match the Python reference. */
void audio_mel_log(float *mel, int32_t n_mels, float eps);

#ifdef __cplusplus
}
#endif

#endif /* AUDIO_PIPELINES_MEL_H */
