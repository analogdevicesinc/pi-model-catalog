/* Copyright © 2026 Analog Devices, Inc. */
/* SPDX-License-Identifier: Apache-2.0
 * This file is licensed under the Apache License, Version 2.0
 * (https://www.apache.org/licenses/LICENSE-2.0), whatever licence covers
 * the directory it is copied into. */
#include "audio_mel.h"

#include <math.h>

int audio_mel_apply(const float *real, const float *imag,
                    const float *weights,
                    int32_t n_freq, int32_t n_mels,
                    float *out)
{
    if (!real || !imag || !weights || !out) { return -1; }
    if (n_freq <= 0 || n_freq > MEL_MAX_N_FREQ) { return -1; }
    if (n_mels <= 0 || n_mels > MEL_MAX_N_MELS) { return -1; }

    static float power[MEL_MAX_N_FREQ];
    for (int32_t k = 0; k < n_freq; ++k) {
        power[k] = real[k] * real[k] + imag[k] * imag[k];
    }
    return audio_mel_apply_power(power, weights, n_freq, n_mels, out);
}

int audio_mel_apply_power(const float *power, const float *weights,
                          int32_t n_freq, int32_t n_mels, float *out)
{
    if (!power || !weights || !out) { return -1; }
    if (n_freq <= 0 || n_freq > MEL_MAX_N_FREQ) { return -1; }
    if (n_mels <= 0 || n_mels > MEL_MAX_N_MELS) { return -1; }

    for (int32_t m = 0; m < n_mels; ++m) {
        const float *row = &weights[(size_t)m * (size_t)n_freq];
        float acc = 0.0f;
        for (int32_t k = 0; k < n_freq; ++k) {
            acc += row[k] * power[k];
        }
        out[m] = acc;
    }
    return 0;
}

void audio_mel_log(float *mel, int32_t n_mels, float eps)
{
    if (!mel) { return; }
    for (int32_t m = 0; m < n_mels; ++m) {
        mel[m] = logf(mel[m] + eps);
    }
}
