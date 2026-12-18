/* SPDX-License-Identifier: Apache-2.0
 * This file is licensed under the Apache License, Version 2.0
 * (https://www.apache.org/licenses/LICENSE-2.0), whatever licence covers
 * the directory it is copied into. */
#include "audio_erb.h"

int audio_erb_apply(const float *real, const float *imag,
                    const float *weights,
                    int32_t n_freq, int32_t n_erb, float *out)
{
    if (!real || !imag || !weights || !out) { return -1; }
    if (n_freq <= 0 || n_freq > ERB_MAX_N_FREQ) { return -1; }
    if (n_erb <= 0 || n_erb > ERB_MAX_N_ERB) { return -1; }

    static float power[ERB_MAX_N_FREQ];
    for (int32_t k = 0; k < n_freq; ++k) {
        power[k] = real[k] * real[k] + imag[k] * imag[k];
    }
    return audio_erb_apply_power(power, weights, n_freq, n_erb, out);
}

int audio_erb_apply_power(const float *power, const float *weights,
                          int32_t n_freq, int32_t n_erb, float *out)
{
    if (!power || !weights || !out) { return -1; }
    if (n_freq <= 0 || n_freq > ERB_MAX_N_FREQ) { return -1; }
    if (n_erb <= 0 || n_erb > ERB_MAX_N_ERB) { return -1; }

    for (int32_t b = 0; b < n_erb; ++b) {
        const float *row = &weights[(size_t)b * (size_t)n_freq];
        float acc = 0.0f;
        for (int32_t k = 0; k < n_freq; ++k) {
            acc += row[k] * power[k];
        }
        out[b] = acc;
    }
    return 0;
}
