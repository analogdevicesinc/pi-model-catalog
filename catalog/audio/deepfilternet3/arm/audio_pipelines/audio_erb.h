/* SPDX-License-Identifier: Apache-2.0
 * This file is licensed under the Apache License, Version 2.0
 * (https://www.apache.org/licenses/LICENSE-2.0), whatever licence covers
 * the directory it is copied into. */
/*
 * audio_erb.h -- apply a precomputed ERB filter bank matrix to a power
 * spectrum. Same export-time-bake philosophy as audio_mel.h; this file is
 * just a typed matmul for n_erb rows.
 *
 * Intended consumer: DeepFilterNet3 style 48 kHz enhancer where ERB bands
 * compress the 481-bin spectrum (n_fft=960) into 32 bands for the
 * recurrent stage.
 */
#ifndef AUDIO_PIPELINES_ERB_H
#define AUDIO_PIPELINES_ERB_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#ifndef ERB_MAX_N_FREQ
#define ERB_MAX_N_FREQ 1025   /* n_fft = 2048 */
#endif
#ifndef ERB_MAX_N_ERB
#define ERB_MAX_N_ERB 64
#endif

int audio_erb_apply(const float *real,
                    const float *imag,
                    const float *weights,
                    int32_t n_freq,
                    int32_t n_erb,
                    float *out);

int audio_erb_apply_power(const float *power,
                          const float *weights,
                          int32_t n_freq,
                          int32_t n_erb,
                          float *out);

#ifdef __cplusplus
}
#endif

#endif /* AUDIO_PIPELINES_ERB_H */
