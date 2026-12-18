/* Copyright © 2026 Analog Devices, Inc. */
#include "pre_post.h"

#include <math.h>
#include <string.h>

/* This model uses 256 mel bands and n_fft=2048 (1025 freq bins), above the
 * shared lib's default static-scratch ceilings. Raise them via the headers'
 * documented per-project knobs before including audio_mel.h. The same values
 * are passed to the shared audio_mel.c translation unit from CMakeLists.txt
 * (add_compile_definitions) so its bounds checks agree. */
#ifndef MEL_MAX_N_MELS
#define MEL_MAX_N_MELS 256
#endif
#ifndef MEL_MAX_N_FREQ
#define MEL_MAX_N_FREQ 1025
#endif

#include "audio_stft.h"
#include "audio_mel.h"
#include "audio_ringbuf.h"

/* Baked Slaney mel matrix, row-major (n_mels, n_freq) float32, produced by
 * audio_pipelines.python.mel_filterbank(16000, 2048, 256, fmax=8000) -> tofile,
 * committed as a C array in cp_mobile_asc_mel.c. Stored as bytes; reinterpreted as float below. */
extern const uint8_t cp_mobile_asc_mel_weights[];

/* Class names in the order the shipped head emits them.
 *
 * Firmware cannot read a .pt, so this is the one surface that has to restate
 * the vocabulary. The order is copied from the `labels` list inside
 * weights/cp-mobile-asc.pt, which python/demo.py reads at run time. The head
 * is a 30-class environmental-sound head, not the ten TAU Urban Acoustic
 * Scenes names of the upstream DCASE task; if the checkpoint is retrained,
 * update this array and CP_MOBILE_ASC_CLASSES together. */
const char *const cp_mobile_asc_class_names[CP_MOBILE_ASC_CLASSES] = {
    "dog", "cat", "insects", "rain", "sea_waves",
    "crackling_fire", "chirping_birds", "water_drops", "wind", "pouring_water",
    "toilet_flush", "thunderstorm", "sneezing", "clapping", "breathing",
    "coughing", "footsteps", "laughing", "knock", "keyboard_typing",
    "squeak", "clock_tick", "glass_breaking", "siren", "car_horn",
    "engine", "train", "church_bells", "fireworks", "sawing"
};

/*
 * Real log-mel feature extraction, wired to the shared, golden-tested DSP lib.
 *
 * Streaming ring-buffer -> per-hop audio_stft_frame -> power spectrum ->
 * audio_mel_apply_power(baked Slaney matrix) -> audio_mel_log. Mirrors the
 * Python reference audio_pipelines.python.mel_spec(..., log=True) that
 * python/demo.py is standardized on (no centering, (L - n_fft) / hop + 1
 * frames).
 *
 * Output layout matches the .pte input (1, 1, 256, 100): a (n_mels, n_frames)
 * tensor flattened row-major (band-major). Frames the audio cannot fill are
 * left at the empty-energy floor log(eps).
 */
void cp_mobile_asc_compute_mel(const float *audio, uint32_t n_samples, float *mel_out) {
    const float *mel_w = (const float *)(const void *)cp_mobile_asc_mel_weights;

    static audio_stft_ctx_t stft;
    static audio_ringbuf_t rb;
    audio_stft_init(&stft, CP_MOBILE_ASC_N_FFT, STFT_WIN_HANN_PERIODIC);
    audio_ringbuf_init(&rb);

    const float floor_val = logf(CP_MOBILE_ASC_LOG_EPS);
    for (int i = 0; i < CP_MOBILE_ASC_MEL_BANDS * CP_MOBILE_ASC_MEL_FRAMES; ++i) {
        mel_out[i] = floor_val;
    }

    static float frame[CP_MOBILE_ASC_N_FFT];
    static float real[CP_MOBILE_ASC_N_FREQ];
    static float imag[CP_MOBILE_ASC_N_FREQ];
    static float power[CP_MOBILE_ASC_N_FREQ];
    static float mel_col[CP_MOBILE_ASC_MEL_BANDS];

    uint32_t pos = 0;
    int frame_idx = 0;
    while (frame_idx < CP_MOBILE_ASC_MEL_FRAMES) {
        while (audio_ringbuf_available(&rb) < CP_MOBILE_ASC_N_FFT && pos < n_samples) {
            uint32_t remaining = n_samples - pos;
            int chunk = remaining < (uint32_t)CP_MOBILE_ASC_HOP
                            ? (int)remaining : CP_MOBILE_ASC_HOP;
            audio_ringbuf_push(&rb, &audio[pos], chunk);
            pos += (uint32_t)chunk;
        }
        if (audio_ringbuf_available(&rb) < CP_MOBILE_ASC_N_FFT) {
            break;
        }

        audio_ringbuf_peek(&rb, frame, CP_MOBILE_ASC_N_FFT);
        audio_ringbuf_advance(&rb, CP_MOBILE_ASC_HOP);

        audio_stft_frame(&stft, frame, real, imag);
        for (int k = 0; k < CP_MOBILE_ASC_N_FREQ; ++k) {
            power[k] = real[k] * real[k] + imag[k] * imag[k];
        }
        audio_mel_apply_power(power, mel_w, CP_MOBILE_ASC_N_FREQ,
                              CP_MOBILE_ASC_MEL_BANDS, mel_col);
        audio_mel_log(mel_col, CP_MOBILE_ASC_MEL_BANDS, CP_MOBILE_ASC_LOG_EPS);

        for (int m = 0; m < CP_MOBILE_ASC_MEL_BANDS; ++m) {
            mel_out[m * CP_MOBILE_ASC_MEL_FRAMES + frame_idx] = mel_col[m];
        }
        ++frame_idx;
    }
}

void cp_mobile_asc_postprocess(const float *logits, cp_mobile_asc_result_t *out) {
    float maxv = logits[0];
    for (uint32_t i = 1; i < CP_MOBILE_ASC_CLASSES; i++)
        if (logits[i] > maxv) maxv = logits[i];
    float sum = 0.0f, p[CP_MOBILE_ASC_CLASSES];
    for (uint32_t i = 0; i < CP_MOBILE_ASC_CLASSES; i++) {
        p[i] = expf(logits[i] - maxv);
        sum += p[i];
    }
    uint8_t best = 0;
    float best_p = p[0] / sum;
    for (uint32_t i = 1; i < CP_MOBILE_ASC_CLASSES; i++) {
        float pi = p[i] / sum;
        if (pi > best_p) { best_p = pi; best = (uint8_t)i; }
    }
    out->label = best;
    out->confidence = best_p;
}
