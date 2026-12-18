/* Copyright © 2026 Analog Devices, Inc. */
#include "pre_post.h"

#include <math.h>
#include <string.h>

#include "audio_stft.h"
#include "audio_mel.h"
#include "audio_ringbuf.h"

/* Baked Slaney mel filterbank, row-major (ESC_CNN_MEL_BANDS, ESC_CNN_N_FREQ).
 * Generated from audio_pipelines.python.mel_filterbank() at export time --
 * see esc_cnn_micro_mel.c. Keeping the matrix as opaque data means the device
 * and the Python reference ship exactly one mel formula. */
extern const float esc_cnn_micro_mel_weights[ESC_CNN_MEL_BANDS * ESC_CNN_N_FREQ];

/* Class names in the order the shipped head emits them.
 *
 * Firmware cannot read a .pt, so this is the one surface that has to restate
 * the vocabulary. The order is copied from the `labels` list inside
 * weights/esc_cnn_micro.pt, which python/demo.py reads at run time. If the
 * checkpoint is retrained, update this array and ESC_CNN_CLASSES together. */
const char *const esc_cnn_class_names[ESC_CNN_CLASSES] = {
    "dog", "cat", "insects", "rain", "sea_waves",
    "crackling_fire", "chirping_birds", "water_drops", "wind", "pouring_water",
    "toilet_flush", "thunderstorm", "sneezing", "clapping", "breathing",
    "coughing", "footsteps", "laughing", "knock", "keyboard_typing",
    "squeak", "clock_tick", "glass_breaking", "siren", "car_horn",
    "engine", "train", "church_bells", "fireworks", "sawing"
};

/* Log-mel front-end. Streams the 1 s window through the shared STFT / mel
 * primitives one hop at a time -- identical math to mel_spec() in
 * the shared Python audio front end so the C feature matches the training-time
 * Python feature to within float noise. Output is (ESC_CNN_MEL_BANDS,
 * ESC_CNN_MEL_FRAMES), row-major (band-major), matching the model's
 * (1, 1, 30, 40) input. */
void esc_cnn_compute_mel(const float *audio, uint32_t n_samples, float *mel_out) {
    static audio_stft_ctx_t stft;
    static audio_ringbuf_t rb;
    static float frame[ESC_CNN_N_FFT];
    static float real[ESC_CNN_N_FREQ];
    static float imag[ESC_CNN_N_FREQ];
    static float power[ESC_CNN_N_FREQ];
    static float band[ESC_CNN_MEL_BANDS];

    audio_stft_init(&stft, ESC_CNN_N_FFT, STFT_WIN_HANN_PERIODIC);
    audio_ringbuf_init(&rb);

    /* Zero the feature so trailing frames are well-defined when the input is
     * shorter than 40 frames (the 16000-sample window gives 38). */
    memset(mel_out, 0,
           (size_t)ESC_CNN_MEL_BANDS * ESC_CNN_MEL_FRAMES * sizeof(float));

    uint32_t fed = 0;       /* samples already pushed into the ring buffer */
    int32_t f = 0;          /* current output frame index */
    while (f < ESC_CNN_MEL_FRAMES) {
        while (audio_ringbuf_available(&rb) < ESC_CNN_N_FFT
               && fed < n_samples) {
            int32_t want = ESC_CNN_HOP;
            if (fed + (uint32_t)want > n_samples) {
                want = (int32_t)(n_samples - fed);
            }
            audio_ringbuf_push(&rb, &audio[fed], want);
            fed += (uint32_t)want;
        }
        if (audio_ringbuf_available(&rb) < ESC_CNN_N_FFT) {
            break;  /* not enough samples left for another full frame */
        }

        audio_ringbuf_peek(&rb, frame, ESC_CNN_N_FFT);
        audio_ringbuf_advance(&rb, ESC_CNN_HOP);

        audio_stft_frame(&stft, frame, real, imag);
        for (int32_t k = 0; k < ESC_CNN_N_FREQ; ++k) {
            power[k] = real[k] * real[k] + imag[k] * imag[k];
        }
        audio_mel_apply_power(power, esc_cnn_micro_mel_weights,
                              ESC_CNN_N_FREQ, ESC_CNN_MEL_BANDS, band);
        audio_mel_log(band, ESC_CNN_MEL_BANDS, ESC_CNN_LOG_EPS);
        /* Scatter the frame's mel vector into the band-major output. */
        for (int32_t m = 0; m < ESC_CNN_MEL_BANDS; ++m) {
            mel_out[(size_t)m * ESC_CNN_MEL_FRAMES + f] = band[m];
        }
        ++f;
    }
}

void esc_cnn_postprocess(const float *logits, esc_cnn_result_t *out) {
    float maxv = logits[0];
    for (uint32_t i = 1; i < ESC_CNN_CLASSES; i++)
        if (logits[i] > maxv) maxv = logits[i];
    float sum = 0.0f, p[ESC_CNN_CLASSES];
    for (uint32_t i = 0; i < ESC_CNN_CLASSES; i++) {
        p[i] = expf(logits[i] - maxv);
        sum += p[i];
    }
    uint8_t best = 0;
    float best_p = p[0] / sum;
    for (uint32_t i = 1; i < ESC_CNN_CLASSES; i++) {
        float pi = p[i] / sum;
        if (pi > best_p) { best_p = pi; best = (uint8_t)i; }
    }
    out->label = best;
    out->confidence = best_p;
}
