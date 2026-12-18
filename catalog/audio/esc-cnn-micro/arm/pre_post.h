/* Copyright © 2026 Analog Devices, Inc. */
#ifndef ESC_CNN_MICRO_PRE_POST_H
#define ESC_CNN_MICRO_PRE_POST_H

#include <stdint.h>

#define ESC_CNN_SR         16000
#define ESC_CNN_MEL_BANDS  30
#define ESC_CNN_MEL_FRAMES 40
#define ESC_CNN_CLASSES    30

/* Log-mel front-end parameters. Standardised on the shared audio_pipelines DSP
 * library (power-of-two n_fft, no centering, Slaney mel) so the firmware
 * feature is the same definition the Python demo / export use.
 *   sr=16000, n_fft=1024, hop=400, n_mels=30, fmin=0, fmax=8000, log(.+1e-8).
 * A 1 s (16000-sample) window yields (16000 - 1024) / 400 + 1 = 38 frames,
 * zero-padded out to the model's 40-frame input. The model input is
 * (1, 1, 30, 40) -- mel-major, so mel_out is row-major (ESC_CNN_MEL_BANDS,
 * ESC_CNN_MEL_FRAMES) with the band index outermost. */
#define ESC_CNN_N_FFT      1024
#define ESC_CNN_HOP        400
#define ESC_CNN_N_FREQ     (ESC_CNN_N_FFT / 2 + 1)   /* 513 */
#define ESC_CNN_LOG_EPS    1e-8f

typedef struct { uint8_t label; float confidence; } esc_cnn_result_t;

extern const char *const esc_cnn_class_names[ESC_CNN_CLASSES];

/* Compute a (ESC_CNN_MEL_BANDS, ESC_CNN_MEL_FRAMES) log-mel spectrogram,
 * row-major (band-major), into mel_out. */
void esc_cnn_compute_mel(const float *audio, uint32_t n_samples, float *mel_out);
void esc_cnn_postprocess(const float *logits, esc_cnn_result_t *out);

#endif
