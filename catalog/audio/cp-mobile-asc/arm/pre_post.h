/* Copyright © 2026 Analog Devices, Inc. */
#ifndef CP_MOBILE_ASC_PRE_POST_H
#define CP_MOBILE_ASC_PRE_POST_H

#include <stdint.h>

#define CP_MOBILE_ASC_SR         16000
#define CP_MOBILE_ASC_MEL_BANDS  256
#define CP_MOBILE_ASC_MEL_FRAMES 100
/* 30: the shipped head's classes, matching the `labels` list in
 * weights/cp-mobile-asc.pt and output.classes in metadata.yaml. */
#define CP_MOBILE_ASC_CLASSES    30

/* Log-mel front-end parameters. Match the shared reference
 * audio_pipelines.python.mel_spec(sr=16000, n_fft=2048, hop=160, n_mels=256,
 * fmin=0, fmax=8000, log=True) that python/demo.py is standardized on.
 * n_fft=2048 is already a power of two, mapping directly onto the radix-2
 * FFT in audio_stft.c. */
#define CP_MOBILE_ASC_N_FFT      2048
#define CP_MOBILE_ASC_HOP        160
#define CP_MOBILE_ASC_N_FREQ     (CP_MOBILE_ASC_N_FFT / 2 + 1)   /* 1025 */
#define CP_MOBILE_ASC_FMIN       0.0f
#define CP_MOBILE_ASC_FMAX       8000.0f
#define CP_MOBILE_ASC_LOG_EPS    1e-10f

typedef struct { uint8_t label; float confidence; } cp_mobile_asc_result_t;

extern const char *const cp_mobile_asc_class_names[CP_MOBILE_ASC_CLASSES];

void cp_mobile_asc_compute_mel(const float *audio, uint32_t n_samples, float *mel_out);
void cp_mobile_asc_postprocess(const float *logits, cp_mobile_asc_result_t *out);

#endif
