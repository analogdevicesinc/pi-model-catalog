#ifndef EFFICIENTAT_MN04_PRE_POST_H
#define EFFICIENTAT_MN04_PRE_POST_H

#include <stdint.h>

#define EFFICIENTAT_SR         32000
#define EFFICIENTAT_MEL_BANDS  128
#define EFFICIENTAT_MEL_FRAMES 200
#define EFFICIENTAT_CLASSES    527
/* One model call scores 2 s of audio: 1 + (64000 - 1) / 320 = 200 frames,
 * exactly the program's input. */
#define EFFICIENTAT_WINDOW_SAMPLES (2 * EFFICIENTAT_SR)
/* arm/app.c scores a 2 s window every hop: one result per second by default. */
#ifndef EFFICIENTAT_HOP_SAMPLES
#define EFFICIENTAT_HOP_SAMPLES EFFICIENTAT_SR
#endif

/* Log-mel front end, the one the checkpoint was trained on (upstream EfficientAT
 * AugmentMelSTFT, eval mode) and python/features.py computes: pre-emphasis 0.97,
 * centred STFT with reflect padding, an 800-sample symmetric Hann window inside a
 * 1024-point FFT at a 320-sample hop, 128 Kaldi mel triangles over 0 to 15 kHz,
 * log(mel + 1e-5), then (x + 4.5) / 5. */
#define EFFICIENTAT_N_FFT      1024
#define EFFICIENTAT_WIN_LENGTH 800
#define EFFICIENTAT_HOP        320
#define EFFICIENTAT_N_FREQ     (EFFICIENTAT_N_FFT / 2 + 1)   /* 513 */
#define EFFICIENTAT_PREEMPHASIS 0.97f
#define EFFICIENTAT_LOG_EPS    1e-5f
#define EFFICIENTAT_MEL_OFFSET 4.5f
#define EFFICIENTAT_MEL_SCALE  5.0f

typedef struct {
    uint16_t class_id;
    float score;
} efficientat_tag_t;

/* audio: 2 s at 32 kHz (n_samples = EFFICIENTAT_WINDOW_SAMPLES); mel_out: (128, 200)
 * band-major, the program's input layout. */
void efficientat_compute_mel(const float *audio, uint32_t n_samples, float *mel_out);
/* The same for a full window that moved by `shift` frames (hop / 320) since mel_out
 * was computed; reuses the frames both windows share. */
void efficientat_compute_mel_shift(const float *audio, uint32_t shift, float *mel_out);
void efficientat_postprocess(const float *logits, efficientat_tag_t *out, int top_k);

#endif
