/* Copyright © 2026 Analog Devices, Inc. */
#ifndef PITCH_CNN_PRE_POST_H
#define PITCH_CNN_PRE_POST_H

#include <stdint.h>

/*
 * Pitch-CNN (CREPE-tiny) front end and decoder.
 *
 * The exported model consumes one raw 1024-sample window (16 kHz, 64 ms) and
 * emits 360 pitch-bin activations. CREPE does NOT take a spectrogram: it
 * ingests the time-domain window directly, after the per-frame normalization
 *
 *     frame -= mean(frame)
 *     frame /= max(1e-10, std(frame))     # std uses Bessel's N-1 correction
 *
 * pitch_cnn_normalize_frame() implements exactly that transform, and
 * pitch_cnn_decode() turns the 360 activations back into a frequency. Both
 * match python/model.py::normalize and python/model.py::decode.
 */

#define PITCH_CNN_WINDOW 1024   /* samples per inference window (64 ms @ 16 kHz) */
#define PITCH_CNN_BINS   360    /* pitch bins the head emits */

/* Bin k is centred at PITCH_CNN_CENTS_BIN0 + k * PITCH_CNN_CENTS_PER_BIN cents
 * above 10 Hz, so bin 0 is 31.70 Hz and bin 359 is 2006 Hz. */
#define PITCH_CNN_CENTS_PER_BIN 20.0f
#define PITCH_CNN_CENTS_BIN0    1997.3794084376191f

/* Bins outside [F_MIN, F_MAX] are never selected as the peak. */
#define PITCH_CNN_F_MIN 50.0f
#define PITCH_CNN_F_MAX 2006.0f

/* Bins either side of the peak that contribute to the weighted average. */
#define PITCH_CNN_DECODE_HALF_WIDTH 4

/* Peak activation below this reads as unvoiced: no pitch in this window. */
#define PITCH_CNN_VOICED_THRESHOLD 0.4f

/* In-place CREPE per-frame normalization of `n` samples.
 * Mean-center, then divide by the unbiased (N-1) standard deviation, floored
 * at 1e-10 so a silent frame stays finite. */
void pitch_cnn_normalize_frame(float *frame, int n);

/* Fill `input` (len samples) with the model window and normalize it.
 * This copies a baked real frame from input/pitch_tone.wav; a board port with
 * a microphone replaces the seed with board_read_audio_window(). */
void preprocess_sample(float *input, int len);

/* Decode `bins` activations into a frequency in Hz and a confidence in [0, 1].
 * Returns 1 when the window is voiced (confidence >= the threshold above),
 * 0 when it is not. `hz` and `confidence` may not be NULL. */
int pitch_cnn_decode(const float *activations, int len,
                     float *hz, float *confidence);

/* Print the decoded pitch, its confidence and the voiced decision. */
void postprocess_result(const float *output, int len);

#endif
