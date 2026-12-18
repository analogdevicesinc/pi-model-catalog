/* Copyright © 2026 Analog Devices, Inc. */
/* SPDX-License-Identifier: Apache-2.0
 * This file is licensed under the Apache License, Version 2.0
 * (https://www.apache.org/licenses/LICENSE-2.0), whatever licence covers
 * the directory it is copied into. */
/*
 * audio_ringbuf.h -- fixed-capacity mono float ring buffer for streaming
 * frame-based DSP.
 *
 * Use pattern:
 *   1. board_audio_read_hop(hop_buf, hop)
 *   2. audio_ringbuf_push(rb, hop_buf, hop)
 *   3. if (audio_ringbuf_available(rb) >= n_fft):
 *          audio_ringbuf_peek(rb, frame_buf, n_fft)
 *          audio_stft_frame(...)
 *          audio_ringbuf_advance(rb, hop)
 *
 * On the synthesis side use audio_ringbuf_ola_add() to accumulate IFFT
 * output and audio_ringbuf_pop() to emit finished samples to the DAC.
 */
#ifndef AUDIO_PIPELINES_RINGBUF_H
#define AUDIO_PIPELINES_RINGBUF_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#ifndef RINGBUF_CAPACITY
#define RINGBUF_CAPACITY 4096   /* 4x 2048 n_fft analysis frames. */
#endif

typedef struct {
    float data[RINGBUF_CAPACITY];
    int32_t head;   /* next write index */
    int32_t tail;   /* next read index  */
    int32_t count;  /* current occupancy, in samples */
} audio_ringbuf_t;

void audio_ringbuf_init(audio_ringbuf_t *rb);

/* Push n samples. Returns the number actually stored (< n if the buffer is
 * full). On firmware we treat full as a fatal overrun -- the caller should
 * size RINGBUF_CAPACITY so that never happens. */
int32_t audio_ringbuf_push(audio_ringbuf_t *rb, const float *src, int32_t n);

/* Peek (no consume) at the next n samples starting at the tail. Returns the
 * number copied. Fails if n > count. */
int32_t audio_ringbuf_peek(const audio_ringbuf_t *rb, float *dst, int32_t n);

/* Consume n samples from the tail. */
int32_t audio_ringbuf_advance(audio_ringbuf_t *rb, int32_t n);

/* Pop n samples = peek + advance. */
int32_t audio_ringbuf_pop(audio_ringbuf_t *rb, float *dst, int32_t n);

/* Overlap-add: add n samples of src into the buffer starting at the tail +
 * offset position, zero-extending occupancy as needed. Used on the ISTFT
 * synthesis side where frames overlap by (n_fft - hop). */
int32_t audio_ringbuf_ola_add(audio_ringbuf_t *rb,
                              int32_t offset,
                              const float *src,
                              int32_t n);

static inline int32_t audio_ringbuf_available(const audio_ringbuf_t *rb)
{
    return rb->count;
}

static inline int32_t audio_ringbuf_free(const audio_ringbuf_t *rb)
{
    return RINGBUF_CAPACITY - rb->count;
}

#ifdef __cplusplus
}
#endif

#endif /* AUDIO_PIPELINES_RINGBUF_H */
