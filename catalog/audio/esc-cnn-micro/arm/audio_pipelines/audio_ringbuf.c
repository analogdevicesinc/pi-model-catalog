/* Copyright © 2026 Analog Devices, Inc. */
/* SPDX-License-Identifier: Apache-2.0
 * This file is licensed under the Apache License, Version 2.0
 * (https://www.apache.org/licenses/LICENSE-2.0), whatever licence covers
 * the directory it is copied into. */
#include "audio_ringbuf.h"

#include <string.h>

void audio_ringbuf_init(audio_ringbuf_t *rb)
{
    if (!rb) { return; }
    memset(rb->data, 0, sizeof(rb->data));
    rb->head = 0;
    rb->tail = 0;
    rb->count = 0;
}

int32_t audio_ringbuf_push(audio_ringbuf_t *rb, const float *src, int32_t n)
{
    if (!rb || !src || n <= 0) { return 0; }
    int32_t free_slots = RINGBUF_CAPACITY - rb->count;
    if (n > free_slots) { n = free_slots; }
    for (int32_t i = 0; i < n; ++i) {
        rb->data[rb->head] = src[i];
        rb->head = (rb->head + 1) % RINGBUF_CAPACITY;
    }
    rb->count += n;
    return n;
}

int32_t audio_ringbuf_peek(const audio_ringbuf_t *rb, float *dst, int32_t n)
{
    if (!rb || !dst || n <= 0) { return 0; }
    if (n > rb->count) { return 0; }
    int32_t idx = rb->tail;
    for (int32_t i = 0; i < n; ++i) {
        dst[i] = rb->data[idx];
        idx = (idx + 1) % RINGBUF_CAPACITY;
    }
    return n;
}

int32_t audio_ringbuf_advance(audio_ringbuf_t *rb, int32_t n)
{
    if (!rb || n <= 0) { return 0; }
    if (n > rb->count) { n = rb->count; }
    rb->tail = (rb->tail + n) % RINGBUF_CAPACITY;
    rb->count -= n;
    return n;
}

int32_t audio_ringbuf_pop(audio_ringbuf_t *rb, float *dst, int32_t n)
{
    int32_t got = audio_ringbuf_peek(rb, dst, n);
    if (got > 0) { audio_ringbuf_advance(rb, got); }
    return got;
}

int32_t audio_ringbuf_ola_add(audio_ringbuf_t *rb,
                              int32_t offset,
                              const float *src,
                              int32_t n)
{
    if (!rb || !src || n <= 0 || offset < 0) { return 0; }
    int32_t end = offset + n;
    if (end > RINGBUF_CAPACITY) { return 0; }

    /* Zero-extend occupancy so OLA region is inside the valid window. */
    while (rb->count < end) {
        rb->data[rb->head] = 0.0f;
        rb->head = (rb->head + 1) % RINGBUF_CAPACITY;
        rb->count += 1;
    }
    int32_t idx = (rb->tail + offset) % RINGBUF_CAPACITY;
    for (int32_t i = 0; i < n; ++i) {
        rb->data[idx] += src[i];
        idx = (idx + 1) % RINGBUF_CAPACITY;
    }
    return n;
}
