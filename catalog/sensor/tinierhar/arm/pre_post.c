/* Copyright © 2026 Analog Devices, Inc. */
#include "pre_post.h"

#include <math.h>
#include <string.h>

const char *const thar_class_names[THAR_CLASSES] = {
    "walking", "walking_upstairs", "walking_downstairs",
    "sitting", "standing", "laying"
};

void thar_ring_init(thar_ring_t *r) { memset(r, 0, sizeof(*r)); }

void thar_ring_push(thar_ring_t *r, const imu_sample_t *s) {
    r->ring[r->head] = *s;
    r->head = (r->head + 1) % THAR_WINDOW;
    if (r->filled < THAR_WINDOW) r->filled++;
}

int thar_ring_ready(const thar_ring_t *r) { return r->filled >= THAR_WINDOW; }

void thar_prepare_frame(const thar_ring_t *r, thar_input_t *frame) {
    for (uint32_t i = 0; i < THAR_WINDOW; i++) {
        uint32_t idx = (r->head + i) % THAR_WINDOW;
        const imu_sample_t *s = &r->ring[idx];
        frame->frame[0][i] = s->ax;
        frame->frame[1][i] = s->ay;
        frame->frame[2][i] = s->az;
        frame->frame[3][i] = s->gx;
        frame->frame[4][i] = s->gy;
        frame->frame[5][i] = s->gz;
    }
    /* Per-channel, per-window standardisation. The checkpoint was trained on
     * standardised windows, and python/demo.py does the same thing; raw units
     * are outside what the network was fitted on. */
    for (uint32_t c = 0; c < THAR_CHANNELS; c++) {
        float sum = 0.0f;
        for (uint32_t i = 0; i < THAR_WINDOW; i++) sum += frame->frame[c][i];
        const float mean = sum / (float)THAR_WINDOW;
        float var = 0.0f;
        for (uint32_t i = 0; i < THAR_WINDOW; i++) {
            const float d = frame->frame[c][i] - mean;
            var += d * d;
        }
        const float inv = 1.0f / (sqrtf(var / (float)THAR_WINDOW) + 1e-6f);
        for (uint32_t i = 0; i < THAR_WINDOW; i++)
            frame->frame[c][i] = (frame->frame[c][i] - mean) * inv;
    }
}

void thar_postprocess(const float *logits, thar_result_t *out) {
    float maxv = logits[0];
    for (uint32_t i = 1; i < THAR_CLASSES; i++) if (logits[i] > maxv) maxv = logits[i];
    float sum = 0.0f, p[THAR_CLASSES];
    for (uint32_t i = 0; i < THAR_CLASSES; i++) { p[i] = expf(logits[i] - maxv); sum += p[i]; }
    uint8_t best = 0;
    float best_p = p[0] / sum;
    for (uint32_t i = 1; i < THAR_CLASSES; i++) {
        float pi = p[i] / sum;
        if (pi > best_p) { best_p = pi; best = (uint8_t)i; }
    }
    out->label = best;
    out->confidence = best_p;
}
