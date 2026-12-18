/* Copyright © 2026 Analog Devices, Inc. */
#ifndef TINIERHAR_PRE_POST_H
#define TINIERHAR_PRE_POST_H

#include <stdint.h>

#define THAR_WINDOW   128
#define THAR_CHANNELS 6
#define THAR_HOP      64
#define THAR_CLASSES  6

typedef struct { float ax, ay, az, gx, gy, gz; } imu_sample_t;

typedef struct {
    imu_sample_t ring[THAR_WINDOW];
    uint32_t head;
    uint32_t filled;
} thar_ring_t;

typedef struct { float frame[THAR_CHANNELS][THAR_WINDOW]; } thar_input_t;
typedef struct { uint8_t label; float confidence; } thar_result_t;

extern const char *const thar_class_names[THAR_CLASSES];

void thar_ring_init(thar_ring_t *r);
void thar_ring_push(thar_ring_t *r, const imu_sample_t *s);
int  thar_ring_ready(const thar_ring_t *r);
void thar_prepare_frame(const thar_ring_t *r, thar_input_t *frame);
void thar_postprocess(const float *logits, thar_result_t *out);

#endif
