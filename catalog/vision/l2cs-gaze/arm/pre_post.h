/* Copyright © 2026 Analog Devices, Inc. */
#ifndef L2CS_GAZE_PRE_POST_H
#define L2CS_GAZE_PRE_POST_H

#include <stdint.h>

#define L2CS_H 224
#define L2CS_W 224
#define L2CS_C 3
#define L2CS_OUT_FLOATS 2

typedef struct { uint8_t rgb[L2CS_H][L2CS_W][L2CS_C]; } l2cs_rgb_t;
typedef struct { float chw[L2CS_C][L2CS_H][L2CS_W]; } l2cs_input_t;
typedef struct { float pitch_deg; float yaw_deg; } l2cs_result_t;

/* Resize a packed RGB888 image of any size to L2CS_W x L2CS_H the way Pillow's
 * Image.resize(BILINEAR) does (antialiased when it shrinks), for a face crop
 * that does not arrive at the model's size. Returns 0, or -1 when the image is
 * more than 20x the model's size. */
int l2cs_resize(const uint8_t *src, uint32_t w, uint32_t h, l2cs_rgb_t *out);
void l2cs_preprocess(const l2cs_rgb_t *rgb, l2cs_input_t *out);
void l2cs_postprocess(const float *out_raw, l2cs_result_t *result);

#endif
