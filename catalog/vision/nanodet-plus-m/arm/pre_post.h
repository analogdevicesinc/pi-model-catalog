/* Copyright © 2026 Analog Devices, Inc. */
#ifndef NANODET_PRE_POST_H
#define NANODET_PRE_POST_H

#include <stdint.h>

#define NANODET_H           320
#define NANODET_W           320
#define NANODET_C           3
#define NANODET_NUM_CLASSES 80
#define NANODET_REG_MAX     7          /* 8 bins per side */
#define NANODET_REG_BINS    ((NANODET_REG_MAX + 1) * 4)
#define NANODET_OUT_DIM     (NANODET_NUM_CLASSES + NANODET_REG_BINS)   /* 112 */
#define NANODET_NUM_ANCHORS 2125       /* 40^2 + 20^2 + 10^2 + 5^2 */
#define NANODET_MAX_DETS    32

typedef struct { uint8_t rgb[NANODET_H][NANODET_W][NANODET_C]; } nanodet_rgb_t;
typedef struct { float   chw[NANODET_C][NANODET_H][NANODET_W]; } nanodet_input_t;

typedef struct {
    uint16_t class_idx;
    float    score;
    float    x1, y1, x2, y2;      /* pixel coordinates in the 320x320 input */
} nanodet_detection_t;

/* An RGB HWC image of w x h pixels resized to 320x320 as python/demo.py does it:
 * Pillow's Image.resize with its default BICUBIC filter for an RGB image,
 * antialiased when it shrinks, the aspect ratio not kept. Returns 0, or -1 for an
 * empty image or a shrink beyond the filter's reach (more than 10x per axis). */
int nanodet_resize(const uint8_t *src, uint32_t w, uint32_t h, nanodet_rgb_t *out);

/* BGR normalize (NanoDet convention): out = (bgr - mean) / std. */
void nanodet_preprocess(const nanodet_rgb_t *rgb, nanodet_input_t *out);

/* Decode GFL output, apply per-class score threshold, run NMS.
 * `raw` is laid out as [NANODET_NUM_ANCHORS][NANODET_OUT_DIM].
 * Returns the number of kept detections (<= max_out). */
uint32_t nanodet_postprocess(const float *raw,
                             float score_thresh, float iou_thresh,
                             nanodet_detection_t *out, uint32_t max_out);

extern const char *const nanodet_class_names[NANODET_NUM_CLASSES];

#endif
