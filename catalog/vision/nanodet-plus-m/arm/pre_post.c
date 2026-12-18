/* Copyright © 2026 Analog Devices, Inc. */
/*
 * NanoDet-Plus-m preprocess (BGR normalize, HWC->CHW) + GFL decode + NMS.
 * The camera pipeline upstream is expected to deliver 320x320 RGB frames;
 * nanodet_resize brings an image of another size there as the laptop demo does.
 */

#include "pre_post.h"
#include <math.h>
#include <stddef.h>
#include <string.h>

/* OpenCV-order BGR mean/std (the upstream NanoDet training convention). */
static const float MEAN_BGR[NANODET_C] = { 103.53f, 116.28f, 123.675f };
static const float STD_BGR[NANODET_C]  = {  57.375f,  57.12f,  58.395f };

static const int STRIDES[4]   = { 8, 16, 32, 64 };
static const int GRID_SIZE[4] = { 40, 20, 10, 5 };   /* 320 / stride */

void nanodet_preprocess(const nanodet_rgb_t *rgb, nanodet_input_t *out) {
    /* Channel order swap from RGB (camera) to BGR (training) + per-channel
     * (pixel - mean) / std, all in a single pass. */
    for (int c = 0; c < NANODET_C; c++) {
        const int src_c = NANODET_C - 1 - c;   /* 0<-2, 1<-1, 2<-0 */
        const float m = MEAN_BGR[c];
        const float s_inv = 1.0f / STD_BGR[c];
        for (int y = 0; y < NANODET_H; y++) {
            for (int x = 0; x < NANODET_W; x++) {
                out->chw[c][y][x] = ((float)rgb->rgb[y][x][src_c] - m) * s_inv;
            }
        }
    }
}

/* Softmax over the 8 bins of one side; return expectation E[bin] in [0, 7]. */
static float dfl_expected_value(const float *bins) {
    float maxv = bins[0];
    for (int i = 1; i <= NANODET_REG_MAX; i++) {
        if (bins[i] > maxv) maxv = bins[i];
    }
    float e[NANODET_REG_MAX + 1];
    float sum = 0.0f;
    for (int i = 0; i <= NANODET_REG_MAX; i++) {
        e[i] = expf(bins[i] - maxv);
        sum += e[i];
    }
    float ev = 0.0f;
    for (int i = 0; i <= NANODET_REG_MAX; i++) {
        ev += (e[i] / sum) * (float)i;
    }
    return ev;
}

static float iou(const nanodet_detection_t *a, const nanodet_detection_t *b) {
    const float xx1 = a->x1 > b->x1 ? a->x1 : b->x1;
    const float yy1 = a->y1 > b->y1 ? a->y1 : b->y1;
    const float xx2 = a->x2 < b->x2 ? a->x2 : b->x2;
    const float yy2 = a->y2 < b->y2 ? a->y2 : b->y2;
    const float w = xx2 > xx1 ? xx2 - xx1 : 0.0f;
    const float h = yy2 > yy1 ? yy2 - yy1 : 0.0f;
    const float inter = w * h;
    const float area_a = (a->x2 - a->x1) * (a->y2 - a->y1);
    const float area_b = (b->x2 - b->x1) * (b->y2 - b->y1);
    const float denom = area_a + area_b - inter;
    return denom > 1e-9f ? inter / denom : 0.0f;
}

/* Insertion sort descending by score, short lists only. */
static void sort_desc(nanodet_detection_t *d, uint32_t n) {
    for (uint32_t i = 1; i < n; i++) {
        nanodet_detection_t key = d[i];
        int32_t j = (int32_t)i - 1;
        while (j >= 0 && d[j].score < key.score) {
            d[j + 1] = d[j];
            j--;
        }
        d[j + 1] = key;
    }
}

#define NANODET_MAX_CAND 512

uint32_t nanodet_postprocess(const float *raw,
                             float score_thresh, float iou_thresh,
                             nanodet_detection_t *out, uint32_t max_out) {
    /* 1. Collect one candidate per (anchor, class) whose score beats the
     * threshold, as the laptop demo does: an anchor can yield boxes of
     * several classes. The 4 sides are decoded once per anchor. When the
     * buffer is full, a new candidate replaces the lowest-scoring one if it
     * scores higher. */
    static nanodet_detection_t cand[NANODET_MAX_CAND];
    uint32_t n_cand = 0;

    uint32_t anchor_idx = 0;
    for (int level = 0; level < 4; level++) {
        const int stride = STRIDES[level];
        const int grid = GRID_SIZE[level];
        for (int gy = 0; gy < grid; gy++) {
            for (int gx = 0; gx < grid; gx++, anchor_idx++) {
                const float *row = raw + anchor_idx * NANODET_OUT_DIM;
                int decoded = 0;
                float x1 = 0.0f, y1 = 0.0f, x2 = 0.0f, y2 = 0.0f;

                for (int c = 0; c < NANODET_NUM_CLASSES; c++) {
                    const float sc = row[c];          /* already sigmoid'd */
                    if (!(sc > score_thresh)) continue;

                    if (!decoded) {
                        /* Decode 4 sides via Distribution Focal Loss expectation. */
                        const float *reg = row + NANODET_NUM_CLASSES;
                        const float dl = dfl_expected_value(reg + 0 * (NANODET_REG_MAX + 1));
                        const float dt = dfl_expected_value(reg + 1 * (NANODET_REG_MAX + 1));
                        const float dr = dfl_expected_value(reg + 2 * (NANODET_REG_MAX + 1));
                        const float db = dfl_expected_value(reg + 3 * (NANODET_REG_MAX + 1));
                        /* The prior sits at the cell's top-left corner, not its
                         * centre: that is the convention the checkpoint was
                         * trained under. A half-cell offset here shifts every
                         * box right and down by half a stride. */
                        const float cx = (float)gx * (float)stride;
                        const float cy = (float)gy * (float)stride;
                        x1 = cx - dl * (float)stride;
                        y1 = cy - dt * (float)stride;
                        x2 = cx + dr * (float)stride;
                        y2 = cy + db * (float)stride;
                        decoded = 1;
                    }

                    uint32_t slot = n_cand;
                    if (n_cand >= NANODET_MAX_CAND) {
                        uint32_t lo = 0;
                        for (uint32_t k = 1; k < NANODET_MAX_CAND; k++) {
                            if (cand[k].score < cand[lo].score) lo = k;
                        }
                        if (cand[lo].score >= sc) continue;
                        slot = lo;
                    } else {
                        n_cand++;
                    }
                    cand[slot].class_idx = (uint16_t)c;
                    cand[slot].score     = sc;
                    cand[slot].x1        = x1;
                    cand[slot].y1        = y1;
                    cand[slot].x2        = x2;
                    cand[slot].y2        = y2;
                }
            }
        }
    }

    /* 2. Per-class NMS over the 80 COCO classes using sort-then-suppress:
     * a box only suppresses a lower-scoring box of the SAME class (see the
     * class_idx guard below), so overlapping boxes of different classes in
     * the same spatial cell both survive. */
    sort_desc(cand, n_cand);

    static uint8_t keep[NANODET_MAX_CAND];
    memset(keep, 1, n_cand);
    for (uint32_t i = 0; i < n_cand; i++) {
        if (!keep[i]) continue;
        for (uint32_t j = i + 1; j < n_cand; j++) {
            if (!keep[j]) continue;
            if (cand[i].class_idx != cand[j].class_idx) continue;
            if (iou(&cand[i], &cand[j]) >= iou_thresh) keep[j] = 0;
        }
    }

    uint32_t n_out = 0;
    for (uint32_t i = 0; i < n_cand && n_out < max_out; i++) {
        if (keep[i]) out[n_out++] = cand[i];
    }
    return n_out;
}

/* ---- image resize ------------------------------------------------------
 * Pillow's antialiased resampling of an 8-bit image (Image.resize with
 * BILINEAR or BICUBIC): per output pixel a filter whose support grows with
 * the downscale factor, coefficients normalised and rounded to 22-bit fixed
 * point, a horizontal pass rounded to 8 bits, then a vertical pass. Only the
 * window [x0, x0 + dw) x [y0, y0 + dh) of the ow x oh result is produced, so a
 * resize followed by a crop needs no full-size buffer. Horizontal rows are
 * kept in a ring of RS_KMAX rows. */

#define RS_PRECISION_BITS 22
#define RS_KMAX 41          /* taps: bilinear down to 1/20, bicubic to 1/10 */
#define RS_DST_MAX_W NANODET_W

static double rs_filter(double x, int bicubic) {
    if (x < 0.0) x = -x;
    if (!bicubic) return x < 1.0 ? 1.0 - x : 0.0;
    if (x < 1.0) return ((-0.5 + 2.0) * x - (-0.5 + 3.0)) * x * x + 1.0;
    if (x < 2.0) return (((x - 5.0) * x + 8.0) * x - 4.0) * -0.5;
    return 0.0;
}

/* Fixed-point taps for output index i of an in_size -> out_size resize. */
static int rs_taps(uint32_t in_size, uint32_t out_size, uint32_t i, int bicubic,
                   int32_t *k, int32_t *first, int32_t *count) {
    const double scale = (double)in_size / (double)out_size;
    const double filterscale = scale < 1.0 ? 1.0 : scale;
    const double support = (bicubic ? 2.0 : 1.0) * filterscale;
    const int ksize = (int)ceil(support) * 2 + 1;
    if (ksize > RS_KMAX) return -1;
    const double center = ((double)i + 0.5) * scale;
    const double ss = 1.0 / filterscale;
    int xmin = (int)(center - support + 0.5);
    if (xmin < 0) xmin = 0;
    int xmax = (int)(center + support + 0.5);
    if (xmax > (int)in_size) xmax = (int)in_size;
    xmax -= xmin;
    double w[RS_KMAX];
    double ww = 0.0;
    for (int x = 0; x < xmax; x++) {
        w[x] = rs_filter(((double)(x + xmin) - center + 0.5) * ss, bicubic);
        ww += w[x];
    }
    for (int x = 0; x < xmax; x++) {
        const double v = ww != 0.0 ? w[x] / ww : w[x];
        k[x] = v < 0.0 ? (int32_t)(-0.5 + v * (1 << RS_PRECISION_BITS))
                       : (int32_t)(0.5 + v * (1 << RS_PRECISION_BITS));
    }
    *first = xmin;
    *count = xmax;
    return 0;
}

static uint8_t rs_clip8(int32_t v) {
    v >>= RS_PRECISION_BITS;
    return (uint8_t)(v < 0 ? 0 : (v > 255 ? 255 : v));
}

static int rs_resize_window(const uint8_t *src, uint32_t sw, uint32_t sh,
                            uint32_t ow, uint32_t oh, uint32_t x0, uint32_t y0,
                            uint32_t dw, uint32_t dh, int bicubic, uint8_t *dst) {
    static int32_t hk[RS_DST_MAX_W][RS_KMAX];
    static int32_t hfirst[RS_DST_MAX_W], hcount[RS_DST_MAX_W];
    static uint8_t ring[RS_KMAX][RS_DST_MAX_W * 3];
    int32_t ring_row[RS_KMAX];
    int32_t vk[RS_KMAX], vfirst, vcount;

    if (dw > RS_DST_MAX_W || x0 + dw > ow || y0 + dh > oh || sw == 0 || sh == 0) return -1;
    for (uint32_t x = 0; x < dw; x++)
        if (rs_taps(sw, ow, x0 + x, bicubic, hk[x], &hfirst[x], &hcount[x]) != 0) return -1;
    for (int r = 0; r < RS_KMAX; r++) ring_row[r] = -1;

    for (uint32_t y = 0; y < dh; y++) {
        if (rs_taps(sh, oh, y0 + y, bicubic, vk, &vfirst, &vcount) != 0) return -1;
        for (int32_t t = 0; t < vcount; t++) {
            const int32_t row = vfirst + t;
            uint8_t *line = ring[row % RS_KMAX];
            if (ring_row[row % RS_KMAX] == row) continue;
            const uint8_t *in = src + (size_t)row * sw * 3u;
            for (uint32_t x = 0; x < dw; x++) {
                for (int c = 0; c < 3; c++) {
                    int32_t acc = 1 << (RS_PRECISION_BITS - 1);
                    for (int32_t j = 0; j < hcount[x]; j++)
                        acc += (int32_t)in[(size_t)(hfirst[x] + j) * 3u + c] * hk[x][j];
                    line[x * 3u + c] = rs_clip8(acc);
                }
            }
            ring_row[row % RS_KMAX] = row;
        }
        uint8_t *out = dst + (size_t)y * dw * 3u;
        for (uint32_t x = 0; x < dw * 3u; x++) {
            int32_t acc = 1 << (RS_PRECISION_BITS - 1);
            for (int32_t t = 0; t < vcount; t++)
                acc += (int32_t)ring[(vfirst + t) % RS_KMAX][x] * vk[t];
            out[x] = rs_clip8(acc);
        }
    }
    return 0;
}

int nanodet_resize(const uint8_t *src, uint32_t w, uint32_t h, nanodet_rgb_t *out) {
    if (!src || w == 0 || h == 0) return -1;
    return rs_resize_window(src, w, h, NANODET_W, NANODET_H, 0u, 0u, NANODET_W, NANODET_H, 1,
                            &out->rgb[0][0][0]);
}

/* COCO 80 class names (index-aligned with the model head). */
const char *const nanodet_class_names[NANODET_NUM_CLASSES] = {
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train",
    "truck", "boat", "traffic light", "fire hydrant", "stop sign",
    "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag",
    "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite",
    "baseball bat", "baseball glove", "skateboard", "surfboard",
    "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon",
    "bowl", "banana", "apple", "sandwich", "orange", "broccoli", "carrot",
    "hot dog", "pizza", "donut", "cake", "chair", "couch", "potted plant",
    "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote",
    "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
    "hair drier", "toothbrush"
};
