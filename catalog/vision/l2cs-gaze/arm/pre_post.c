/* Copyright © 2026 Analog Devices, Inc. */
/*
 * L2CS-Gaze pre/post.
 * Preprocess: HWC uint8 -> CHW float32 with ImageNet normalization.
 * Postprocess: straight copy of the two scalar outputs.
 */

#include "pre_post.h"

#include <math.h>
#include <stddef.h>

static const float MEAN[L2CS_C] = {0.485f, 0.456f, 0.406f};
static const float STD[L2CS_C]  = {0.229f, 0.224f, 0.225f};

void l2cs_preprocess(const l2cs_rgb_t *rgb, l2cs_input_t *out) {
    for (int y = 0; y < L2CS_H; y++) {
        for (int x = 0; x < L2CS_W; x++) {
            for (int c = 0; c < L2CS_C; c++) {
                float v = (float)rgb->rgb[y][x][c] * (1.0f / 255.0f);
                out->chw[c][y][x] = (v - MEAN[c]) / STD[c];
            }
        }
    }
}

void l2cs_postprocess(const float *out_raw, l2cs_result_t *result) {
    result->pitch_deg = out_raw[0];
    result->yaw_deg = out_raw[1];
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
#define RS_DST_MAX_W L2CS_W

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

int l2cs_resize(const uint8_t *src, uint32_t w, uint32_t h, l2cs_rgb_t *out) {
    return rs_resize_window(src, w, h, L2CS_W, L2CS_H, 0u, 0u, L2CS_W, L2CS_H, 0,
                            &out->rgb[0][0][0]);
}
