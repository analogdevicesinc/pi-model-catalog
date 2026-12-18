/* Copyright © 2026 Analog Devices, Inc. */
/*
 * XLSR pre/post. Input is a 128x128 RGB HWC tile, repacked to RGB CHW and put
 * on the [0, 1] scale the program's input tensor uses. Post-processing
 * dequantizes the program's int8 CHW codes straight into an HWC uint8 tile for
 * the framebuffer.
 */

/*
 * The front end follows OpenCV's uint8 INTER_CUBIC operation for operation, so
 * the board builds the same reference and tile as python/demo.py: the weights
 * are OpenCV's interpolateCubic with the multiply-adds it fuses, rounded to
 * 1/2048; the horizontal pass sums in integers with the edge pixel repeated;
 * the vertical pass is its vector path, float with fused multiply-adds from the
 * last row, rounded half to even. Nothing else may be fused, so contraction is
 * off for this file.
 */
#pragma STDC FP_CONTRACT OFF
#ifdef __GNUC__
#ifndef __clang__
#pragma GCC optimize ("fp-contract=off")
#endif
#endif

#include <math.h>
#include <stddef.h>

#include "pre_post.h"

#define XL_ROW (XL_OUT_W * XL_C)

/* OpenCV interpolateCubic, A = -0.75, rounded to the 1/2048 grid. */
static void cubic_weights(float x, int16_t w[4]) {
    const float A = -0.75f, one = 1.0f, x1 = x + one, y = one - x;
    const float c0 = fmaf(fmaf(fmaf(A, x1, -5.0f * A), x1, 8.0f * A), x1, -4.0f * A);
    float t = fmaf(A + 2.0f, x, -(A + 3.0f));
    const float c1 = fmaf(t * x, x, one);
    t = fmaf(A + 2.0f, y, -(A + 3.0f));
    const float c2 = fmaf(t * y, y, one);
    const float c3 = one - c0 - c1 - c2;
    w[0] = (int16_t)rintf(c0 * 2048.0f);
    w[1] = (int16_t)rintf(c1 * 2048.0f);
    w[2] = (int16_t)rintf(c2 * 2048.0f);
    w[3] = (int16_t)rintf(c3 * 2048.0f);
}

/* Source index of each output column or row (the first of its four taps is one
 * before it) and its weights, for s source pixels resized to d. */
static void cubic_table(uint32_t s, uint32_t d, int32_t *ofs, int16_t (*w)[4]) {
    const double inv = (double)d / (double)s, scale = 1.0 / inv;
    for (uint32_t i = 0; i < d; i++) {
        double p = ((double)i + 0.5) * scale;
        p = p - 0.5;
        float f = (float)p;
        const int32_t k = (int32_t)floorf(f);
        f = f - (float)k;
        ofs[i] = k;
        cubic_weights(f, w[i]);
    }
}

static inline int32_t clampi(int32_t v, int32_t lo, int32_t hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

/* A sw x sh RGB HWC image (rows `stride` bytes apart) resized to 512x512. Each
 * output row goes to out when out is not NULL; otherwise its squared
 * differences from the same row of cmp are added to *sse. */
static void resize_cubic(const uint8_t *src, uint32_t sw, uint32_t sh, uint32_t stride,
                         xl_hr_t *out, const xl_hr_t *cmp, uint64_t *sse) {
    static uint8_t line[XL_ROW];
    static int32_t xofs[XL_OUT_W], yofs[XL_OUT_H];
    static int16_t xw[XL_OUT_W][4], yw[XL_OUT_H][4];
    static int32_t rows[4][XL_ROW];   /* horizontal pass of four source rows */
    int32_t row_of[4] = {-1, -1, -1, -1};

    cubic_table(sw, XL_OUT_W, xofs, xw);
    cubic_table(sh, XL_OUT_H, yofs, yw);
    for (uint32_t dy = 0; dy < XL_OUT_H; dy++) {
        const int32_t *S[4];
        for (int k = 0; k < 4; k++) {
            const int32_t sy = clampi(yofs[dy] - 1 + k, 0, (int32_t)sh - 1);
            int slot = -1;
            for (int j = 0; j < 4; j++)
                if (row_of[j] == sy) slot = j;
            if (slot < 0) {
                /* The slot of a row the four taps of this output row do not use. */
                for (int j = 0; j < 4 && slot < 0; j++) {
                    int used = 0;
                    for (int m = 0; m < 4; m++)
                        used |= row_of[j] == clampi(yofs[dy] - 1 + m, 0, (int32_t)sh - 1);
                    if (!used) slot = j;
                }
                const uint8_t *r = src + (size_t)sy * stride;
                for (uint32_t dx = 0; dx < XL_OUT_W; dx++) {
                    for (uint32_t c = 0; c < XL_C; c++) {
                        int32_t v = 0;
                        for (int m = 0; m < 4; m++) {
                            const int32_t sx = clampi(xofs[dx] - 1 + m, 0, (int32_t)sw - 1);
                            v += (int32_t)r[(size_t)sx * XL_C + c] * xw[dx][m];
                        }
                        rows[slot][dx * XL_C + c] = v;
                    }
                }
                row_of[slot] = sy;
            }
            S[k] = rows[slot];
        }
        const float scale = 1.0f / (2048.0f * 2048.0f);
        const float b0 = (float)yw[dy][0] * scale, b1 = (float)yw[dy][1] * scale;
        const float b2 = (float)yw[dy][2] * scale, b3 = (float)yw[dy][3] * scale;
        uint8_t *d = out ? &out->rgb[dy][0][0] : line;
        for (uint32_t i = 0; i < XL_ROW; i++) {
            float t = (float)S[3][i] * b3;
            t = fmaf((float)S[2][i], b2, t);
            t = fmaf((float)S[1][i], b1, t);
            t = fmaf((float)S[0][i], b0, t);
            d[i] = (uint8_t)clampi((int32_t)rintf(t), 0, 255);
        }
        if (!out) {
            const uint8_t *q = &cmp->rgb[dy][0][0];
            for (uint32_t i = 0; i < XL_ROW; i++) {
                const int32_t e = (int32_t)line[i] - (int32_t)q[i];
                *sse += (uint64_t)(e * e);
            }
        }
    }
}

/* PSNR from a sum of squared differences over the 512x512x3 bytes. */
static double psnr_db(uint64_t sse) {
    if (sse == 0) return 99.0;
    const double mse = (double)sse / (double)(XL_OUT_H * XL_ROW);
    return 20.0 * log10(255.0) - 10.0 * log10(mse);
}

/* One output code as a uint8 pixel. */
static inline uint8_t xl_pixel(int8_t code) {
    float v = ((float)code - (float)XL_OUT_ZERO_POINT) * XL_OUT_SCALE * 255.0f;
    if (v < 0.0f) v = 0.0f;
    if (v > 255.0f) v = 255.0f;
    return (uint8_t)(v + 0.5f);
}

int xl_reference(const uint8_t *rgb, uint32_t w, uint32_t h, xl_hr_t *ref) {
    if (!rgb || w == 0 || h == 0) return -1;
    const uint32_t s = w < h ? w : h;
    const uint32_t x0 = (w - s) / 2, y0 = (h - s) / 2;
    resize_cubic(rgb + ((size_t)y0 * w + x0) * XL_C, s, s, w * XL_C, ref, NULL, NULL);
    return 0;
}

void xl_area_down(const xl_hr_t *ref, xl_lr_t *lr) {
    for (int y = 0; y < XL_IN_H; y++)
        for (int x = 0; x < XL_IN_W; x++)
            for (int c = 0; c < XL_C; c++) {
                int32_t sum = 0;
                for (int j = 0; j < XL_SCALE; j++)
                    for (int i = 0; i < XL_SCALE; i++)
                        sum += ref->rgb[y * XL_SCALE + j][x * XL_SCALE + i][c];
                lr->rgb[y][x][c] = (uint8_t)rintf((float)sum * (1.0f / (XL_SCALE * XL_SCALE)));
            }
}

double xl_psnr_bicubic(const xl_lr_t *lr, const xl_hr_t *ref) {
    uint64_t sse = 0;
    resize_cubic(&lr->rgb[0][0][0], XL_IN_W, XL_IN_H, XL_IN_W * XL_C, NULL, ref, &sse);
    return psnr_db(sse);
}

double xl_psnr_sr(const xl_output_t *net, const xl_hr_t *ref, uint64_t *sum) {
    uint64_t sse = 0, acc = 0;
    for (int c = 0; c < XL_C; c++)
        for (int y = 0; y < XL_OUT_H; y++)
            for (int x = 0; x < XL_OUT_W; x++) {
                const uint8_t px = xl_pixel(net->chw[c][y][x]);
                const int32_t e = (int32_t)px - (int32_t)ref->rgb[y][x][c];
                sse += (uint64_t)(e * e);
                acc += px;
            }
    if (sum) *sum = acc;
    return psnr_db(sse);
}

void xl_preprocess(const xl_lr_t *lr, xl_input_t *out) {
    for (int y = 0; y < XL_IN_H; y++) {
        for (int x = 0; x < XL_IN_W; x++) {
            for (int c = 0; c < XL_C; c++) {
                out->chw[c][y][x] = (float)lr->rgb[y][x][c] * (1.0f / 255.0f);
            }
        }
    }
}

uint64_t xl_postprocess(const xl_output_t *net, xl_hr_t *hr) {
    uint64_t acc = 0;
    for (int c = 0; c < XL_C; c++) {
        for (int y = 0; y < XL_OUT_H; y++) {
            for (int x = 0; x < XL_OUT_W; x++) {
                const uint8_t px = xl_pixel(net->chw[c][y][x]);
                hr->rgb[y][x][c] = px;
                acc += px;
            }
        }
    }
    return acc;
}
