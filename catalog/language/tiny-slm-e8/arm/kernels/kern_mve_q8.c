/* Copyright © 2026 Analog Devices, Inc. */
/* int8-staged weights (t->w8, t->scale8) times int8 activations. The widths this model uses
 * (96, 128, and 66 = 64 + 2) keep the activation chunks in registers for the whole call and
 * accumulate two rows side by side; other widths take the plain chunked loop. */
#include "kern.h"

#ifndef E8_LLM_SCALAR_ONLY

#include "kern_mve_shim.h"

static void i8_rows_generic(const QT *t, const e8_kern_act *a, float *y, int row_begin,
                            int row_end)
{
    const int cols = t->cols;
    const int8_t *xq = a->xq;
    const float x_scale = a->x_scale;

    for (int r = row_begin; r < row_end; r++) {
        const int8_t *w = t->w8 + (size_t)r * cols;
        int32_t acc = 0;
        int j = 0;
        for (; j + 16 <= cols; j += 16)
            acc = vmladavaq_s8(acc, vld1q_s8(w + j), vld1q_s8(xq + j));
        if (j < cols) {
            mve_pred16_t q = vctp8q((uint32_t)(cols - j));
            acc = vmladavaq_p_s8(acc, vldrbq_z_s8(w + j, q), vldrbq_z_s8(xq + j, q), q);
        }
        y[r] = (0.f + (float)acc * t->scale8[r]) * x_scale;
    }
}

/* One pair of rows at 16 * k: w points at the first row, the second starts cols bytes later. */
#define I8_PAIR(k, xk)                                                          \
    do {                                                                        \
        acc0 = vmladavaq_s8(acc0, vld1q_s8(w + 16 * (k)), (xk));                \
        acc1 = vmladavaq_s8(acc1, vld1q_s8(w + cols + 16 * (k)), (xk));         \
    } while (0)

#define I8_EMIT()                                                               \
    do {                                                                        \
        y[r] = (0.f + (float)acc0 * sc[r]) * x_scale;                           \
        y[r + 1] = (0.f + (float)acc1 * sc[r + 1]) * x_scale;                   \
    } while (0)

static void i8_rows_96(const QT *t, const e8_kern_act *a, float *y, int r, int row_end)
{
    const int cols = 96;
    const int8_t *xq = a->xq;
    const float *sc = t->scale8;
    const float x_scale = a->x_scale;
    const int8x16_t x0 = vld1q_s8(xq), x1 = vld1q_s8(xq + 16), x2 = vld1q_s8(xq + 32);
    const int8x16_t x3 = vld1q_s8(xq + 48), x4 = vld1q_s8(xq + 64), x5 = vld1q_s8(xq + 80);
    const int8_t *w = t->w8 + (size_t)r * cols;

    for (; r + 2 <= row_end; r += 2, w += 2 * cols) {
        int32_t acc0 = 0, acc1 = 0;
        I8_PAIR(0, x0); I8_PAIR(1, x1); I8_PAIR(2, x2);
        I8_PAIR(3, x3); I8_PAIR(4, x4); I8_PAIR(5, x5);
        I8_EMIT();
    }
    if (r < row_end)
        i8_rows_generic(t, a, y, r, row_end);
}

static void i8_rows_128(const QT *t, const e8_kern_act *a, float *y, int r, int row_end)
{
    const int cols = 128;
    const int8_t *xq = a->xq;
    const float *sc = t->scale8;
    const float x_scale = a->x_scale;
    const int8x16_t x0 = vld1q_s8(xq), x1 = vld1q_s8(xq + 16), x2 = vld1q_s8(xq + 32);
    const int8x16_t x3 = vld1q_s8(xq + 48), x4 = vld1q_s8(xq + 64), x5 = vld1q_s8(xq + 80);
    const int8x16_t x6 = vld1q_s8(xq + 96), x7 = vld1q_s8(xq + 112);
    const int8_t *w = t->w8 + (size_t)r * cols;

    for (; r + 2 <= row_end; r += 2, w += 2 * cols) {
        int32_t acc0 = 0, acc1 = 0;
        I8_PAIR(0, x0); I8_PAIR(1, x1); I8_PAIR(2, x2); I8_PAIR(3, x3);
        I8_PAIR(4, x4); I8_PAIR(5, x5); I8_PAIR(6, x6); I8_PAIR(7, x7);
        I8_EMIT();
    }
    if (r < row_end)
        i8_rows_generic(t, a, y, r, row_end);
}

static void i8_rows_66(const QT *t, const e8_kern_act *a, float *y, int r, int row_end)
{
    const int cols = 66;
    const int8_t *xq = a->xq;
    const float *sc = t->scale8;
    const float x_scale = a->x_scale;
    const int8x16_t x0 = vld1q_s8(xq), x1 = vld1q_s8(xq + 16);
    const int8x16_t x2 = vld1q_s8(xq + 32), x3 = vld1q_s8(xq + 48);
    const int32_t q64 = xq[64], q65 = xq[65];
    const int8_t *w = t->w8 + (size_t)r * cols;

    for (; r + 2 <= row_end; r += 2, w += 2 * cols) {
        int32_t acc0 = w[64] * q64 + w[65] * q65;
        int32_t acc1 = w[cols + 64] * q64 + w[cols + 65] * q65;
        I8_PAIR(0, x0); I8_PAIR(1, x1); I8_PAIR(2, x2); I8_PAIR(3, x3);
        I8_EMIT();
    }
    if (r < row_end)
        i8_rows_generic(t, a, y, r, row_end);
}

void e8_mve_matvec_i8_range(const QT *t, const e8_kern_act *a, float *y, int row_begin,
                            int row_end)
{
    switch (t->cols) {
    case 96:  i8_rows_96(t, a, y, row_begin, row_end); break;
    case 128: i8_rows_128(t, a, y, row_begin, row_end); break;
    case 66:  i8_rows_66(t, a, y, row_begin, row_end); break;
    default:  i8_rows_generic(t, a, y, row_begin, row_end); break;
    }
}

#endif
