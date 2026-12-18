/* Copyright © 2026 Analog Devices, Inc. */
/* int4 weights times int8 activations. The activations are split into even and odd columns once
 * per matvec, so each packed weight byte pairs with xe[b] (low nibble) and xo[b] (high nibble), and
 * the -8 offset is folded out as 8 * sumx. */
#include "kern.h"

#ifndef E8_LLM_SCALAR_ONLY

#include "kern_mve_shim.h"

/* For odd cols the unused high nibble of the last byte is zero in the image; xo is zeroed to
 * match. */
int32_t e8_mve_prep_act(const int8_t *xq, int cols, int8_t *xe, int8_t *xo)
{
    int32_t sumx = 0;
    int i = 0;
    for (; i + 32 <= cols; i += 32) {
        int8x16x2_t d = vld2q_s8(xq + i);
        vstrbq_s8(xe + (i >> 1), d.val[0]);
        vstrbq_s8(xo + (i >> 1), d.val[1]);
        sumx = vaddvaq_s8(sumx, d.val[0]);
        sumx = vaddvaq_s8(sumx, d.val[1]);
    }
    for (; i < cols; i++) {
        ((i & 1) ? xo : xe)[i >> 1] = xq[i];
        sumx += xq[i];
    }
    if (cols & 1) xo[cols >> 1] = 0;
    return sumx;
}

int32_t e8_mve_dot_q4_i8(const uint8_t *row, int row_bytes,
                         const int8_t *xe, const int8_t *xo, int32_t sumx)
{
    const uint8x16_t nib = vdupq_n_u8(0x0Fu);
    int32_t acc = 0;
    int b = 0;

    for (; b + 16 <= row_bytes; b += 16) {
        uint8x16_t p  = vld1q_u8(row + b);
        int8x16_t  lo = vreinterpretq_s8_u8(vandq_u8(p, nib));
        int8x16_t  hi = vreinterpretq_s8_u8(vshrq_n_u8(p, 4));
        acc = vmladavaq_s8(acc, lo, vld1q_s8(xe + b));
        acc = vmladavaq_s8(acc, hi, vld1q_s8(xo + b));
    }
    if (b < row_bytes) {
        mve_pred16_t q = vctp8q((uint32_t)(row_bytes - b));
        uint8x16_t p  = vldrbq_z_u8(row + b, q);
        int8x16_t  lo = vreinterpretq_s8_u8(vandq_u8(p, nib));
        int8x16_t  hi = vreinterpretq_s8_u8(vshrq_n_u8(p, 4));
        acc = vmladavaq_p_s8(acc, lo, vldrbq_z_s8(xe + b, q), q);
        acc = vmladavaq_p_s8(acc, hi, vldrbq_z_s8(xo + b, q), q);
    }
    return acc - 8 * sumx;
}

/* Single-group tensors only. fscale is NULL (convert the fp16 scale per row) or a precomputed
 * fp32 table; half2float is exact, so both give the same bits. The `0.f +` keeps +0.0 for a zero
 * dot with a negative scale, as llm.h's accumulator does. */
void e8_mve_matvec_q4_range(const QT *t, const e8_kern_act *a, const float *fscale,
                            float *y, int row_begin, int row_end)
{
    const int row_bytes = t->row_bytes;
    const uint8_t *codes = t->codes;
    const uint16_t *sc = t->scales;
    const int32_t sumx = a->sumx;
    const float x_scale = a->x_scale;

    for (int r = row_begin; r < row_end; r++) {
        int32_t g = e8_mve_dot_q4_i8(codes + (size_t)r * row_bytes, row_bytes,
                                     a->xe, a->xo, sumx);
        float s = fscale ? fscale[r] : half2float(sc[r]);
        y[r] = (0.f + (float)g * s) * x_scale;
    }
}

#endif
