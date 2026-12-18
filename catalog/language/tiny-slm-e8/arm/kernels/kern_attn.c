/* Copyright © 2026 Analog Devices, Inc. */
/* Row kernels for forward_e8.c: one K or V row of H * Dh floats serves every head. Built with the
 * build-type (fast-math) flags; the summation order differs from llm.h and is covered by the
 * forward's tolerance check, not by the bit-exact self-test. */
#include "kern.h"

#ifndef E8_LLM_SCALAR_ONLY

#include "kern_mve_shim.h"

#define HSUM4(a) (vgetq_lane_f32((a), 0) + vgetq_lane_f32((a), 1) + \
                  vgetq_lane_f32((a), 2) + vgetq_lane_f32((a), 3))

void e8_mve_qk_row(const float *q, const float *krow, float *scores_h, int H, int Dh)
{
    const int vec = Dh & ~3;
    for (int h = 0; h < H; h++) {
        const float *qh = q + h * Dh, *kh = krow + h * Dh;
        float32x4_t acc = vdupq_n_f32(0.f);
        int i = 0;
        for (; i < vec; i += 4)
            acc = vaddq_f32(acc, vmulq_f32(vld1q_f32(qh + i), vld1q_f32(kh + i)));
        float dot = HSUM4(acc);
        for (; i < Dh; i++)
            dot += qh[i] * kh[i];
        scores_h[h] = dot;
    }
}

void e8_mve_av_row(const float *w_h, const float *vrow, float *acc, int H, int Dh)
{
    const int vec = Dh & ~3;
    for (int h = 0; h < H; h++) {
        const float w = w_h[h];
        const float *vh = vrow + h * Dh;
        float *ah = acc + h * Dh;
        int i = 0;
        for (; i < vec; i += 4)
            vst1q_f32(ah + i, vaddq_f32(vld1q_f32(ah + i), vmulq_n_f32(vld1q_f32(vh + i), w)));
        for (; i < Dh; i++)
            ah[i] += w * vh[i];
    }
}

#else

void e8_mve_qk_row(const float *q, const float *krow, float *scores_h, int H, int Dh)
{
    for (int h = 0; h < H; h++) {
        const float *qh = q + h * Dh, *kh = krow + h * Dh;
        float dot = 0.f;
        for (int i = 0; i < Dh; i++)
            dot += qh[i] * kh[i];
        scores_h[h] = dot;
    }
}

void e8_mve_av_row(const float *w_h, const float *vrow, float *acc, int H, int Dh)
{
    for (int h = 0; h < H; h++) {
        const float *vh = vrow + h * Dh;
        float *ah = acc + h * Dh;
        for (int i = 0; i < Dh; i++)
            ah[i] += w_h[h] * vh[i];
    }
}

#endif
