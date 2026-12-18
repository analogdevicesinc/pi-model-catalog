/* Copyright © 2026 Analog Devices, Inc. */
/* quantize_act on Helium, element-identical to llm.h: true divides, VCVTN (ties to even, as
 * lrintf), symmetric clamp to +-127. The max reduction is exact in any order. */
#include "kern.h"

#ifndef E8_LLM_SCALAR_ONLY

#include "kern_mve_shim.h"

void e8_mve_quantize_act(const float *x, int n, int8_t *xq, float *x_scale)
{
    float xmax = 1e-8f;
    int j = 0;
    for (; j + 4 <= n; j += 4)
        xmax = vmaxnmavq_f32(xmax, vld1q_f32(x + j));
    if (j < n) {
        mve_pred16_t p = vctp32q((uint32_t)(n - j));
        xmax = vmaxnmavq_p_f32(xmax, vldrwq_z_f32(x + j, p), p);
    }

    const float inv = 127.f / xmax;

    const int32x4_t qlo = vdupq_n_s32(-127);
    const int32x4_t qhi = vdupq_n_s32(127);
    j = 0;
    for (; j + 4 <= n; j += 4) {
        int32x4_t q = vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(x + j), inv));
        q = vminq_s32(vmaxq_s32(q, qlo), qhi);
        vstrbq_s32(xq + j, q);
    }
    if (j < n) {
        mve_pred16_t p = vctp32q((uint32_t)(n - j));
        int32x4_t q = vcvtnq_s32_f32(vmulq_n_f32(vldrwq_z_f32(x + j, p), inv));
        q = vminq_s32(vmaxq_s32(q, qlo), qhi);
        vstrbq_p_s32(xq + j, q, p);
    }

    *x_scale = xmax / 127.f;
}

#endif
