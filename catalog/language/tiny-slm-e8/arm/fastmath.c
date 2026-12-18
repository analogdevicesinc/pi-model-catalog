/* Copyright © 2026 Analog Devices, Inc. */
/* exp: x = n ln2 + r with |r| <= ln2/2, degree-6 Taylor in r, then 2^n inserted as a float.
 * erf: Maclaurin series for |x| < 0.5, Abramowitz and Stegun 7.1.26 over slm_expf above that.
 * Compiled with strict FP on every target (the vector form depends on it). */
#include "fastmath.h"

#include <math.h>
#include <stdint.h>
#include <string.h>

#define EXP_LOG2E  1.44269504088896340736f
#define EXP_LN2_HI 0.693359375f
#define EXP_LN2_LO (-2.12194440e-4f)
#define EXP_X_MAX  88.72283f
#define EXP_X_MIN  (-103.97208f)
#define EXP_N_MAX  128

#define EXP_C6 1.3888889e-3f
#define EXP_C5 8.3333333e-3f
#define EXP_C4 4.1666667e-2f
#define EXP_C3 1.6666667e-1f
#define EXP_C2 5.0000000e-1f

static float pow2i(int n)
{
    if (n >= EXP_N_MAX)
        return INFINITY;
    if (n < -126)
        return 0.f;
    uint32_t bits = (uint32_t)(n + 127) << 23;
    float s;
    memcpy(&s, &bits, sizeof s);
    return s;
}

float slm_expf(float x)
{
    if (x != x)
        return x;
    if (x > EXP_X_MAX)
        return INFINITY;
    if (x < EXP_X_MIN)
        return 0.f;

    float fn = rintf(x * EXP_LOG2E);
    float r = (x - fn * EXP_LN2_HI) - fn * EXP_LN2_LO;

    float p = EXP_C6;
    p = p * r + EXP_C5;
    p = p * r + EXP_C4;
    p = p * r + EXP_C3;
    p = p * r + EXP_C2;
    p = p * r + 1.0f;
    p = p * r + 1.0f;
    return p * pow2i((int)fn);
}

#define ERF_SMALL  0.5f
#define ERF_2_SQPI 1.1283791670955126f

float slm_erff(float x)
{
    if (x != x)
        return x;
    float ax = fabsf(x);
    if (ax < ERF_SMALL) {
        float z = x * x;
        float s = 1.0f / 9360.0f;
        s = s * z - 1.0f / 1320.0f;
        s = s * z + 1.0f / 216.0f;
        s = s * z - 1.0f / 42.0f;
        s = s * z + 1.0f / 10.0f;
        s = s * z - 1.0f / 3.0f;
        s = s * z + 1.0f;
        return ERF_2_SQPI * (x * s);
    }
    float t = 1.f / (1.f + 0.3275911f * ax);
    float y = t * (0.254829592f
            + t * (-0.284496736f
            + t * (1.421413741f
            + t * (-1.453152027f
            + t * 1.061405429f))));
    float r = 1.f - y * slm_expf(-ax * ax);
    return x < 0.f ? -r : r;
}

#if (defined(__ARM_FEATURE_MVE) && (__ARM_FEATURE_MVE & 2)) || defined(E8_MVE_MODEL)
#include "kernels/kern_mve_shim.h"

#define EXP_VX_MIN (-110.0f)
#define EXP_VX_MAX 100.0f

/* Same operations in the same order as slm_expf. Inputs beyond the scalar thresholds are clamped to
 * values whose exponent saturates (zero below, infinity above) with a positive polynomial. */
void slm_expf_vec(const float *x, float *y, int n)
{
    const float32x4_t x_lo = vdupq_n_f32(EXP_VX_MIN);
    const float32x4_t x_hi = vdupq_n_f32(EXP_VX_MAX);
    const int32x4_t bias = vdupq_n_s32(127);
    const int32x4_t b_lo = vdupq_n_s32(0);
    const int32x4_t b_hi = vdupq_n_s32(255);
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        float32x4_t xv = vld1q_f32(x + i);
        xv = vpselq_f32(x_lo, xv, vcmpltq_f32(xv, x_lo));
        xv = vpselq_f32(x_hi, xv, vcmpgtq_f32(xv, x_hi));
        int32x4_t ni = vcvtnq_s32_f32(vmulq_n_f32(xv, EXP_LOG2E));
        float32x4_t fn = vcvtq_f32_s32(ni);
        float32x4_t r = vsubq_f32(vsubq_f32(xv, vmulq_n_f32(fn, EXP_LN2_HI)),
                                  vmulq_n_f32(fn, EXP_LN2_LO));
        float32x4_t p = vdupq_n_f32(EXP_C6);
        p = vaddq_f32(vmulq_f32(p, r), vdupq_n_f32(EXP_C5));
        p = vaddq_f32(vmulq_f32(p, r), vdupq_n_f32(EXP_C4));
        p = vaddq_f32(vmulq_f32(p, r), vdupq_n_f32(EXP_C3));
        p = vaddq_f32(vmulq_f32(p, r), vdupq_n_f32(EXP_C2));
        p = vaddq_f32(vmulq_f32(p, r), vdupq_n_f32(1.0f));
        p = vaddq_f32(vmulq_f32(p, r), vdupq_n_f32(1.0f));
        int32x4_t e = vminq_s32(vmaxq_s32(vaddq_s32(ni, bias), b_lo), b_hi);
        uint32x4_t bits = vshlq_n_u32(vreinterpretq_u32_s32(e), 23);
        vst1q_f32(y + i, vmulq_f32(p, vreinterpretq_f32_u32(bits)));
    }
    for (; i < n; i++)
        y[i] = slm_expf(x[i]);
}
#else
void slm_expf_vec(const float *x, float *y, int n)
{
    for (int i = 0; i < n; i++)
        y[i] = slm_expf(x[i]);
}
#endif
