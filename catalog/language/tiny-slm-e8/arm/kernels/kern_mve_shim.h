/* Copyright © 2026 Analog Devices, Inc. */
/* Single include point for Helium intrinsics. With E8_MVE_MODEL defined it is instead a portable
 * scalar model of the intrinsics these kernels use, so the shipped kernel source runs on a host.
 * Predicates are modelled as one bit per lane, which is sound because every predicate here is
 * produced and consumed at one element width. Requires the host to round to nearest. */
#ifndef E8_KERN_MVE_SHIM_H
#define E8_KERN_MVE_SHIM_H

#ifndef E8_MVE_MODEL
#include <arm_mve.h>

#else
#include <stdint.h>
#include <string.h>
#include <math.h>

typedef uint16_t mve_pred16_t;

typedef struct { int8_t   v[16]; } int8x16_t;
typedef struct { uint8_t  v[16]; } uint8x16_t;
typedef struct { int32_t  v[4];  } int32x4_t;
typedef struct { uint32_t v[4];  } uint32x4_t;
typedef struct { float    v[4];  } float32x4_t;
typedef struct { int8x16_t   val[2]; } int8x16x2_t;

#define E8_SHIM static inline

/* lane predicates */
E8_SHIM mve_pred16_t vctp8q(uint32_t n)
{
    if (n >= 16u) return 0xFFFFu;
    return (mve_pred16_t)((1u << n) - 1u);
}
E8_SHIM mve_pred16_t vctp32q(uint32_t n)
{
    if (n >= 4u) return 0xFu;
    return (mve_pred16_t)((1u << n) - 1u);
}
#define E8_SHIM_ACTIVE(p, i) (((p) >> (i)) & 1u)

/* loads */
E8_SHIM int8x16_t vld1q_s8(const int8_t *p)
{
    int8x16_t r; memcpy(r.v, p, 16); return r;
}
E8_SHIM uint8x16_t vld1q_u8(const uint8_t *p)
{
    uint8x16_t r; memcpy(r.v, p, 16); return r;
}
E8_SHIM float32x4_t vld1q_f32(const float *p)
{
    float32x4_t r; memcpy(r.v, p, 16); return r;
}

/* _z loads zero the inactive lanes; the accumulating kernels rely on that. */
E8_SHIM uint8x16_t vldrbq_z_u8(const uint8_t *p, mve_pred16_t q)
{
    uint8x16_t r;
    for (int i = 0; i < 16; i++) r.v[i] = E8_SHIM_ACTIVE(q, i) ? p[i] : 0u;
    return r;
}
E8_SHIM int8x16_t vldrbq_z_s8(const int8_t *p, mve_pred16_t q)
{
    int8x16_t r;
    for (int i = 0; i < 16; i++) r.v[i] = E8_SHIM_ACTIVE(q, i) ? p[i] : 0;
    return r;
}
E8_SHIM float32x4_t vldrwq_z_f32(const float *p, mve_pred16_t q)
{
    float32x4_t r;
    for (int i = 0; i < 4; i++) r.v[i] = E8_SHIM_ACTIVE(q, i) ? p[i] : 0.f;
    return r;
}
/* de-interleaving load: val[0] gets even source indices, val[1] odd */
E8_SHIM int8x16x2_t vld2q_s8(const int8_t *p)
{
    int8x16x2_t r;
    for (int i = 0; i < 16; i++) { r.val[0].v[i] = p[2 * i]; r.val[1].v[i] = p[2 * i + 1]; }
    return r;
}

/* stores */
E8_SHIM void vst1q_f32(float *p, float32x4_t a) { memcpy(p, a.v, 16); }
E8_SHIM void vstrbq_s8(int8_t *p, int8x16_t a) { memcpy(p, a.v, 16); }
/* narrowing store: 4 int32 lanes truncated to 4 bytes */
E8_SHIM void vstrbq_s32(int8_t *p, int32x4_t a)
{
    for (int i = 0; i < 4; i++) p[i] = (int8_t)(a.v[i] & 0xFF);
}
E8_SHIM void vstrbq_p_s32(int8_t *p, int32x4_t a, mve_pred16_t q)
{
    for (int i = 0; i < 4; i++) if (E8_SHIM_ACTIVE(q, i)) p[i] = (int8_t)(a.v[i] & 0xFF);
}

/* splats and reinterprets */
E8_SHIM uint8x16_t vdupq_n_u8(uint8_t x)
{
    uint8x16_t r; for (int i = 0; i < 16; i++) r.v[i] = x; return r;
}
E8_SHIM int8x16_t vdupq_n_s8(int8_t x)
{
    int8x16_t r; for (int i = 0; i < 16; i++) r.v[i] = x; return r;
}
E8_SHIM int32x4_t vdupq_n_s32(int32_t x)
{
    int32x4_t r; for (int i = 0; i < 4; i++) r.v[i] = x; return r;
}
E8_SHIM float32x4_t vdupq_n_f32(float x)
{
    float32x4_t r; for (int i = 0; i < 4; i++) r.v[i] = x; return r;
}
E8_SHIM int8x16_t vreinterpretq_s8_u8(uint8x16_t a)
{
    int8x16_t r; memcpy(r.v, a.v, 16); return r;
}

/* integer element ops */
E8_SHIM uint8x16_t vandq_u8(uint8x16_t a, uint8x16_t b)
{
    uint8x16_t r; for (int i = 0; i < 16; i++) r.v[i] = (uint8_t)(a.v[i] & b.v[i]); return r;
}
#define vshrq_n_u8(a, n)  e8_shim_vshrq_n_u8((a), (n))
E8_SHIM uint8x16_t e8_shim_vshrq_n_u8(uint8x16_t a, int n)
{
    uint8x16_t r; for (int i = 0; i < 16; i++) r.v[i] = (uint8_t)(a.v[i] >> n); return r;
}
E8_SHIM int32x4_t vminq_s32(int32x4_t a, int32x4_t b)
{
    int32x4_t r; for (int i = 0; i < 4; i++) r.v[i] = a.v[i] < b.v[i] ? a.v[i] : b.v[i]; return r;
}
E8_SHIM int32x4_t vmaxq_s32(int32x4_t a, int32x4_t b)
{
    int32x4_t r; for (int i = 0; i < 4; i++) r.v[i] = a.v[i] > b.v[i] ? a.v[i] : b.v[i]; return r;
}
E8_SHIM int8x16_t vmaxq_s8(int8x16_t a, int8x16_t b)
{
    int8x16_t r; for (int i = 0; i < 16; i++) r.v[i] = a.v[i] > b.v[i] ? a.v[i] : b.v[i]; return r;
}
/* VMAXV: a = max(a, lanes) */
E8_SHIM int8_t vmaxvq_s8(int8_t a, int8x16_t b)
{
    for (int i = 0; i < 16; i++) if (b.v[i] > a) a = b.v[i];
    return a;
}
E8_SHIM mve_pred16_t vcmpgeq_s8(int8x16_t a, int8x16_t b)
{
    mve_pred16_t p = 0;
    for (int i = 0; i < 16; i++) if (a.v[i] >= b.v[i]) p |= (mve_pred16_t)(1u << i);
    return p;
}

/* integer accumulate into a 32-bit register (exact, no saturation) */
E8_SHIM int32_t vmladavaq_s8(int32_t acc, int8x16_t a, int8x16_t b)
{
    for (int i = 0; i < 16; i++) acc += (int32_t)a.v[i] * (int32_t)b.v[i];
    return acc;
}
E8_SHIM int32_t vmladavaq_p_s8(int32_t acc, int8x16_t a, int8x16_t b, mve_pred16_t q)
{
    for (int i = 0; i < 16; i++)
        if (E8_SHIM_ACTIVE(q, i)) acc += (int32_t)a.v[i] * (int32_t)b.v[i];
    return acc;
}
E8_SHIM int32_t vaddvaq_s8(int32_t acc, int8x16_t a)
{
    for (int i = 0; i < 16; i++) acc += (int32_t)a.v[i];
    return acc;
}
E8_SHIM uint32_t vaddvaq_p_u8(uint32_t acc, uint8x16_t a, mve_pred16_t q)
{
    for (int i = 0; i < 16; i++)
        if (E8_SHIM_ACTIVE(q, i)) acc += a.v[i];
    return acc;
}

/* float element ops */
E8_SHIM float32x4_t vaddq_f32(float32x4_t a, float32x4_t b)
{
    float32x4_t r; for (int i = 0; i < 4; i++) r.v[i] = a.v[i] + b.v[i]; return r;
}
E8_SHIM float32x4_t vmulq_f32(float32x4_t a, float32x4_t b)
{
    float32x4_t r; for (int i = 0; i < 4; i++) r.v[i] = a.v[i] * b.v[i]; return r;
}
E8_SHIM float32x4_t vmulq_n_f32(float32x4_t a, float b)
{
    float32x4_t r; for (int i = 0; i < 4; i++) r.v[i] = a.v[i] * b; return r;
}
/* VMAXNMAV: a = FPMaxNum(a, |lane|) across the lanes; a itself is not made absolute. */
E8_SHIM float vmaxnmavq_f32(float a, float32x4_t b)
{
    for (int i = 0; i < 4; i++) a = fmaxf(a, fabsf(b.v[i]));
    return a;
}
E8_SHIM float vmaxnmavq_p_f32(float a, float32x4_t b, mve_pred16_t q)
{
    for (int i = 0; i < 4; i++) if (E8_SHIM_ACTIVE(q, i)) a = fmaxf(a, fabsf(b.v[i]));
    return a;
}

/* VCVTN.S32.F32: round to nearest, ties to even, saturating, NaN to 0. */
E8_SHIM int32x4_t vcvtnq_s32_f32(float32x4_t a)
{
    int32x4_t r;
    for (int i = 0; i < 4; i++) {
        float v = a.v[i];
        if (isnan(v))               { r.v[i] = 0; continue; }
        float n = rintf(v);         /* honours FE_TONEAREST == ties-to-even */
        if (n >= 2147483648.0f)     { r.v[i] = INT32_MAX; continue; }
        if (n <= -2147483648.0f)    { r.v[i] = INT32_MIN; continue; }
        r.v[i] = (int32_t)n;
    }
    return r;
}
E8_SHIM float32x4_t vcvtq_f32_s32(int32x4_t a)
{
    float32x4_t r; for (int i = 0; i < 4; i++) r.v[i] = (float)a.v[i]; return r;
}

#define vgetq_lane_f32(a, i) ((a).v[(i)])

/* additions for the attention kernels and the vector expf */
E8_SHIM float32x4_t vsubq_f32(float32x4_t a, float32x4_t b)
{
    float32x4_t r; for (int i = 0; i < 4; i++) r.v[i] = a.v[i] - b.v[i]; return r;
}
E8_SHIM int32x4_t vaddq_s32(int32x4_t a, int32x4_t b)
{
    int32x4_t r; for (int i = 0; i < 4; i++) r.v[i] = a.v[i] + b.v[i]; return r;
}
#define vshlq_n_u32(a, n) e8_shim_vshlq_n_u32((a), (n))
E8_SHIM uint32x4_t e8_shim_vshlq_n_u32(uint32x4_t a, int n)
{
    uint32x4_t r; for (int i = 0; i < 4; i++) r.v[i] = a.v[i] << n; return r;
}
E8_SHIM uint32x4_t vreinterpretq_u32_s32(int32x4_t a)
{
    uint32x4_t r; memcpy(r.v, a.v, 16); return r;
}
E8_SHIM float32x4_t vreinterpretq_f32_u32(uint32x4_t a)
{
    float32x4_t r; memcpy(r.v, a.v, 16); return r;
}
E8_SHIM mve_pred16_t vcmpltq_f32(float32x4_t a, float32x4_t b)
{
    mve_pred16_t p = 0;
    for (int i = 0; i < 4; i++) if (a.v[i] < b.v[i]) p |= (mve_pred16_t)(1u << i);
    return p;
}
E8_SHIM mve_pred16_t vcmpgtq_f32(float32x4_t a, float32x4_t b)
{
    mve_pred16_t p = 0;
    for (int i = 0; i < 4; i++) if (a.v[i] > b.v[i]) p |= (mve_pred16_t)(1u << i);
    return p;
}
E8_SHIM float32x4_t vpselq_f32(float32x4_t a, float32x4_t b, mve_pred16_t q)
{
    float32x4_t r;
    for (int i = 0; i < 4; i++) r.v[i] = E8_SHIM_ACTIVE(q, i) ? a.v[i] : b.v[i];
    return r;
}

#endif /* E8_MVE_MODEL */
#endif /* E8_KERN_MVE_SHIM_H */
