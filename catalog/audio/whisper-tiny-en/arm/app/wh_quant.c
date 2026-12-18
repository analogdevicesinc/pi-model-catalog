/* wh_quant.c -- the M55 seam kernels. The arithmetic contract, step by step, is in wh_quant.h; this
 * file implements exactly that and nothing cleverer, because a numpy twin has to reproduce it to
 * the last bit and a host build compiles it unchanged.
 *
 * The scalar C is the reference. The Helium versions further down are checked against these
 * scalar twins, the same way the argmax is. The property that makes
 * that possible: LayerNorm's mean and variance come from exact integer sums, so a
 * vectorised loop that sums in a different order still produces bit-identical statistics.
 *
 * No floating-point contraction. `t + beta` after `(...) * gamma` is the textbook FMA candidate,
 * and both compilers this file meets fuse it by default: arm-none-eabi-gcc at gnu11 emits VFMA
 * (MEASURED on 14.2.1 -O2), and Apple clang contracts within a statement. A fused
 * multiply-add is a different rounding and the twin would disagree in the last bit, which after
 * quantisation is an occasional one-LSB difference -- exactly the kind of mismatch that sends a
 * bring-up chasing the NPU. The pragmas below turn it off for this translation unit whatever the
 * command line says, and the cproject also passes -ffp-contract=off.
 */
#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#elif defined(__GNUC__)
#pragma GCC optimize ("fp-contract=off")
#endif

#include <math.h>
#include <string.h>

#include "wh_quant.h"

/* Helium. Bit 1 of __ARM_FEATURE_MVE is the float extension, which is what these kernels need;
 * cortex-m55 -mfloat-abi=hard gives 3 (integer + float). Every MVE path below has the scalar
 * function next to it as its reference twin, exposed as wh_*_scalar() so both can be run over
 * the same bytes -- the same discipline wh_engine.c's argmax uses, and for the same reason: a fast
 * hand-written vector kernel that is subtly wrong produces entirely plausible numbers. */
#if defined(__ARM_FEATURE_MVE) && (__ARM_FEATURE_MVE & 2)
#include <arm_mve.h>
#define WH_Q_MVE 1
#else
#define WH_Q_MVE 0
#endif

/* dtype helpers */
uint32_t wh_q_esz(uint8_t dtype)
{
    switch (dtype) {
    case WH_DT_INT8:
    case WH_DT_UINT8: return 1u;
    case WH_DT_INT16: return 2u;
    case WH_DT_INT32: return 4u;
    default:          return 0u;
    }
}

static int dst_range(uint8_t dt, int32_t *lo, int32_t *hi)
{
    switch (dt) {
    case WH_DT_INT8:  *lo = -128;   *hi = 127;   return 1;
    case WH_DT_UINT8: *lo = 0;      *hi = 255;   return 1;
    case WH_DT_INT16: *lo = -32768; *hi = 32767; return 1;
    default:          return 0;
    }
}

int wh_q_dst_ok(uint8_t dtype, int32_t zp)
{
    int32_t lo, hi;
    if (!dst_range(dtype, &lo, &hi)) return 0;
    return zp >= lo && zp <= hi;
}

/* Source element as a signed integer. Only the three dtypes the seams carry. */
static inline int32_t load(const void *p, uint8_t dt, uint32_t i)
{
    switch (dt) {
    case WH_DT_INT8:  return ((const int8_t *)p)[i];
    case WH_DT_UINT8: return ((const uint8_t *)p)[i];
    default: {
        int16_t v;
        memcpy(&v, (const uint8_t *)p + 2u * i, 2);   /* no alignment assumption on the arena */
        return v;
    }
    }
}

static inline void store(void *p, uint8_t dt, uint32_t i, int32_t v)
{
    switch (dt) {
    case WH_DT_INT8:  ((int8_t *)p)[i]  = (int8_t)v;  break;
    case WH_DT_UINT8: ((uint8_t *)p)[i] = (uint8_t)v; break;
    default: {
        int16_t w = (int16_t)v;
        memcpy((uint8_t *)p + 2u * i, &w, 2);
        break;
    }
    }
}

/* Round half to even, for |y| < 2^24 -- bit-identical to lrintf() in the default rounding mode and
 * to np.rint. Not lrintf itself because arm-none-eabi-gcc 14.2.1 will not inline it for M-profile
 * (MEASURED: `b.w lrintf` even with -fno-math-errno), and a newlib call per element is the whole
 * cost of the LayerNorm. Exact: below 2^24 (float)i is exact and y - i is y's own fraction bits,
 * which subtraction cannot round. */
static inline int32_t rint_even(float y)
{
    int32_t i = (int32_t)y;                 /* truncation toward zero */
    float   f = y - (float)i;               /* exact, in (-1, 1)      */
    if (f > 0.5f)        i += 1;
    else if (f < -0.5f)  i -= 1;
    else if (f == 0.5f)  i += (i & 1);      /* tie: to the even neighbour */
    else if (f == -0.5f) i -= (i & 1);
    return i;
}

/* rint(y) + zp, clamped to [lo, hi]. y is pre-clamped to a range (|y| <= 2^16 + 2^16) that keeps
 * rint_even exact and cannot change the result: anything below lo - zp - 1 rounds below lo and
 * clamps to lo anyway. NaN cannot reach here from finite inputs (every divisor is a positive scale
 * or >= sqrt(1e-5)), but it is sent to zp rather than to an undefined conversion. */
static inline int32_t quant(float y, int32_t zp, int32_t lo, int32_t hi)
{
    float flo = (float)(lo - zp - 1), fhi = (float)(hi - zp + 1);
    if (!(y >= flo)) y = (y != y) ? 0.0f : flo;
    if (y > fhi) y = fhi;
    int32_t v = rint_even(y) + zp;
    if (v < lo) v = lo;
    if (v > hi) v = hi;
    return v;
}

/* requant */
int wh_requant_scalar(const void *src, uint8_t sdt, float ss, int32_t szp,
                      void *dst, uint8_t ddt, float ds, int32_t dzp, uint32_t n)
{
    int32_t lo, hi;
    if (!src || !dst) return WH_Q_E_ARG;
    if (n == 0) return WH_Q_OK;
    if (sdt != WH_DT_INT8 && sdt != WH_DT_UINT8 && sdt != WH_DT_INT16) return WH_Q_E_DTYPE;
    if (!dst_range(ddt, &lo, &hi)) return WH_Q_E_DTYPE;
    if (dzp < lo || dzp > hi) return WH_Q_E_ARG;
    if (!(ss > 0.0f) || !(ds > 0.0f)) return WH_Q_E_ARG;

    /* Identical grids: the formula is the identity on every representable input (the scale ratio
     * is exactly 1 and the zero points cancel), so a copy is not a shortcut, it is the answer. */
    if (sdt == ddt && szp == dzp && ss == ds) {
        if (src != dst) memmove(dst, src, (size_t)n * wh_q_esz(sdt));
        return WH_Q_OK;
    }
    if ((const void *)src == (const void *)dst) return WH_Q_E_ARG;   /* in-place re-grid: no */

    for (uint32_t i = 0; i < n; i++) {
        float x = (float)(load(src, sdt, i) - szp);
        float y = (x * ss) / ds;
        store(dst, ddt, i, quant(y, dzp, lo, hi));
    }
    return WH_Q_OK;
}

int wh_requant(const void *src, uint8_t sdt, float ss, int32_t szp,
               void *dst, uint8_t ddt, float ds, int32_t dzp, uint32_t n)
{
    return wh_requant_scalar(src, sdt, ss, szp, dst, ddt, ds, dzp, n);
}

/* LayerNorm */
int wh_layernorm_rows_scalar(const int16_t *src, float ss, const float *gamma, const float *beta,
                             uint32_t rows, uint32_t d, void *dst, uint8_t ddt, float ds,
                             int32_t dzp)
{
    int32_t lo, hi;
    if (!src || !gamma || !beta || !dst || d == 0) return WH_Q_E_ARG;
    if (!dst_range(ddt, &lo, &hi)) return WH_Q_E_DTYPE;
    if (dzp < lo || dzp > hi) return WH_Q_E_ARG;
    if (!(ss > 0.0f) || !(ds > 0.0f)) return WH_Q_E_ARG;

    const double ss2 = (double)ss * (double)ss;
    const double dd  = (double)d * (double)d;
    const float  rds = 1.0f / ds;
    const uint8_t *s8 = (const uint8_t *)src;

    for (uint32_t r = 0; r < rows; r++) {
        const uint8_t *row = s8 + (size_t)r * d * 2u;

        /* Exact statistics. |q| <= 32768 and d <= 2^16 keep S1 inside int64 trivially and S2
         * inside 2^46; N = d*S2 - S1^2 >= 0 by Cauchy-Schwarz and fits int64. */
        int64_t s1 = 0, s2 = 0;
        for (uint32_t i = 0; i < d; i++) {
            int16_t q;
            memcpy(&q, row + 2u * i, 2);
            s1 += q;
            s2 += (int64_t)q * q;
        }
        int64_t nn = (int64_t)d * s2 - s1 * s1;

        float mu  = (float)(((double)s1 * (double)ss) / (double)d);
        float var = (float)(((double)nn * ss2) / dd);
        float inv = 1.0f / sqrtf(var + 1e-5f);

        for (uint32_t i = 0; i < d; i++) {
            int16_t q;
            memcpy(&q, row + 2u * i, 2);
            float x = (float)q * ss;
            float t = ((x - mu) * inv) * gamma[i];
            float y = t + beta[i];
            float z = y * rds;
            store(dst, ddt, r * d + i, quant(z, dzp, lo, hi));
        }
    }
    return WH_Q_OK;
}

#if WH_Q_MVE
static int layernorm_rows_mve(const int16_t *src, float ss, const float *gamma, const float *beta,
                              uint32_t rows, uint32_t d, void *dst, uint8_t ddt, float ds,
                              int32_t dzp, int32_t lo, int32_t hi);
#endif

/* The public kernel: Helium where the build has it, the twin otherwise. The argument checks live
 * here so both paths refuse identically. */
int wh_layernorm_rows(const int16_t *src, float ss, const float *gamma, const float *beta,
                      uint32_t rows, uint32_t d, void *dst, uint8_t ddt, float ds, int32_t dzp)
{
#if WH_Q_MVE
    int32_t lo, hi;
    if (!src || !gamma || !beta || !dst || d == 0) return WH_Q_E_ARG;
    if (!dst_range(ddt, &lo, &hi)) return WH_Q_E_DTYPE;
    if (dzp < lo || dzp > hi) return WH_Q_E_ARG;
    if (!(ss > 0.0f) || !(ds > 0.0f)) return WH_Q_E_ARG;
    /* s1 accumulates in int32 in the vector path; above this width it could overflow where the
     * twin (int64) would not, so hand those rows to the twin rather than differ from it. */
    if (d > 65536u) return wh_layernorm_rows_scalar(src, ss, gamma, beta, rows, d, dst, ddt, ds, dzp);
    return layernorm_rows_mve(src, ss, gamma, beta, rows, d, dst, ddt, ds, dzp, lo, hi);
#else
    return wh_layernorm_rows_scalar(src, ss, gamma, beta, rows, d, dst, ddt, ds, dzp);
#endif
}

/* int4 token row */
void wh_unpack_int4_row_scalar(const uint8_t *packed, float rowscale, uint32_t n, int16_t *dst,
                               float ds)
{
    if (!packed || !dst || n == 0) return;
    for (uint32_t i = 0; i < n; i++) {
        uint8_t b = packed[i >> 1];
        int32_t v = (i & 1u) ? (b >> 4) : (b & 0x0F);
        if (v & 0x8) v -= 16;                        /* two's complement nibble */
        float y = ((float)v * rowscale) / ds;
        int16_t o = (int16_t)quant(y, 0, -32768, 32767);
        memcpy((uint8_t *)dst + 2u * i, &o, 2);
    }
}

/* The Helium paths. Each float operation is the same operation, in the same order, on the same
 * values as the scalar twin above, so equality is by construction and not by luck:
 *
 *  - the row sums are exact integer sums (vaddvaq_s16 into int32, vmlaldavaq_s16 into int64), so
 *    the lane order cannot matter -- that is the property the header's "exact int64 sums" contract
 *    was written to give, and it is why the statistics vectorise for free.
 *  - the per-element chain is vmul / vsub / vmul / vmul / vadd, never vfma: a fused multiply-add
 *    rounds once where the twin rounds twice and the results would differ in the last bit.
 *  - the last step is a multiply by the reciprocal, in both kernels, because that is the contract
 *    (wh_quant.h). A divide would have to be done per lane on the scalar FPU, because Helium has
 *    no vector float divide and every substitute rounds differently from it, and it cost 24.45 of
 *    the element loop's 38.91 cycles (MEASURED). The contract keeps the two kernels
 *    identical: one f32 reciprocal, then an IEEE multiply in every lane, which VMUL and the scalar
 *    FPU round the same way.
 *  - vcvtnq_s32_f32 is round-half-to-even (VCVTN), the same rule as rint_even(), and the value is
 *    pre-clamped to |z| <= 65537 exactly as the twin pre-clamps, so the two agree on every tie.
  */
#if WH_Q_MVE

/* quant() for four lanes: NaN -> 0, clamp in float, round half to even, add zp, clamp in int. */
static inline int32x4_t quant4(float32x4_t z, int32_t zp, int32_t lo, int32_t hi)
{
    float flo = (float)(lo - zp - 1), fhi = (float)(hi - zp + 1);
    z = vdupq_m_n_f32(z, 0.0f, vcmpneq_f32(z, z));      /* NaN -> 0, as the twin does */
    z = vmaxnmq_f32(z, vdupq_n_f32(flo));
    z = vminnmq_f32(z, vdupq_n_f32(fhi));
    int32x4_t v = vaddq_n_s32(vcvtnq_s32_f32(z), zp);
    v = vmaxq_s32(v, vdupq_n_s32(lo));
    return vminq_s32(v, vdupq_n_s32(hi));
}

static inline void store4(void *dst, uint8_t dt, uint32_t i, int32x4_t v, mve_pred16_t p)
{
    if (dt == WH_DT_INT16) vstrhq_p_s32((int16_t *)dst + i, v, p);
    else                   vstrbq_p_s32((int8_t  *)dst + i, v, p);   /* int8 and uint8 alike */
}

static int layernorm_rows_mve(const int16_t *src, float ss, const float *gamma, const float *beta,
                              uint32_t rows, uint32_t d, void *dst, uint8_t ddt, float ds,
                              int32_t dzp, int32_t lo, int32_t hi)
{
    const double ss2 = (double)ss * (double)ss;
    const double dd  = (double)d * (double)d;
    const float  rds = 1.0f / ds;           /* the twin's reciprocal, computed the same way */

    for (uint32_t r = 0; r < rows; r++) {
        const int16_t *row = src + (size_t)r * d;

        /* Exact integer statistics, eight elements at a time. int32 holds s1 because
         * d * 32768 <= 2^31 for every d this kernel is called with (guarded by the caller below);
         * s2 accumulates in int64 exactly as the twin does. */
        int32_t s1 = 0;
        int64_t s2 = 0;
        uint32_t i = 0;
        for (; i + 8u <= d; i += 8u) {
            int16x8_t v = vldrhq_s16(row + i);
            s1 = vaddvaq_s16(s1, v);
            s2 = vmlaldavaq_s16(s2, v, v);
        }
        for (; i < d; i++) { int16_t q = row[i]; s1 += q; s2 += (int64_t)q * q; }

        int64_t nn = (int64_t)d * s2 - (int64_t)s1 * (int64_t)s1;
        float mu  = (float)(((double)s1 * (double)ss) / (double)d);
        float var = (float)(((double)nn * ss2) / dd);
        float inv = 1.0f / sqrtf(var + 1e-5f);

        float32x4_t vss = vdupq_n_f32(ss), vmu = vdupq_n_f32(mu), vinv = vdupq_n_f32(inv);
        for (i = 0; i < d; i += 4u) {
            mve_pred16_t p = vctp32q(d - i);
            float32x4_t x = vcvtq_f32_s32(vldrhq_z_s32(row + i, p));
            x = vmulq_f32(x, vss);
            x = vsubq_f32(x, vmu);
            x = vmulq_f32(x, vinv);
            /* gamma/beta are loaded predicated. An unpredicated vld1q would read up to three
             * floats past the end of the parameter blob on a d that is not a multiple of 4 --
             * masked out of the result, but still a read past the object, and the encoder's LN
             * tables are exactly [4][512] fp32 with the next tensor behind them. d is 512 here,
             * so the tail never runs in this firmware; the kernel is generic and must not care. */
            x = vmulq_f32(x, vldrwq_z_f32(gamma + i, p));
            x = vaddq_f32(x, vldrwq_z_f32(beta + i, p));
            store4(dst, ddt, (uint32_t)(r * d + i), quant4(vmulq_n_f32(x, rds), dzp, lo, hi), p);
        }
    }
    return WH_Q_OK;
}
#endif /* WH_Q_MVE */

void wh_unpack_int4_row(const uint8_t *packed, float rowscale, uint32_t n, int16_t *dst, float ds)
{
    wh_unpack_int4_row_scalar(packed, rowscale, n, dst, ds);
}

/* im2col, byte movement only */
int wh_im2col3_rows(const int8_t *m, uint32_t T, uint32_t C, uint32_t r0, uint32_t nr,
                    int8_t pad, int8_t *dst)
{
    if (!m || !dst || T == 0 || C == 0) return WH_Q_E_ARG;
    if (r0 > T || nr > T - r0) return WH_Q_E_ARG;
    for (uint32_t k = 0; k < nr; k++) {
        uint32_t t = r0 + k;
        int8_t *o = dst + (size_t)k * 3u * C;
        if (t == 0) memset(o, pad, C);
        else        memcpy(o, m + (size_t)(t - 1u) * C, C);
        memcpy(o + C, m + (size_t)t * C, C);
        if (t + 1u >= T) memset(o + 2u * C, pad, C);
        else             memcpy(o + 2u * C, m + (size_t)(t + 1u) * C, C);
    }
    return WH_Q_OK;
}

int wh_im2col3s2_rows(const int8_t *h, uint32_t T, uint32_t C, uint32_t r0, uint32_t nr,
                      int8_t pad, int8_t *dst)
{
    if (!h || !dst || T == 0 || C == 0 || (T & 1u)) return WH_Q_E_ARG;
    uint32_t R = T / 2u;
    if (r0 > R || nr > R - r0) return WH_Q_E_ARG;
    for (uint32_t k = 0; k < nr; k++) {
        uint32_t r = r0 + k;
        int8_t *o = dst + (size_t)k * 3u * C;
        if (r == 0) memset(o, pad, C);
        else        memcpy(o, h + (size_t)(2u * r - 1u) * C, C);
        memcpy(o + C, h + (size_t)(2u * r) * C, 2u * C);   /* h[2r], h[2r+1]: one contiguous run */
    }
    return WH_Q_OK;
}

int wh_put_cols(uint8_t *dst, uint32_t rows, uint32_t dst_cols, uint32_t col0,
                const uint8_t *src, uint32_t src_cols, uint32_t cell)
{
    if (!dst || !src || cell == 0) return WH_Q_E_ARG;
    if (col0 > dst_cols || src_cols > dst_cols - col0) return WH_Q_E_ARG;
    size_t n = (size_t)src_cols * cell;
    for (uint32_t i = 0; i < rows; i++)
        memcpy(dst + ((size_t)i * dst_cols + col0) * cell, src + (size_t)i * src_cols * cell, n);
    return WH_Q_OK;
}
