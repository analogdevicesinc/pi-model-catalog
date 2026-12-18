/* See wh_tk.h. */
#include <math.h>
#include <string.h>

#include "wh_tk.h"

#define LN_EPS 1e-5f

#if defined(__ARM_FEATURE_MVE)
#include <arm_mve.h>
#endif

void wh_tk_store8(const int16_t *x, float s, uint32_t rows, uint32_t d, uint32_t dh,
                  int8_t *codes, float *scales)
{
    const uint32_t heads = d / dh;
    for (uint32_t r = 0; r < rows; r++) {
        for (uint32_t h = 0; h < heads; h++) {
            const int16_t *p = x + (size_t)r * d + h * dh;
            int8_t *c = codes + (size_t)r * d + h * dh;
            int32_t m = 0;
#if defined(__ARM_FEATURE_MVE)
            if ((dh & 7u) == 0) {
                uint16_t mm = 0;
                for (uint32_t j = 0; j < dh; j += 8) mm = vmaxavq_s16(mm, vldrhq_s16(p + j));
                m = mm;
            } else
#endif
            for (uint32_t j = 0; j < dh; j++) {
                int32_t a = p[j] < 0 ? -p[j] : p[j];
                if (a > m) m = a;
            }
            if (m == 0) {
                memset(c, 0, dh);
                scales[r * heads + h] = 0.0f;
                continue;
            }
            const float inv = 127.0f / (float)m;
#if defined(__ARM_FEATURE_MVE)
            if ((dh & 3u) == 0) {
                for (uint32_t j = 0; j < dh; j += 4)
                    vstrbq_s32(c + j, vcvtnq_s32_f32(vmulq_n_f32(vcvtq_f32_s32(vldrhq_s32(p + j)), inv)));
            } else
#endif
            for (uint32_t j = 0; j < dh; j++) c[j] = (int8_t)rintf((float)p[j] * inv);
            scales[r * heads + h] = (float)m * s / 127.0f;
        }
    }
}

void wh_tk_store8_f32(const float *x, uint32_t d, uint32_t dh, int8_t *codes, float *scales)
{
    const uint32_t heads = d / dh;
    for (uint32_t h = 0; h < heads; h++) {
        const float *p = x + h * dh;
        float m = 0.0f;
        for (uint32_t j = 0; j < dh; j++) {
            float a = fabsf(p[j]);
            if (a > m) m = a;
        }
        if (m == 0.0f) {
            memset(codes + h * dh, 0, dh);
            scales[h] = 0.0f;
            continue;
        }
        const float inv = 127.0f / m;
        for (uint32_t j = 0; j < dh; j++) codes[h * dh + j] = (int8_t)rintf(p[j] * inv);
        scales[h] = m / 127.0f;
    }
}

void wh_tk_ln(const float *x, const float *gamma, const float *beta, float *out, uint32_t n)
{
    float mean = 0.0f;
    for (uint32_t i = 0; i < n; i++) mean += x[i];
    mean /= (float)n;
    float var = 0.0f;
    for (uint32_t i = 0; i < n; i++) {
        float c = x[i] - mean;
        var += c * c;
    }
    var /= (float)n;
    const float inv = 1.0f / sqrtf(var + LN_EPS);
    for (uint32_t i = 0; i < n; i++) out[i] = (x[i] - mean) * inv * gamma[i] + beta[i];
}

void wh_tk_q16(const float *x, float s, int16_t *out, uint32_t n)
{
    for (uint32_t i = 0; i < n; i++) {
        float v = rintf(x[i] / s);
        if (v > 32767.0f) v = 32767.0f;
        if (v < -32767.0f) v = -32767.0f;
        out[i] = (int16_t)v;
    }
}

void wh_tk_deq16(const int16_t *x, float s, float *out, uint32_t n)
{
    for (uint32_t i = 0; i < n; i++) out[i] = (float)x[i] * s;
}

void wh_tk_acc16(float *acc, const int16_t *x, float s, uint32_t n)
{
    for (uint32_t i = 0; i < n; i++) acc[i] += (float)x[i] * s;
}

/* The query, per head, as int16 codes with one scale (max |q| / 32767): the score is then an
 * integer dot with the int8 keys, exact, times the two scales. */
static void q16_heads(const float *q, uint32_t heads, uint32_t dh, int16_t *q16, float *qs)
{
    for (uint32_t h = 0; h < heads; h++) {
        float m = 0.0f;
        for (uint32_t j = 0; j < dh; j++) {
            float a = fabsf(q[h * dh + j]);
            if (a > m) m = a;
        }
        qs[h] = m / 32767.0f;
        const float inv = m > 0.0f ? 32767.0f / m : 0.0f;
        for (uint32_t j = 0; j < dh; j++) q16[h * dh + j] = (int16_t)rintf(q[h * dh + j] * inv);
    }
}


/* The value weights of one head, p[t] * vs[t][h], as int16 codes with one scale; zero past rows. */
static float w16_head(const float *p, const float *vs, uint32_t rows, uint32_t S8, uint32_t heads,
                      uint32_t h, int16_t *w16)
{
    float m = 0.0f;
    for (uint32_t t = 0; t < rows; t++) {
        float a = fabsf(p[t] * vs[t * heads + h]);
        if (a > m) m = a;
    }
    const float ws = m / 32767.0f, inv = m > 0.0f ? 32767.0f / m : 0.0f;
    for (uint32_t t = 0; t < rows; t++) w16[t] = (int16_t)rintf(p[t] * vs[t * heads + h] * inv);
    for (uint32_t t = rows; t < S8; t++) w16[t] = 0;
    return ws;
}

#if defined(__ARM_FEATURE_MVE)

/* exp(x) for x <= 0, moonshine-streaming-tiny's kernel: x = n ln2 + r, a degree-6 polynomial for
 * e^r (relative error under 3e-7), 2^n built in the exponent field; 0 below -87. */
static inline float32x4_t exp_neg_f32(float32x4_t x)
{
    const float32x4_t lo = vdupq_n_f32(-87.0f);
    const mve_pred16_t under = vcmpltq_f32(x, lo);
    x = vmaxnmq_f32(x, lo);
    const float32x4_t n = vrndnq_f32(vmulq_n_f32(x, 1.44269504089f));
    float32x4_t r = vfmaq_n_f32(x, n, -0.693145751953125f);
    r = vfmaq_n_f32(r, n, -1.428606765330187e-06f);
    float32x4_t p = vdupq_n_f32(1.0f / 720.0f);
    p = vfmaq_f32(vdupq_n_f32(1.0f / 120.0f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f / 24.0f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f / 6.0f), p, r);
    p = vfmaq_f32(vdupq_n_f32(0.5f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f), p, r);
    const int32x4_t e = vshlq_n_s32(vaddq_n_s32(vcvtq_s32_f32(n), 127), 23);
    float32x4_t y = vmulq_f32(p, vreinterpretq_f32_s32(e));
    return vpselq_f32(vdupq_n_f32(0.0f), y, under);
}

static void softmax(float *s, uint32_t n)
{
    float m = s[0];
    for (uint32_t i = 1; i < n; i++) if (s[i] > m) m = s[i];
    float32x4_t acc = vdupq_n_f32(0.0f);
    uint32_t i = 0;
    for (; i + 4u <= n; i += 4u) {
        const float32x4_t e = exp_neg_f32(vsubq_n_f32(vld1q_f32(s + i), m));
        vst1q_f32(s + i, e);
        acc = vaddq_f32(acc, e);
    }
    float sum = (vgetq_lane_f32(acc, 0) + vgetq_lane_f32(acc, 1)) +
                (vgetq_lane_f32(acc, 2) + vgetq_lane_f32(acc, 3));
    for (; i < n; i++) {
        s[i] = vgetq_lane_f32(exp_neg_f32(vdupq_n_f32(s[i] - m)), 0);
        sum += s[i];
    }
    const float inv = 1.0f / sum;
    for (i = 0; i + 4u <= n; i += 4u) vst1q_f32(s + i, vmulq_n_f32(vld1q_f32(s + i), inv));
    for (; i < n; i++) s[i] *= inv;
}

/* Row-major over the heads: each K row and each V row is read once, contiguous (a head-major
 * value pass over 750 rows re-reads V from SRAM once per lane chunk, MEASURED six times slower on
 * the board). s holds the scores [heads][rows]. */
void wh_tk_attend(const float *q, const int8_t *K, const float *ks, const int8_t *V,
                  const float *vs, uint32_t rows, uint32_t heads, uint32_t dh, float *s,
                  float *ctx)
{
    int16_t q16[512];
    float qs[16];
    const uint32_t d = heads * dh;
    q16_heads(q, heads, dh, q16, qs);
    for (uint32_t t = 0; t < rows; t++) {
        const int8_t *k = K + (size_t)t * d;
        const float *kss = ks + t * heads;
        for (uint32_t h = 0; h < heads; h++) {
            const int16_t *qh = q16 + h * dh;
            const int8_t *kh = k + h * dh;
            int32_t acc = 0;
            for (uint32_t j = 0; j < dh; j += 8)
                acc = vmladavaq_s16(acc, vldrhq_s16(qh + j), vldrbq_s16(kh + j));
            s[h * rows + t] = (float)acc * qs[h] * kss[h];
        }
    }
    for (uint32_t h = 0; h < heads; h++) softmax(s + h * rows, rows);
    for (uint32_t j = 0; j < d; j += 4) vst1q_f32(ctx + j, vdupq_n_f32(0.0f));
    for (uint32_t t = 0; t < rows; t++) {
        const int8_t *v = V + (size_t)t * d;
        const float *vss = vs + t * heads;
        for (uint32_t h = 0; h < heads; h++) {
            const float w = s[h * rows + t] * vss[h];
            float *c = ctx + h * dh;
            const int8_t *vh = v + h * dh;
            for (uint32_t j = 0; j < dh; j += 4)
                vst1q_f32(c + j, vfmaq_n_f32(vld1q_f32(c + j), vcvtq_f32_s32(vldrbq_s32(vh + j)), w));
        }
    }
}

void wh_tk_attend_vt(const float *q, const int8_t *K, const float *ks, const int8_t *Vt,
                     const float *vs, uint32_t rows, uint32_t S8, uint32_t heads, uint32_t dh,
                     float *s, float *ctx)
{
    int16_t q16[512];
    float qs[16];
    const uint32_t d = heads * dh;
    int16_t *w16 = (int16_t *)(void *)(s + heads * S8);
    q16_heads(q, heads, dh, q16, qs);
    for (uint32_t t = 0; t < rows; t++) {
        const int8_t *k = K + (size_t)t * d;
        const float *kss = ks + t * heads;
        for (uint32_t h = 0; h < heads; h++) {
            const int16_t *qh = q16 + h * dh;
            const int8_t *kh = k + h * dh;
            int32_t acc = 0;
            for (uint32_t j = 0; j < dh; j += 8)
                acc = vmladavaq_s16(acc, vldrhq_s16(qh + j), vldrbq_s16(kh + j));
            s[h * S8 + t] = (float)acc * qs[h] * kss[h];
        }
    }
    for (uint32_t h = 0; h < heads; h++) {
        softmax(s + h * S8, rows);
        const float ws = w16_head(s + h * S8, vs, rows, S8, heads, h, w16);
        for (uint32_t j = 0; j < dh; j++) {
            const int8_t *v = Vt + (size_t)(h * dh + j) * S8;
            int32_t acc = 0;
            for (uint32_t t = 0; t < S8; t += 8)
                acc = vmladavaq_s16(acc, vldrhq_s16(w16 + t), vldrbq_s16(v + t));
            ctx[h * dh + j] = (float)acc * ws;
        }
    }
}

void wh_tk_matvec(const float *R, const float *x, float *out, uint32_t n)
{
    for (uint32_t i = 0; i < n; i++) {
        const float *r = R + (size_t)i * n;
        float32x4_t a = vdupq_n_f32(0.0f);
        for (uint32_t j = 0; j < n; j += 4) a = vfmaq_f32(a, vld1q_f32(r + j), vld1q_f32(x + j));
        out[i] = (vgetq_lane_f32(a, 0) + vgetq_lane_f32(a, 1)) +
                 (vgetq_lane_f32(a, 2) + vgetq_lane_f32(a, 3));
    }
}

float wh_tk_dot8(const int8_t *codes, float scale, const float *x, uint32_t n)
{
    float32x4_t a = vdupq_n_f32(0.0f);
    for (uint32_t j = 0; j < n; j += 4)
        a = vfmaq_f32(a, vcvtq_f32_s32(vldrbq_s32(codes + j)), vld1q_f32(x + j));
    return ((vgetq_lane_f32(a, 0) + vgetq_lane_f32(a, 1)) +
            (vgetq_lane_f32(a, 2) + vgetq_lane_f32(a, 3))) * scale;
}

#else

static void softmax(float *s, uint32_t n)
{
    float mx = s[0];
    for (uint32_t t = 1; t < n; t++) if (s[t] > mx) mx = s[t];
    float sum = 0.0f;
    for (uint32_t t = 0; t < n; t++) { s[t] = expf(s[t] - mx); sum += s[t]; }
    const float inv = 1.0f / sum;
    for (uint32_t t = 0; t < n; t++) s[t] *= inv;
}

void wh_tk_attend(const float *q, const int8_t *K, const float *ks, const int8_t *V,
                  const float *vs, uint32_t rows, uint32_t heads, uint32_t dh, float *s,
                  float *ctx)
{
    int16_t q16[512];
    float qs[16];
    const uint32_t d = heads * dh;
    q16_heads(q, heads, dh, q16, qs);
    for (uint32_t h = 0; h < heads; h++) {
        const int16_t *qh = q16 + h * dh;
        for (uint32_t t = 0; t < rows; t++) {
            const int8_t *k = K + (size_t)t * d + h * dh;
            int32_t a = 0;
            for (uint32_t j = 0; j < dh; j++) a += (int32_t)qh[j] * (int32_t)k[j];
            s[t] = (float)a * qs[h] * ks[t * heads + h];
        }
        softmax(s, rows);
        float *c = ctx + h * dh;
        memset(c, 0, dh * sizeof(float));
        for (uint32_t t = 0; t < rows; t++) {
            const float w = s[t] * vs[t * heads + h];
            const int8_t *v = V + (size_t)t * d + h * dh;
            for (uint32_t j = 0; j < dh; j++) c[j] += w * (float)v[j];
        }
    }
}

void wh_tk_attend_vt(const float *q, const int8_t *K, const float *ks, const int8_t *Vt,
                     const float *vs, uint32_t rows, uint32_t S8, uint32_t heads, uint32_t dh,
                     float *s, float *ctx)
{
    int16_t q16[512];
    float qs[16];
    const uint32_t d = heads * dh;
    int16_t *w16 = (int16_t *)(void *)(s + heads * S8);
    q16_heads(q, heads, dh, q16, qs);
    for (uint32_t h = 0; h < heads; h++) {
        const int16_t *qh = q16 + h * dh;
        float *sh = s + h * S8;
        for (uint32_t t = 0; t < rows; t++) {
            const int8_t *k = K + (size_t)t * d + h * dh;
            int32_t a = 0;
            for (uint32_t j = 0; j < dh; j++) a += (int32_t)qh[j] * (int32_t)k[j];
            sh[t] = (float)a * qs[h] * ks[t * heads + h];
        }
        softmax(sh, rows);
        const float ws = w16_head(sh, vs, rows, S8, heads, h, w16);
        for (uint32_t j = 0; j < dh; j++) {
            const int8_t *v = Vt + (size_t)(h * dh + j) * S8;
            int32_t a = 0;
            for (uint32_t t = 0; t < S8; t++) a += (int32_t)w16[t] * (int32_t)v[t];
            ctx[h * dh + j] = (float)a * ws;
        }
    }
}

void wh_tk_matvec(const float *R, const float *x, float *out, uint32_t n)
{
    for (uint32_t i = 0; i < n; i++) {
        const float *r = R + (size_t)i * n;
        float a = 0.0f;
        for (uint32_t j = 0; j < n; j++) a += r[j] * x[j];
        out[i] = a;
    }
}

float wh_tk_dot8(const int8_t *codes, float scale, const float *x, uint32_t n)
{
    float a = 0.0f;
    for (uint32_t j = 0; j < n; j++) a += (float)codes[j] * x[j];
    return a * scale;
}

#endif

/* A min-heap of (value, index) keyed on value, then on the higher index (so the lower index of a
 * tie survives). */
static int below(int16_t va, uint32_t ia, int16_t vb, uint32_t ib)
{
    return va < vb || (va == vb && ia > ib);
}

void wh_tk_top_k(const int16_t *x, uint32_t n, uint32_t k, uint32_t *idx)
{
    int16_t hv[256];
    uint32_t m = 0;
    if (k > 256) k = 256;
    for (uint32_t i = 0; i < n; i++) {
        int16_t v = x[i];
        if (m < k) {
            uint32_t c = m++;
            while (c && below(v, i, hv[(c - 1) / 2], idx[(c - 1) / 2])) {
                hv[c] = hv[(c - 1) / 2]; idx[c] = idx[(c - 1) / 2]; c = (c - 1) / 2;
            }
            hv[c] = v; idx[c] = i;
            continue;
        }
#if defined(__ARM_FEATURE_MVE)
        /* Indices only grow, so a value equal to the heap's minimum never displaces it: a block of
         * eight whose largest value is no greater can be skipped whole. */
        if ((i & 7u) == 0 && i + 8u <= n && vmaxvq_s16(INT16_MIN, vldrhq_s16(x + i)) <= hv[0]) {
            i += 7u;
            continue;
        }
#endif
        if (!below(hv[0], idx[0], v, i)) continue;
        uint32_t c = 0;
        for (;;) {
            uint32_t l = 2 * c + 1, r = l + 1, s = c;
            int16_t sv = v; uint32_t si = i;
            if (l < k && below(hv[l], idx[l], sv, si)) { s = l; sv = hv[l]; si = idx[l]; }
            if (r < k && below(hv[r], idx[r], sv, si)) { s = r; }
            if (s == c) break;
            hv[c] = hv[s]; idx[c] = idx[s]; c = s;
        }
        hv[c] = v; idx[c] = i;
    }
}
