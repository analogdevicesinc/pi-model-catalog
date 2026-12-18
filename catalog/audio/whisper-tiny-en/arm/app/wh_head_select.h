/* wh_head_select.h -- the pure decision logic of the two-stage head, in a header so that the
 * firmware and a host build compile the same source text rather than two copies that drift.
 *
 * Everything here is a pure function of its arguments: no NPU, no allocator, no cycle counter, no
 * statics. That is the point. The two-stage head's correctness claim is an exactness claim -- it
 * must return the token a dense 51,865-row argmax would return, on every state. wh_decoder.c's
 * dispatch, streaming and cache discipline need silicon to exercise. This logic does not, so it
 * can be checked against a dense argmax on any machine.
 *
 * The rule, and why it is exact. For a token t in cluster c,  p(t) = p(c) * p(t|c) <= p(c).
 * Visit clusters in decreasing p(c), keeping `best` = the largest probability seen so far. At the
 * first cluster with p(c) <= best, every unvisited cluster has p(c') <= p(c) <= best, so none of
 * them can hold a better token: stopping is exact, not a heuristic. MEASURED against a dense
 * argmax in the training code: 0 mismatches over 25,166 states.
 *
 * Comparisons are in real units. The exit rule rests on one inequality: gate_c >= every member of
 * cluster c, in whatever arithmetic the comparison is done in.
 *
 * Why the tail runs on the M55 and not as a second NPU graph. A second graph (WH_G_HEAD_TAIL)
 * carries its own int16 output grid, and the inequality holds only if that grid is identical to
 * tier-0's. MEASURED on the host, 8,000 random states per point: equal grids gave 0 mismatches
 * against a dense argmax at every spread from 0.05 to 20.0, and different grids gave 6 / 8,000 at
 * spread 0.05 and 7,999 / 8,000 at 20.0. One monotone affine map keeps gate >= member; two maps
 * break it by rounding and by the distance between the two rails.
 *
 * The tail therefore runs on the M55 in fp32, from an int8 slab read out of PSRAM by index, and
 * the inequality is kept by construction in IEEE arithmetic (wh_head_tail_cluster() below). The
 * arithmetic is specified bit for bit below, so a host reference that follows it agrees with
 * this header on every member's value, not just on the winner.
 */
#ifndef WH_HEAD_SELECT_H
#define WH_HEAD_SELECT_H

#include <math.h>
#include <stdint.h>
#include <string.h>

#include "wh_model.h"

/* A slot that no vocabulary row maps to. The image stores 65535; 4,096 + 256*187 = 51,968
 * slots carry 51,865 rows, so 103 of them are padding and must not be allowed to win an argmax --
 * they decode to a token id that does not exist. */
#define WH_HEAD_SLOT_PAD 0xFFFFu

static inline uint32_t wh_head_esz(uint8_t dt) { return (dt == WH_DT_INT16) ? 2u : 1u; }

/* Element i of a quantized vector. memcpy, not a cast: the tail slab lands wherever the allocator
 * put it and an unaligned int16 load on this core is a fault, not a slow path. */
static inline int32_t wh_head_q(const uint8_t *p, uint32_t i, uint8_t dt)
{
    if (dt == WH_DT_INT16) { int16_t v; memcpy(&v, p + (size_t)i * 2u, 2); return v; }
    return (int32_t)(int8_t)p[i];
}

static inline uint16_t wh_head_id(const uint8_t *tab, uint32_t i)
{
    uint16_t v; memcpy(&v, tab + (size_t)i * 2u, 2); return v;
}

static inline float wh_head_real(int32_t q, int32_t zp, float scale)
{
    return (float)(q - zp) * scale;
}

/* Largest non-pad slot in [0, n). Returns 0 when every slot is padding -- a real possibility for a
 * cluster the vocabulary did not fill, and not the same thing as "the maximum is zero". */
static inline int wh_head_masked_argmax(const uint8_t *q, uint8_t dt,
                                        const uint8_t *ids, uint32_t id_base,
                                        uint32_t n, int32_t *best_q, uint32_t *best_tok)
{
    int found = 0; int32_t bq = 0; uint32_t bt = 0;
    for (uint32_t i = 0; i < n; i++) {
        uint16_t tok = wh_head_id(ids, id_base + i);
        if (tok == WH_HEAD_SLOT_PAD) continue;
        int32_t v = wh_head_q(q, i, dt);
        if (!found || v > bq) { found = 1; bq = v; bt = tok; }
    }
    if (!found) return 0;
    *best_q = bq; *best_tok = bt;
    return 1;
}

/* The exit test. Returns the next cluster to read, or -1 when the exit is proven.
 *
 * A full sort of C would cost more than the ~0.12 clusters this is asked for per token (MEASURED),
 * so it is a linear scan for the highest unvisited gate. The loop body runs at most 2-3 times on
 * the trained model and is bounded by C in the worst case, which is what makes the bound a bound
 * and not a hope.
 *
 * Gate values live inside tier-0's OFM, so picking the maximum among them is an integer compare on
 * one grid and is exact. Only the stop test crosses grids, and it is done in real units. */
static inline int32_t wh_head_next_cluster(const uint8_t *gates, uint8_t dt, uint32_t n_clusters,
                                           const uint8_t *seen, float scale, int32_t zp,
                                           float best)
{
    uint32_t c = n_clusters; int32_t gq = 0;
    for (uint32_t i = 0; i < n_clusters; i++) {
        if (seen[i >> 3] & (uint8_t)(1u << (i & 7u))) continue;
        int32_t v = wh_head_q(gates, i, dt);
        if (c == n_clusters || v > gq) { c = i; gq = v; }
    }
    if (c == n_clusters) return -1;                       /* every cluster visited */
    if (!(wh_head_real(gq, zp, scale) > best)) return -1;  /* proven: nothing left can win */
    return (int32_t)c;
}

/* The M55 tail -- one cluster. A host-side numpy reference has to agree with it bit for bit, so
 * the arithmetic below is the contract, not a sketch of it:
 *
 *   idot[t]  = sum_i (int32)W[t][i] * ((int32)z[i] - z_zp)       exact integer dot product
 *   logit[t] = (scale[t] * z_scale) * (float)idot[t] + bias[t]   fp32, this order, no fused mul-add
 *   m        = max_t logit[t]
 *   lse      = m + log(sum_t exp(logit[t] - m))                  fp32, sum left to right
 *   lp[t]    = gate_c + (logit[t] - lse)                         fp32, this parenthesisation
 *   winner   = first t with the largest lp among ids != 0xFFFF   (strict >)
 *
 * Why an integer dot. |W| <= 127, |z - zp| <= 65,535, r = 256, so every partial sum is below 2^31
 * and int32 is exact. An exact dot does not depend on summation order, so a Helium loop, this scalar
 * loop and numpy's BLAS produce the same bits. An fp32 accumulation would not.
 *
 * Why no fused multiply-add. MEASURED with the pinned arm-none-eabi-gcc 14.2.1 at -std=gnu11 -O2
 * -mcpu=cortex-m55: `(a * b) * c + d` compiles to vmul + VFMA, because GNU C modes default to
 * -ffp-contract=fast and FPv5 has the fused instruction. A fused result is rounded once where numpy
 * rounds twice, so it can differ by an ulp. With the pragma below the same source compiles to
 * vmul, vmul, vadd. Clang (the host build) contracts within one expression by default on arm64;
 * STDC FP_CONTRACT off is its spelling of the same thing.
 *
 * Why lp <= gate is exact, which is the only property the early exit needs. The term for the
 * largest logit is exp(0) = 1 exactly, and the others are >= 0, so s >= 1 and log(s) >= 0 (the clamp
 * below only fires on a libm that returns log(s) < 0 for s >= 1, which would be a broken libm). So
 * lse = m + log(s) >= m >= logit[t]; round-to-nearest is monotonic, so (logit[t] - lse) <= 0 and
 * gate + that <= gate. The other spelling, (gate + logit) - lse, can round gate + logit up and
 * break the inequality by an ulp.
 *
 * What can still differ between host and device: only lse, through libm's last-ulp exp/log
 * differences. lse is common to every member of the cluster, so it cannot change which member wins
 * -- only whether that member beats the running best, and only on an fp32 tie.
  */

/* One cluster's slab, as the model image stores it in PSRAM (stride is this rounded
 * up to 64):
 *   +0            int8 W[cw][r]
 *   +cw*r         fp32 scale[cw]
 *   +cw*r + 4cw   fp32 bias[cw]                                                                   */
static inline uint32_t wh_head_slab_used(uint32_t cw, uint32_t r) { return cw * r + 8u * cw; }

typedef struct {
    uint32_t       n_clusters;
    uint32_t       cw;       /* members per cluster                                               */
    uint32_t       r;        /* bottleneck width = z elements                                     */
    const int32_t *zc;       /* [r] z[i] - z_zp, exact (wh_head_center)                           */
    float          zs;       /* z's grid scale                                                    */
    const uint8_t *ids;      /* [n_clusters * cw] u16 slot -> token id, 0xFFFF = pad             */
    float         *logit;    /* [cw] scratch owned by the caller                                  */
} wh_head_tail;

/* z (tier-0's second output, raw) minus its zero point, once per token. */
static inline void wh_head_center(const uint8_t *z, uint8_t dt, int32_t zp, uint32_t r, int32_t *zc)
{
    for (uint32_t i = 0; i < r; i++) zc[i] = wh_head_q(z, i, dt) - zp;
}

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC push_options
#pragma GCC optimize ("fp-contract=off")
#endif

/* Cluster c on its slab. Returns 1 and the best member (lp, token id) when the cluster has a
 * non-pad member, 0 when every slot is padding -- a real possibility and not an error. */
static inline int wh_head_tail_cluster(const wh_head_tail *T, const uint8_t *slab, uint32_t c,
                                       float gate, float *lp_out, uint32_t *tok_out)
{
#if defined(__clang__)
    #pragma STDC FP_CONTRACT OFF
#endif
    const uint32_t cw = T->cw, r = T->r;
    const uint8_t *sp = slab + (size_t)cw * r;
    const uint8_t *bp = sp + 4u * (size_t)cw;

    float m = 0.0f;
    for (uint32_t t = 0; t < cw; t++) {
        const int8_t *w = (const int8_t *)(slab + (size_t)t * r);
        int32_t idot = 0;
        for (uint32_t i = 0; i < r; i++) idot += (int32_t)w[i] * T->zc[i];
        float sc, bi;
        memcpy(&sc, sp + 4u * (size_t)t, 4);      /* memcpy: the slab is byte-addressed */
        memcpy(&bi, bp + 4u * (size_t)t, 4);
        float lg = (sc * T->zs) * (float)idot + bi;
        T->logit[t] = lg;
        if (t == 0u || lg > m) m = lg;
    }

    float s = 0.0f;
    for (uint32_t t = 0; t < cw; t++) s += expf(T->logit[t] - m);
    float ls = logf(s);
    if (ls < 0.0f) ls = 0.0f;
    const float lse = m + ls;

    int found = 0; float bl = 0.0f; uint32_t bt = 0;
    for (uint32_t t = 0; t < cw; t++) {
        uint16_t tok = wh_head_id(T->ids, c * cw + t);
        if (tok == WH_HEAD_SLOT_PAD) continue;
        float lp = gate + (T->logit[t] - lse);
        if (!found || lp > bl) { found = 1; bl = lp; bt = tok; }
    }
    if (!found) return 0;
    *lp_out = bl; *tok_out = bt;
    return 1;
}

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC pop_options
#endif

/* The slab for cluster c, or NULL if it could not be fetched. On the device this is a DMA read out
 * of PSRAM into one SRAM buffer, so the pointer is only valid until the next call. */
typedef const uint8_t *(*wh_head_slab_fn)(void *user, uint32_t c);

/* The gate walk: stage 1 of the two-stage head, after tier-0 has produced `*best` (real units) and
 * `*best_tok`. Visits clusters in decreasing gate order until wh_head_next_cluster() proves nothing
 * unvisited can win, folding each cluster's best member in with a strict >. `seen` must be zeroed by
 * the caller and hold n_clusters bits. `*reads` is incremented once per slab fetched.
 *
 * Returns 0, or -1 if a slab could not be fetched (the caller names the failure). The gate passed to
 * the tail is recomputed from the same integer with the same fp32 expression wh_head_next_cluster()
 * used, so the value that won the visit is the value the members are bounded by. */
static inline int wh_head_walk(const wh_head_tail *T, const uint8_t *gates, uint8_t gdt,
                               float s0, int32_t zp0, uint8_t *seen,
                               wh_head_slab_fn get, void *user,
                               float *best, uint32_t *best_tok, uint32_t *reads)
{
    for (;;) {
        int32_t c = wh_head_next_cluster(gates, gdt, T->n_clusters, seen, s0, zp0, *best);
        if (c < 0) return 0;
        seen[(uint32_t)c >> 3] |= (uint8_t)(1u << ((uint32_t)c & 7u));
        float gate = wh_head_real(wh_head_q(gates, (uint32_t)c, gdt), zp0, s0);
        const uint8_t *slab = get(user, (uint32_t)c);
        if (!slab) return -1;
        (*reads)++;
        float lp; uint32_t tok;
        if (wh_head_tail_cluster(T, slab, (uint32_t)c, gate, &lp, &tok) && lp > *best) {
            *best = lp;
            *best_tok = tok;
        }
    }
}

#endif /* WH_HEAD_SELECT_H */
