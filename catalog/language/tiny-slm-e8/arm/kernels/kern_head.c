/* Copyright © 2026 Analog Devices, Inc. */
/* Helium and scalar candidate selection over the Ethos-U85 coarse logits. See kern_head.h. */
#include "kern_head.h"

int e8_ref_head_block_max(const int8_t *c, int n, int8_t *bmax)
{
    int cmax = -128;

    for (int r = 0, b = 0; r < n; r += E8_HEAD_BLOCK, b++) {
        int end = r + E8_HEAD_BLOCK < n ? r + E8_HEAD_BLOCK : n;
        int m = -128;
        for (int i = r; i < end; i++)
            if (c[i] > m) m = c[i];
        bmax[b] = (int8_t)m;
        if (m > cmax) cmax = m;
    }
    return cmax;
}

int e8_ref_head_collect(const int8_t *c, int n, const int8_t *bmax, int thr, uint16_t *idx,
                        int cap)
{
    int cnt = 0;

    for (int r = 0, b = 0; r < n; r += E8_HEAD_BLOCK, b++) {
        if (bmax[b] < thr) continue;
        int end = r + E8_HEAD_BLOCK < n ? r + E8_HEAD_BLOCK : n;
        for (int i = r; i < end; i++) {
            if (c[i] < thr) continue;
            if (cnt == cap) return cap + 1;
            idx[cnt++] = (uint16_t)i;
        }
    }
    return cnt;
}

int e8_ref_head_count(const int8_t *c, int n, const int8_t *bmax, int thr, int stop)
{
    int cnt = 0;

    for (int r = 0, b = 0; r < n && cnt < stop; r += E8_HEAD_BLOCK, b++) {
        if (bmax[b] < thr) continue;
        int end = r + E8_HEAD_BLOCK < n ? r + E8_HEAD_BLOCK : n;
        for (int i = r; i < end; i++)
            cnt += c[i] >= thr;
    }
    return cnt;
}

int e8_head_second(const int8_t *c, int n, const int8_t *bmax, int skip)
{
    const int nb = E8_HEAD_BLOCKS(n);
    const int sb = skip / E8_HEAD_BLOCK;
    int best = -129;

    for (int b = 0; b < nb; b++)
        if (b != sb && bmax[b] > best) best = bmax[b];
    int end = (sb + 1) * E8_HEAD_BLOCK < n ? (sb + 1) * E8_HEAD_BLOCK : n;
    for (int r = sb * E8_HEAD_BLOCK; r < end; r++)
        if (r != skip && c[r] > best) best = c[r];
    return best;
}

#ifdef E8_LLM_SCALAR_ONLY

int e8_head_block_max(const int8_t *c, int n, int8_t *bmax)
{
    return e8_ref_head_block_max(c, n, bmax);
}

int e8_head_collect(const int8_t *c, int n, const int8_t *bmax, int thr, uint16_t *idx, int cap)
{
    return e8_ref_head_collect(c, n, bmax, thr, idx, cap);
}

int e8_head_count(const int8_t *c, int n, const int8_t *bmax, int thr, int stop)
{
    return e8_ref_head_count(c, n, bmax, thr, stop);
}

#else

#include "kern_mve_shim.h"

int e8_head_block_max(const int8_t *c, int n, int8_t *bmax)
{
    int cmax = -128;
    int r = 0, b = 0;

    for (; r + E8_HEAD_BLOCK <= n; r += E8_HEAD_BLOCK, b++) {
        int8x16_t v = vld1q_s8(c + r);
        for (int j = 16; j < E8_HEAD_BLOCK; j += 16)
            v = vmaxq_s8(v, vld1q_s8(c + r + j));
        int m = vmaxvq_s8((int8_t)-128, v);
        bmax[b] = (int8_t)m;
        if (m > cmax) cmax = m;
    }
    if (r < n) {
        int m = -128;
        for (; r < n; r++)
            if (c[r] > m) m = c[r];
        bmax[b] = (int8_t)m;
        if (m > cmax) cmax = m;
    }
    return cmax;
}

int e8_head_collect(const int8_t *c, int n, const int8_t *bmax, int thr, uint16_t *idx, int cap)
{
    const int nb = E8_HEAD_BLOCKS(n);
    const int8x16_t vt = vdupq_n_s8((int8_t)thr);
    int cnt = 0;

    for (int b = 0; b < nb; b++) {
        if (bmax[b] < thr) continue;
        int r = b * E8_HEAD_BLOCK;
        int end = r + E8_HEAD_BLOCK < n ? r + E8_HEAD_BLOCK : n;
        for (; r + 16 <= end; r += 16) {
            uint32_t m = vcmpgeq_s8(vld1q_s8(c + r), vt);
            while (m) {
                if (cnt == cap) return cap + 1;
                idx[cnt++] = (uint16_t)(r + __builtin_ctz(m));
                m &= m - 1u;
            }
        }
        for (; r < end; r++) {
            if (c[r] < thr) continue;
            if (cnt == cap) return cap + 1;
            idx[cnt++] = (uint16_t)r;
        }
    }
    return cnt;
}

int e8_head_count(const int8_t *c, int n, const int8_t *bmax, int thr, int stop)
{
    const int nb = E8_HEAD_BLOCKS(n);
    const int8x16_t vt = vdupq_n_s8((int8_t)thr);
    const uint8x16_t one = vdupq_n_u8(1);
    uint32_t cnt = 0;

    for (int b = 0; b < nb && (int)cnt < stop; b++) {
        if (bmax[b] < thr) continue;
        int r = b * E8_HEAD_BLOCK;
        int end = r + E8_HEAD_BLOCK < n ? r + E8_HEAD_BLOCK : n;
        for (; r + 16 <= end; r += 16)
            cnt = vaddvaq_p_u8(cnt, one, vcmpgeq_s8(vld1q_s8(c + r), vt));
        for (; r < end; r++)
            cnt += c[r] >= thr;
    }
    return (int)cnt;
}

#endif

static int clamp_thr(int v)
{
    return v < -128 ? -128 : v > 127 ? 127 : v;
}

int e8_head_greedy(const int8_t *c, int n, const int8_t *bmax, int cmax, int margin,
                   uint16_t *idx, int cap)
{
    int cnt = e8_head_collect(c, n, bmax, clamp_thr(cmax - margin), idx, cap);

    if (cnt == 1) {
        const uint16_t top = idx[0];
        int second = e8_head_second(c, n, bmax, top);
        if (second >= -128)
            cnt = e8_head_collect(c, n, bmax, second, idx, cap);
        if (cnt > cap && cap >= 2) {
            /* idx holds the first cap rows at or above the runner-up value, in row order */
            if (idx[cap - 1] < top) idx[cap - 1] = top;
            cnt = cap;
        }
    }
    return cnt > cap ? -1 : cnt;
}

int e8_head_topk(const int8_t *c, int n, const int8_t *bmax, int cmax, int margin, int want,
                 uint16_t *idx, uint16_t *tmp, int cap, uint16_t *hist)
{
    int lo = -128, hi = cmax + 1;   /* at least `want` rows are >= lo, fewer are >= hi */

    if (want < 1 || want > n) return -1;
    while (hi - lo > 1) {
        int mid = lo + (hi - lo) / 2;
        if (e8_head_count(c, n, bmax, mid, want) >= want) lo = mid;
        else hi = mid;
    }

    const int thr = clamp_thr(lo - margin);
    const int cnt = e8_head_collect(c, n, bmax, thr, tmp, cap);
    if (cnt > cap) return -1;

    for (int v = thr; v <= cmax; v++) hist[v + 128] = 0;
    for (int k = 0; k < cnt; k++) hist[c[tmp[k]] + 128]++;
    for (int v = cmax, at = 0; v >= thr; v--) {
        int h = hist[v + 128];
        hist[v + 128] = (uint16_t)at;
        at += h;
    }
    for (int k = 0; k < cnt; k++) idx[hist[c[tmp[k]] + 128]++] = tmp[k];
    return cnt;
}

int e8_head_topn(const int8_t *c, int n, const int8_t *bmax, int cmax, int margin, int want,
                 uint16_t *idx, int cap, uint16_t *hist, int *floor_io)
{
    const int thr = clamp_thr(cmax - margin);
    int lo = -129, hi = thr + 1, f = *floor_io > thr ? thr : clamp_thr(*floor_io);
    int cnt, floor;

    for (;;) {
        cnt = e8_head_collect(c, n, bmax, f, idx, cap);
        if (cnt > cap) {
            lo = f;
        } else if (cnt < want && f > -128) {
            hi = f;
        } else {
            floor = f;
            break;
        }
        if (hi - lo <= 1) return -1;
        f = lo + (hi - lo) / 2;
    }

    for (int i = 0; i < 256; i++) hist[i] = 0;
    for (int k = 0; k < cnt; k++) hist[(uint8_t)(c[idx[k]] + 128)]++;
    int set = 0;
    for (int b = thr; b <= cmax; b++) set += hist[b + 128];

    /* Every row above `keep` is taken, and `need` of the rows at `keep` itself in row order, which
     * makes the count up to `want` when the rows within the margin do not reach it on their own. */
    int keep = thr, need = cnt;
    if (set < want) {
        int above = set;
        keep = floor;
        for (int b = thr - 1; b >= floor; b--) {
            if (above + hist[b + 128] >= want) {
                keep = b;
                need = want - above;
                break;
            }
            above += hist[b + 128];
        }
    }
    *floor_io = keep - E8_HEAD_FLOOR_SLACK;

    int out = 0;
    for (int k = 0; k < cnt; k++) {
        int v = c[idx[k]];
        if (v < keep) continue;
        if (v == keep && keep < thr && need-- <= 0) continue;
        idx[out++] = idx[k];
    }
    return out;
}
