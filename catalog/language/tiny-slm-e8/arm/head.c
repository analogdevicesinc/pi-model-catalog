/* Copyright © 2026 Analog Devices, Inc. */
#include "head.h"

#include <string.h>

#include "head_blob.h"
#include "kernels/kern.h"
#include "kernels/kern_head.h"
#include "status.h"
#include "npu.h"
#include "platform/e8_cache.h"
#include "platform/e8_mem.h"

#define HEAD_BENCH_NPU_WALL   7u
#define HEAD_BENCH_NPU_PMU    8u
#define HEAD_BENCH_INVAL     12u
#define HEAD_BENCH_SCAN      13u
#define HEAD_BENCH_GREEDY    14u
#define HEAD_BENCH_TOPN      15u
#define HEAD_BENCH_TOPK      16u
#define HEAD_TOPK_UI         40      /* the UI's default top_k, priced by BENCH id 16 */

slm_head g_head;

static const float *s_fscale;

#if SLM_HAVE_U85

#define HEAD_FLOOR_START   0        /* first guess at the floor; bisected from there */
#define HEAD_BENCH_ITERS   100u
#define HEAD_ALLOC_SLACK   32u      /* per-allocation alignment of the arena */
#define HEAD_MAX_ROWS      (E8_HEAD_BLOCK * 256)

static struct {
    const uint8_t *cms;
    uint32_t       cms_len;
    const uint8_t *w;
    uint32_t       w_len;
    uint8_t       *arena;
    uint32_t       arena_len;
    int8_t        *ifm;
    int8_t        *ofm;
    const int8_t  *test_xq;
    uint32_t       cols;
} s_u85;

static uint16_t s_idx[SLM_HEAD_MAX_SET];
static uint16_t s_tmp[SLM_HEAD_TOPK_SET];
static uint16_t s_hist[256];
static int8_t s_bmax[E8_HEAD_BLOCKS(HEAD_MAX_ROWS)];
static const QT *s_head_qt;
static int s_floor = HEAD_FLOOR_START;

static int u85_invoke(void)
{
    uint32_t status;
    int rc = slm_npu_run(s_u85.cms, s_u85.cms_len, (uintptr_t)s_u85.w, s_u85.w_len,
                         (uintptr_t)s_u85.arena, s_u85.arena_len, &g_head.npu_cycles, &status);
    if (rc != SLM_NPU_OK) {
        g_head.u85_ok = 0;
        slm_status_put(ST_NPU_RC, (uint32_t)rc);
    }
    return rc;
}

static float refine(const QT *t, const e8_kern_act *a, int r)
{
    int32_t g = e8_mve_dot_q4_i8(t->codes + (size_t)r * t->row_bytes, t->row_bytes,
                                 a->xe, a->xo, a->sumx);
    float s = s_fscale ? s_fscale[r] : half2float(t->scales[r]);
    return (0.f + (float)g * s) * a->x_scale;
}

static int select_topn(const int8_t *c, int rows, int cmax)
{
    return e8_head_topn(c, rows, s_bmax, cmax, SLM_HEAD_MARGIN, SLM_NCAND, s_idx,
                        SLM_HEAD_MAX_SET, s_hist, &s_floor);
}

static int topk_keep(int top_k)
{
    return top_k < 2 ? 2 : top_k;
}

/* Rows to refine exactly for the current request, and in `keep` how many of the best the sampler
 * can read. Returns the count, or -1. */
static int select_rows(const int8_t *c, int rows, int cmax, int *keep)
{
    *keep = SLM_NCAND;
    if (g_head.opts & SLM_HEAD_OPT_TOPN)
        return select_topn(c, rows, cmax);
    if (g_head.greedy)
        return e8_head_greedy(c, rows, s_bmax, cmax, SLM_HEAD_MARGIN, s_idx,
                              SLM_HEAD_GREEDY_SET);
    if (g_head.top_k <= 0 || g_head.top_k >= SLM_NCAND)
        return select_topn(c, rows, cmax);

    const int k = topk_keep(g_head.top_k);
    int cnt = e8_head_topk(c, rows, s_bmax, cmax, SLM_HEAD_MARGIN, k, s_idx, s_tmp,
                           SLM_HEAD_TOPK_SET, s_hist);
    if (cnt >= 0) {
        *keep = k;
        return cnt;
    }
    cnt = select_topn(c, rows, cmax);
    if (cnt >= 0) g_head.fallbacks++;
    return cnt;
}

static int u85_head(const QT *t, const e8_kern_act *a)
{
    const int rows = t->rows;
    const int8_t *c = s_u85.ofm;

    memcpy(s_u85.ifm, a->xq, (size_t)t->cols);
    e8_cache_clean(s_u85.ifm, (size_t)t->cols);
    if (u85_invoke() != SLM_NPU_OK) return 0;
    e8_cache_invalidate(c, (size_t)rows);

    int keep;
    int cnt = select_rows(c, rows, e8_head_block_max(c, rows, s_bmax), &keep);
    if (cnt < 0) {
        g_head.last_set_size = 0;
        return 0;
    }

    g_head.ncand = 0;
    for (int k = 0; k < cnt; k++)
        slm_cand_insert(g_head.cand, &g_head.ncand, keep, s_idx[k], refine(t, a, s_idx[k]));
    g_head.last_set_size = (uint32_t)cnt;
    return 1;
}

/* The Helium selection kernels against their scalar twins over one full-length array of coarse
 * logits: the block maxima, and the collect and the count at margins from the maximum down to one
 * that overruns the cap. Returns the mismatch count, which u85_setup folds into ST_NPU_TEST_BAD. */
static uint32_t selftest_select(const int8_t *c, int rows)
{
    static const int margins[] = { 0, 4, 8, 16, 32, 255 };
    static int8_t ref_bmax[E8_HEAD_BLOCKS(HEAD_MAX_ROWS)];
    static uint16_t ref_idx[SLM_HEAD_GREEDY_SET];
    uint32_t bad = 0;

    int cmax = e8_head_block_max(c, rows, s_bmax);
    int ref_cmax = e8_ref_head_block_max(c, rows, ref_bmax);
    if (cmax != ref_cmax) bad++;
    if (memcmp(s_bmax, ref_bmax, (size_t)E8_HEAD_BLOCKS(rows)) != 0) bad++;

    for (unsigned i = 0; i < sizeof margins / sizeof margins[0]; i++) {
        int thr = cmax - margins[i] < -128 ? -128 : cmax - margins[i];
        int a = e8_head_collect(c, rows, s_bmax, thr, s_idx, SLM_HEAD_GREEDY_SET);
        int b = e8_ref_head_collect(c, rows, ref_bmax, thr, ref_idx, SLM_HEAD_GREEDY_SET);
        if (a != b) bad++;
        else if (a <= SLM_HEAD_GREEDY_SET &&
                 memcmp(s_idx, ref_idx, (size_t)a * sizeof ref_idx[0]) != 0) bad++;
        const int stops[2] = { HEAD_TOPK_UI, rows };
        for (int j = 0; j < 2; j++)
            if (e8_head_count(c, rows, s_bmax, thr, stops[j]) !=
                e8_ref_head_count(c, rows, ref_bmax, thr, stops[j])) bad++;
    }
    return bad;
}

static int u85_setup(Model *m, const uint8_t *blob, uint32_t len, void *(*alloc_sram)(size_t))
{
    slmh_hdr h;
    const uint32_t rows = (uint32_t)m->out_head.rows, cols = (uint32_t)m->c.dim;

    if (!blob || len < sizeof h) return SLM_NPU_E_BLOB;
    memcpy(&h, blob, sizeof h);
    if (h.magic != SLMH_MAGIC || h.version != SLMH_VERSION || h.rows != rows || h.cols != cols ||
        h.total_len > len || h.cms_len == 0u || h.w_len == 0u || rows > HEAD_MAX_ROWS ||
        h.cms_off > h.total_len - h.cms_len || h.w_off > h.total_len - h.w_len ||
        h.test_xq_off > h.total_len - cols || h.test_ofm_off > h.total_len - rows ||
        h.arena_len < rows || h.arena_len < cols ||
        h.ifm_off > h.arena_len - cols || h.ofm_off > h.arena_len - rows)
        return SLM_NPU_E_BLOB;
    /* The blob is in on-chip SRAM, so the NPU reads the command stream and the weights in place;
     * only the arena is allocated. */
    if ((uint64_t)h.arena_len + HEAD_ALLOC_SLACK > e8_mem_free_sram()) return SLM_NPU_E_BLOB;
    if (((uintptr_t)blob + h.cms_off) % 16u || ((uintptr_t)blob + h.w_off) % 16u)
        return SLM_NPU_E_BLOB;
    s_u85.arena = alloc_sram(h.arena_len);
    if (!s_u85.arena) return SLM_NPU_E_BLOB;
    memset(s_u85.arena, 0, h.arena_len);
    e8_cache_clean(s_u85.arena, h.arena_len);

    s_u85.cms = blob + h.cms_off;
    s_u85.w = blob + h.w_off;
    s_u85.cms_len = h.cms_len;
    s_u85.w_len = h.w_len;
    s_u85.arena_len = h.arena_len;
    s_u85.ifm = (int8_t *)s_u85.arena + h.ifm_off;
    s_u85.ofm = (int8_t *)s_u85.arena + h.ofm_off;
    s_u85.test_xq = (const int8_t *)blob + h.test_xq_off;
    s_u85.cols = cols;
    s_head_qt = &m->out_head;
    s_floor = HEAD_FLOOR_START;

    memcpy(s_u85.ifm, s_u85.test_xq, cols);
    e8_cache_clean(s_u85.ifm, cols);
    int rc = u85_invoke();
    slm_status_put(ST_NPU_TEST_CYC, g_head.npu_cycles);
    if (rc != SLM_NPU_OK) return rc;
    e8_cache_invalidate(s_u85.ofm, rows);

    const int8_t *want = (const int8_t *)blob + h.test_ofm_off;
    uint32_t off1 = 0, bad = 0;
    for (uint32_t i = 0; i < rows; i++) {
        int d = s_u85.ofm[i] - want[i];
        if (d == 1 || d == -1) off1++;
        else if (d != 0) bad++;
    }
    bad += selftest_select(s_u85.ofm, (int)rows);
    bad += selftest_select(want, (int)rows);
    slm_status_put(ST_NPU_TEST_OFF1, off1);
    slm_status_put(ST_NPU_TEST_BAD, bad);
    g_head.u85_ok = bad == 0u;
    return SLM_NPU_OK;
}

/* Cycles of one selection over the boot vector's coarse logits, invalidate included so the pass
 * starts as cold as it does after a real invocation. `mode` 0 invalidates only, 1 adds the block
 * maxima pass, 2 the greedy selection and its refinement, 3 the top-N selection and its
 * refinement, 4 the top-k selection at HEAD_TOPK_UI and its refinement. Together with ids 7
 * and 8 that is the whole head block, stage by stage. */
static uint32_t bench_select(int mode, e8_kern_act *a)
{
    const int rows = s_head_qt->rows;
    const int8_t *c = s_u85.ofm;
    uint64_t t0 = slm_now();

    e8_cache_invalidate(c, (size_t)rows);
    if (mode > 0) {
        int cmax = e8_head_block_max(c, rows, s_bmax);
        int cnt = 0, keep = SLM_NCAND;
        if (mode == 2) {
            cnt = e8_head_greedy(c, rows, s_bmax, cmax, SLM_HEAD_MARGIN, s_idx,
                                 SLM_HEAD_GREEDY_SET);
        } else if (mode == 3) {
            cnt = select_topn(c, rows, cmax);
        } else if (mode == 4) {
            keep = topk_keep(HEAD_TOPK_UI);
            cnt = e8_head_topk(c, rows, s_bmax, cmax, SLM_HEAD_MARGIN, keep, s_idx, s_tmp,
                               SLM_HEAD_TOPK_SET, s_hist);
        }
        for (int k = 0; k < cnt; k++)
            slm_cand_insert(g_head.cand, &g_head.ncand, keep, s_idx[k],
                            refine(s_head_qt, a, s_idx[k]));
    }
    return (uint32_t)(slm_now() - t0);
}

void slm_bench_npu(void (*put)(uint32_t id, uint32_t cycles, uint32_t iters))
{
    static const uint32_t ids[] = { HEAD_BENCH_INVAL, HEAD_BENCH_SCAN, HEAD_BENCH_GREEDY,
                                    HEAD_BENCH_TOPN, HEAD_BENCH_TOPK };
    enum { MODES = sizeof ids / sizeof ids[0] };
    uint32_t wall = 0, pmu = 0, sel[MODES] = { 0 }, n = 0;

    if (g_head.u85_ok && s_head_qt) {
        e8_kern_act *a = e8_kern_act_block();
        memcpy(s_u85.ifm, s_u85.test_xq, s_u85.cols);
        e8_cache_clean(s_u85.ifm, s_u85.cols);
        for (; n < HEAD_BENCH_ITERS; n++) {
            uint64_t t0 = slm_now();
            if (u85_invoke() != SLM_NPU_OK) break;
            wall += (uint32_t)(slm_now() - t0);
            pmu += g_head.npu_cycles;
        }

        memcpy(a->xq, s_u85.test_xq, s_u85.cols);
        a->cols = (int32_t)s_u85.cols;
        a->sumx = e8_mve_prep_act(a->xq, (int)s_u85.cols, a->xe, a->xo);
        a->x_scale = 1.f;
        int floor = s_floor;
        for (int mode = 0; mode < MODES; mode++)
            for (uint32_t i = 0; i < n; i++) {
                g_head.ncand = 0;
                sel[mode] += bench_select(mode, a);
            }
        s_floor = floor;
        g_head.ncand = 0;
    }
    put(HEAD_BENCH_NPU_WALL, wall, n);
    put(HEAD_BENCH_NPU_PMU, pmu, n);
    for (int i = 0; i < MODES; i++) put(ids[i], sel[i], n);
}

#else

void slm_bench_npu(void (*put)(uint32_t id, uint32_t cycles, uint32_t iters))
{
    put(HEAD_BENCH_NPU_WALL, 0u, 0u);
    put(HEAD_BENCH_NPU_PMU, 0u, 0u);
}

#endif

static void m55_head(const QT *t, const float *x, float *y)
{
    if (e8_kern_mve_enable && t->n_groups == 1 && t->cols <= E8_KERN_MAX_COLS) {
        e8_kern_act *a = e8_kern_act_block();
        e8_mve_quantize_act(x, t->cols, a->xq, &a->x_scale);
        a->cols = t->cols;
        a->sumx = e8_mve_prep_act(a->xq, t->cols, a->xe, a->xo);
        e8_mve_matvec_q4_range(t, a, s_fscale, y, 0, t->rows);
    } else {
        e8_ref_matvec_q8(t, x, y);
    }
    g_head.ncand = slm_topn_dense(y, t->rows, SLM_NCAND, g_head.cand);
    g_head.last_set_size = 0;
}

void slm_head_matvec(const QT *t, const float *x, float *y)
{
    if (g_head.skip) return;
#if SLM_HAVE_U85
    if (g_head.engine == SLM_HEAD_U85) {
        if (g_head.u85_ok && e8_kern_mve_enable && t->n_groups == 1 &&
            t->cols <= E8_KERN_MAX_COLS) {
            e8_kern_act *a = e8_kern_act_block();
            e8_mve_quantize_act(x, t->cols, a->xq, &a->x_scale);
            a->cols = t->cols;
            a->sumx = e8_mve_prep_act(a->xq, t->cols, a->xe, a->xo);
            if (u85_head(t, a)) return;
        }
        g_head.fallbacks++;
    }
#endif
    m55_head(t, x, y);
}

int slm_head_select(int requested, int greedy, int top_k)
{
    int engine = requested & (int)SLM_HEAD_ENGINE_MASK;
    int u85 = g_head.u85_ok && e8_kern_mve_enable;

    g_head.opts = requested & ~(int)SLM_HEAD_ENGINE_MASK;
    g_head.greedy = greedy != 0;
    g_head.top_k = top_k;
    g_head.engine = (engine == 0 || engine == SLM_HEAD_U85) && u85 ? SLM_HEAD_U85 : SLM_HEAD_M55;
    return g_head.engine;
}

int slm_head_init(Model *m, const uint8_t *head_blob, uint32_t head_len,
                  void *(*alloc_sram)(size_t))
{
    const QT *t = &m->out_head;

    memset(&g_head, 0, sizeof g_head);
    g_head.engine = SLM_HEAD_M55;
    g_head.greedy = 1;
#if SLM_HAVE_U85
    s_head_qt = NULL;
#endif

    float *fs = alloc_sram((size_t)t->rows * sizeof(float));
    if (fs && t->n_groups == 1) {
        for (int r = 0; r < t->rows; r++) fs[r] = half2float(t->scales[r]);
        s_fscale = fs;
    } else {
        s_fscale = NULL;
    }

#if SLM_HAVE_U85
    uint32_t id = 0, config = 0;
    int rc = slm_npu_init(&id, &config);
    slm_status_put(ST_NPU_ID, id);
    if (rc == SLM_NPU_OK) rc = u85_setup(m, head_blob, head_len, alloc_sram);
    slm_status_put(ST_NPU_RC, (uint32_t)rc);
    if (rc != SLM_NPU_OK) g_head.u85_ok = 0;
#else
    (void)head_blob;
    (void)head_len;
#endif
    return 0;
}
