/* Copyright © 2026 Analog Devices, Inc. */
/* Boot self-test: every Helium kernel against its scalar reference, bit for bit, on random
 * fixtures and on the loaded weights (the whole int4 head and every int8-staged core tensor).
 * The reference itself is checked against llm.h, and E8K_FLAGS proves the strict flags are in
 * force. */
#include "kern.h"

#include <math.h>
#include <string.h>

#define ST_MAX_COLS   192
#define ST_MAX_ROWS   48
#define ST_ROW_BYTES  ((ST_MAX_COLS + 1) / 2)
#define ST_FLAGS_DRAWS 512

static uint8_t  s_codes[ST_MAX_ROWS * ST_ROW_BYTES];
static uint16_t s_scales[ST_MAX_ROWS];
static uint32_t s_stage[ST_MAX_ROWS * ST_MAX_COLS / 4 + 1 + ST_MAX_ROWS];
static float    s_x[ST_MAX_COLS];
static float    s_y0[ST_MAX_ROWS], s_y1[ST_MAX_ROWS];
static int8_t   s_xqr[E8_KERN_MAX_COLS];
static int8_t   s_xqb[E8_KERN_MAX_COLS];

#ifndef E8_LLM_SCALAR_ONLY
static float       s_fs[ST_MAX_ROWS];
static e8_kern_act s_a;
#endif

typedef struct {
    e8_selftest_result *r;
    uint32_t rng;
} st_ctx;

static uint32_t rnd(st_ctx *c)
{
    uint32_t x = c->rng;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    c->rng = x;
    return x;
}

static float rndf(st_ctx *c)
{
    return (float)(rnd(c) >> 8) * (1.0f / 8388608.0f) - 1.0f;
}

/* fp16 with exponent field 10..21 and a random sign; negative scales reach the signed-zero case. */
static uint16_t rnd_scale(st_ctx *c)
{
    uint32_t v = rnd(c);
    uint32_t man = v & 0x3FFu;
    uint32_t exp = 10u + ((v >> 10) % 12u);
    uint32_t sgn = (v >> 24) & 1u;
    return (uint16_t)((sgn << 15) | (exp << 10) | man);
}

static void fail(st_ctx *c, uint32_t kern, uint32_t row, uint32_t detail)
{
    e8_selftest_result *r = c->r;
    r->cases_bad++;
    if (r->first_bad_kern == E8K_NONE) {
        r->first_bad_kern = kern;
        r->first_bad_row = row;
        r->first_bad_detail = detail;
    }
}

static void fail_row(st_ctx *c, uint32_t kern, uint32_t row, uint32_t detail)
{
    c->r->rows_bad++;
    fail(c, kern, row, detail);
}

static uint32_t fbits(float f)
{
    uint32_t u;
    memcpy(&u, &f, sizeof u);
    return u;
}

static int fbits_eq(float a, float b)
{
    return fbits(a) == fbits(b);
}

/* Single-group fixture of rows x cols; odd cols leave the unused high nibble zero, as the export
 * does. */
static void mk_qt(st_ctx *c, QT *t, int rows, int cols)
{
    t->rows = rows;
    t->cols = cols;
    t->group = cols;
    t->n_groups = 1;
    t->row_bytes = (cols + 1) / 2;
    t->codes = s_codes;
    t->scales = s_scales;
    t->w8 = NULL;
    t->scale8 = NULL;
    for (int i = 0; i < rows * t->row_bytes; i++)
        s_codes[i] = (uint8_t)(rnd(c) & 0xFFu);
    for (int i = 0; i < rows; i++)
        s_scales[i] = rnd_scale(c);
    if (cols & 1)
        for (int r = 0; r < rows; r++)
            s_codes[(size_t)r * t->row_bytes + t->row_bytes - 1] &= 0x0Fu;
}

static void mk_x(st_ctx *c, int n)
{
    for (int i = 0; i < n; i++)
        s_x[i] = rndf(c) * 4.f;
}

static int rows_equal(st_ctx *c, uint32_t kern, int rows, uint32_t detail)
{
    for (int r = 0; r < rows; r++)
        if (!fbits_eq(s_y0[r], s_y1[r])) {
            fail_row(c, kern, (uint32_t)r, detail);
            return 0;
        }
    c->r->rows_checked += (uint32_t)rows;
    return 1;
}

/* A view of rows [r0, r0 + n) so the kernels, which index y by row, write from y[0]. */
static QT qt_view(const QT *t, int r0, int n)
{
    QT v = *t;
    v.codes += (size_t)r0 * t->row_bytes;
    v.scales += (size_t)r0 * t->n_groups;
    if (t->w8) {
        v.w8 += (size_t)r0 * t->cols;
        v.scale8 += (size_t)r0 * t->n_groups;
    }
    v.rows = n;
    return v;
}

/* half2float against an arithmetic reconstruction, for every finite binary16. */
static float h2f_arith(uint16_t h)
{
    int sgn = (h >> 15) & 1;
    int exp = (h >> 10) & 0x1F;
    int man = h & 0x3FF;
    float v;
    if (exp == 0)
        v = (float)man * (1.0f / 16777216.0f);
    else
        v = (1.0f + (float)man * (1.0f / 1024.0f)) * ldexpf(1.0f, exp - 15);
    return sgn ? -v : v;
}

static void case_h2f(st_ctx *c)
{
    uint32_t checked = 0;
    for (uint32_t h = 0; h < 0x10000u; h++) {
        if ((h & 0x7C00u) == 0x7C00u)
            continue;
        float a = e8_ref_half2float((uint16_t)h);
        float b = h2f_arith((uint16_t)h);
        if (!fbits_eq(a, b)) {
            fail_row(c, E8K_H2F, h, fbits(a) ^ fbits(b));
            return;
        }
        checked++;
    }
    c->r->rows_checked += checked;
#if defined(__ARM_FP16_FORMAT_IEEE) && !defined(E8_MVE_MODEL)
    {
        /* FPSCR.FZ16 would flush the smallest subnormal to zero */
        volatile __fp16 tiny;
        uint16_t bits = 0x0001u;
        memcpy((void *)&tiny, &bits, sizeof bits);
        float widened = (float)tiny;
        if (fbits(widened) == 0u || !fbits_eq(widened, e8_ref_half2float(bits)))
            fail_row(c, E8K_H2F, 0x0001u, fbits(widened));
        c->r->rows_checked++;
    }
#endif
    c->r->cases_run++;
}

/* kern_ref.c against llm.h, and llm.h's int8-staged path against its int4 path. */
static void case_refxfer(st_ctx *c)
{
    for (int trial = 0; trial < 8; trial++) {
        int cols = 1 + (int)(rnd(c) % ST_MAX_COLS);
        int rows = 1 + (int)(rnd(c) % ST_MAX_ROWS);
        QT t;
        mk_qt(c, &t, rows, cols);
        mk_x(c, cols);

        float sa, sb;
        e8_ref_quantize_act(s_x, cols, s_xqr, &sa);
        quantize_act(s_x, cols, s_xqb, &sb);
        if (!fbits_eq(sa, sb) || memcmp(s_xqr, s_xqb, (size_t)cols) != 0) {
            fail_row(c, E8K_REFXFER, 0, (uint32_t)cols);
            return;
        }

        e8_ref_matvec_q8_range(&t, s_xqr, sa, s_y0, 0, rows);
        matvec_q8_range(&t, s_xqr, sa, s_y1, 0, rows);
        if (!rows_equal(c, E8K_REFXFER, rows, (uint32_t)cols))
            return;

        llm_stage_int8(&t, s_stage);
        matvec_i8_range(&t, s_xqr, sa, s_y1, 0, rows);
        if (!rows_equal(c, E8K_REFXFER, rows, 0x100u | (uint32_t)cols))
            return;
        c->r->rows_checked += (uint32_t)cols;
    }
    c->r->cases_run++;
}

/* Fails when the strict and fast-math copies agree over every draw, which means the strict flags
 * did not apply. They differ on about 1 draw in 21, so a healthy build stops early. */
static void case_flags(st_ctx *c)
{
    int differed = 0;

    if (!e8_ref_fastmath_twin)
        return;
    for (int trial = 0; trial < ST_FLAGS_DRAWS && !differed; trial++) {
        int cols = 8 + (int)(rnd(c) % (ST_MAX_COLS - 8));
        int rows = 1 + (int)(rnd(c) % ST_MAX_ROWS);
        QT t;
        mk_qt(c, &t, rows, cols);
        mk_x(c, cols);

        float sa, sb;
        e8_ref_quantize_act(s_x, cols, s_xqr, &sa);
        e8_ref_quantize_act_fm(s_x, cols, s_xqb, &sb);
        if (!fbits_eq(sa, sb) || memcmp(s_xqr, s_xqb, (size_t)cols) != 0)
            differed = 1;

        e8_ref_matvec_q8_range(&t, s_xqr, sa, s_y0, 0, rows);
        e8_ref_matvec_q8_range_fm(&t, s_xqr, sa, s_y1, 0, rows);
        for (int r = 0; r < rows && !differed; r++)
            if (!fbits_eq(s_y0[r], s_y1[r]))
                differed = 1;
        c->r->rows_checked += (uint32_t)rows;
    }
    if (!differed)
        fail(c, E8K_FLAGS, 0, ST_FLAGS_DRAWS);
    c->r->cases_run++;
}

#ifndef E8_LLM_SCALAR_ONLY

static int act_compare(st_ctx *c, int n, uint32_t detail)
{
    float sr, sm;
    e8_ref_quantize_act(s_x, n, s_xqr, &sr);
    e8_mve_quantize_act(s_x, n, s_xqb, &sm);
    if (!fbits_eq(sr, sm)) {
        fail_row(c, E8K_ACT, 0, detail);
        return 0;
    }
    for (int j = 0; j < n; j++)
        if (s_xqr[j] != s_xqb[j]) {
            fail_row(c, E8K_ACT, (uint32_t)j, detail);
            return 0;
        }
    c->r->rows_checked += (uint32_t)n;
    return 1;
}

static void case_act(st_ctx *c)
{
    for (int n = 1; n <= ST_MAX_COLS; n++) {
        mk_x(c, n);
        if (!act_compare(c, n, (uint32_t)n))
            return;
    }
    /* exact ties: xmax 127 makes inv 1, so k + 0.5 is decided by the rounding mode alone */
    for (int trial = 0; trial < 8; trial++) {
        int n = 8 + (int)(rnd(c) % (ST_MAX_COLS - 8));
        s_x[0] = 127.0f;
        for (int j = 1; j < n; j++)
            s_x[j] = (float)((int)(rnd(c) % 253u) - 126) + 0.5f;
        if (!act_compare(c, n, 0x11E5u))
            return;
    }
    /* saturation */
    for (int trial = 0; trial < 4; trial++) {
        int n = 8 + (int)(rnd(c) % (ST_MAX_COLS - 8));
        for (int j = 0; j < n; j++)
            s_x[j] = rndf(c) * 1e6f;
        s_x[rnd(c) % (uint32_t)n] = -1e30f;
        if (!act_compare(c, n, 0x5A7u))
            return;
    }
    /* vectors at or below the 1e-8 floor */
    static const float tiny[4] = { 0.0f, 1e-30f, 1e-45f, -0.0f };
    for (unsigned k = 0; k < 4; k++)
        for (int n = 1; n <= 33; n++) {
            for (int j = 0; j < n; j++)
                s_x[j] = (j & 1) ? -tiny[k] : tiny[k];
            if (!act_compare(c, n, 0x71E0u + k))
                return;
        }
    c->r->cases_run++;
}

static void case_prep(st_ctx *c)
{
    for (int cols = 1; cols <= ST_MAX_COLS; cols++) {
        for (int j = 0; j < cols; j++)
            s_xqr[j] = (int8_t)((int)(rnd(c) % 255u) - 127);
        int32_t sumx = e8_mve_prep_act(s_xqr, cols, s_a.xe, s_a.xo);
        int32_t want = 0;
        for (int j = 0; j < cols; j++)
            want += s_xqr[j];
        if (sumx != want) {
            fail_row(c, E8K_PREP, 0, (uint32_t)cols);
            return;
        }
        for (int j = 0; j < cols; j++) {
            int8_t got = (j & 1) ? s_a.xo[j >> 1] : s_a.xe[j >> 1];
            if (got != s_xqr[j]) {
                fail_row(c, E8K_PREP, (uint32_t)j, (uint32_t)cols);
                return;
            }
        }
        if ((cols & 1) && s_a.xo[cols >> 1] != 0) {
            fail_row(c, E8K_PREP, (uint32_t)cols, (uint32_t)cols);
            return;
        }
        c->r->rows_checked += (uint32_t)cols;
    }
    c->r->cases_run++;
}

static void act_load(const float *x, int cols)
{
    e8_ref_quantize_act(x, cols, s_a.xq, &s_a.x_scale);
    s_a.cols = cols;
    s_a.sumx = e8_mve_prep_act(s_a.xq, cols, s_a.xe, s_a.xo);
}

static int32_t ref_dot(const QT *t, int r, const int8_t *xq)
{
    const uint8_t *row = t->codes + (size_t)r * t->row_bytes;
    int32_t g = 0;
    for (int j = 0; j < t->cols; j++) {
        uint8_t byte = row[j >> 1];
        int code = (j & 1) ? (byte >> 4) : (byte & 0xF);
        g += (code - 8) * (int)xq[j];
    }
    return g;
}

static void case_q4(st_ctx *c)
{
    for (int trial = 0; trial < 24; trial++) {
        int cols = 1 + (int)(rnd(c) % ST_MAX_COLS);
        int rows = 1 + (int)(rnd(c) % ST_MAX_ROWS);
        QT t;
        mk_qt(c, &t, rows, cols);
        mk_x(c, cols);
        act_load(s_x, cols);
        e8_ref_matvec_q8_range(&t, s_a.xq, s_a.x_scale, s_y0, 0, rows);

        for (int r = 0; r < rows; r++) {
            int32_t g = e8_mve_dot_q4_i8(t.codes + (size_t)r * t.row_bytes, t.row_bytes,
                                         s_a.xe, s_a.xo, s_a.sumx);
            if (g != ref_dot(&t, r, s_a.xq)) {
                fail_row(c, E8K_Q4, (uint32_t)r, (uint32_t)cols);
                return;
            }
        }
        e8_mve_matvec_q4_range(&t, &s_a, NULL, s_y1, 0, rows);
        if (!rows_equal(c, E8K_Q4, rows, (uint32_t)cols))
            return;
        for (int r = 0; r < rows; r++)
            s_fs[r] = e8_ref_half2float(s_scales[r]);
        e8_mve_matvec_q4_range(&t, &s_a, s_fs, s_y1, 0, rows);
        if (!rows_equal(c, E8K_Q4, rows, 0x100u | (uint32_t)cols))
            return;
    }
    c->r->cases_run++;
}

static int q8_compare(st_ctx *c, const QT *t, uint32_t detail)
{
    act_load(s_x, t->cols);
    matvec_i8_range(t, s_a.xq, s_a.x_scale, s_y0, 0, t->rows);
    e8_mve_matvec_i8_range(t, &s_a, s_y1, 0, t->rows);
    return rows_equal(c, E8K_Q8, t->rows, detail);
}

static void case_q8(st_ctx *c)
{
    static const int widths[] = { 96, 128, 66 };
    for (int trial = 0; trial < 18; trial++) {
        int cols = trial < 6 ? widths[trial % 3] : 1 + (int)(rnd(c) % ST_MAX_COLS);
        int rows = 1 + (int)(rnd(c) % ST_MAX_ROWS);
        QT t;
        mk_qt(c, &t, rows, cols);
        llm_stage_int8(&t, s_stage);
        mk_x(c, cols);
        if (!q8_compare(c, &t, (uint32_t)cols))
            return;
    }
    c->r->cases_run++;
}

static void real_q8(st_ctx *c, const QT *t, uint32_t idx)
{
    if (!t->w8 || t->n_groups != 1 || t->cols > ST_MAX_COLS)
        return;
    mk_x(c, t->cols);
    for (int r0 = 0; r0 < t->rows; r0 += ST_MAX_ROWS) {
        int n = t->rows - r0 < ST_MAX_ROWS ? t->rows - r0 : ST_MAX_ROWS;
        QT v = qt_view(t, r0, n);
        if (!q8_compare(c, &v, (idx << 16) | (uint32_t)r0))
            return;
    }
}

static void case_real(st_ctx *c, const Model *m)
{
    const QT *head = &m->out_head;
    if (head->n_groups == 1 && head->cols <= ST_MAX_COLS) {
        mk_x(c, head->cols);
        act_load(s_x, head->cols);
        for (int r0 = 0; r0 < head->rows; r0 += ST_MAX_ROWS) {
            int n = head->rows - r0 < ST_MAX_ROWS ? head->rows - r0 : ST_MAX_ROWS;
            QT v = qt_view(head, r0, n);
            e8_ref_matvec_q8_range(&v, s_a.xq, s_a.x_scale, s_y0, 0, n);
            e8_mve_matvec_q4_range(&v, &s_a, NULL, s_y1, 0, n);
            if (!rows_equal(c, E8K_Q4, n, (uint32_t)r0))
                return;
        }
    }

    real_q8(c, &m->ple_model_proj, 0);
    for (int l = 0; l < m->c.n_layers; l++) {
        const QT *ts[7] = { &m->qkv[l], &m->attn_proj[l], &m->gate[l], &m->up[l],
                            &m->down[l], &m->ple_gate[l], &m->ple_proj[l] };
        for (int i = 0; i < 7; i++) {
            real_q8(c, ts[i], (uint32_t)(1 + l * 7 + i));
            if (c->r->cases_bad)
                return;
        }
    }
    c->r->cases_run++;
}

#endif

void e8_selftest_run(e8_selftest_result *r, const Model *m, uint32_t seed)
{
    st_ctx c;

    memset(r, 0, sizeof(*r));
    c.r = r;
    c.rng = seed ? seed : 0x8E11C0DEu;

    case_h2f(&c);
    case_refxfer(&c);
    case_flags(&c);
#ifndef E8_LLM_SCALAR_ONLY
    case_act(&c);
    case_prep(&c);
    case_q4(&c);
    case_q8(&c);
    if (m)
        case_real(&c, m);
#else
    (void)m;
#endif
}
