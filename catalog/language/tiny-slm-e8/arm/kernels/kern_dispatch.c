/* Copyright © 2026 Analog Devices, Inc. */
/* Model::layer_matvec, the MVE kill switch, the shared activation block and the kernel
 * microbenchmarks. Strict FP: the scalar fallback must stay bit-exact with the host reference. */
#include "kern.h"
#include "../forward_e8.h"

/* The benchmarks time libm against the polynomial forms, so undo llm_cfg.h's mapping here. */
#undef expf
#undef erff

#define BENCH_MATH_N      4096
#define BENCH_Q8_ITERS    100
#define BENCH_Q4_ROWS     1000
#define BENCH_Q4_ITERS    10
#define BENCH_ATTN_ITERS  20

enum {
    BENCH_EXPF_LIBM = 1,
    BENCH_EXPF_POLY = 2,
    BENCH_ERFF_LIBM = 3,
    BENCH_ERFF_POLY = 4,
    BENCH_MATVEC_I8 = 5,
    BENCH_MATVEC_Q4 = 6,
    BENCH_ATTN_P200 = 9,
    BENCH_ATTN_P255 = 10,
};

int e8_kern_mve_enable = 1;

static e8_kern_act s_act;

e8_kern_act *e8_kern_act_block(void)
{
    return &s_act;
}

void slm_layer_matvec(const QT *t, const float *x, float *y)
{
#ifndef E8_LLM_SCALAR_ONLY
    if (e8_kern_mve_enable && t->w8 && t->n_groups == 1 && t->cols > 0 &&
        t->cols <= E8_KERN_MAX_COLS) {
        e8_mve_quantize_act(x, t->cols, s_act.xq, &s_act.x_scale);
        s_act.cols = t->cols;
        e8_mve_matvec_i8_range(t, &s_act, y, 0, t->rows);
        return;
    }
#endif
    e8_ref_matvec_q8(t, x, y);
}

static float s_bench_in[BENCH_MATH_N];
static float s_bench_x[E8_KERN_MAX_COLS];
static float s_bench_y[BENCH_Q4_ROWS];
static float s_bench_fs[BENCH_Q4_ROWS];

static void bench_fill(float lo, float hi, int n)
{
    uint32_t r = 0x2545F491u;
    for (int i = 0; i < n; i++) {
        r ^= r << 13;
        r ^= r >> 17;
        r ^= r << 5;
        s_bench_in[i] = lo + (hi - lo) * ((float)(r >> 8) * (1.0f / 16777216.0f));
    }
}

static uint32_t bench_unary(float (*fn)(float))
{
    volatile float sink = 0.f;
    uint64_t t0 = slm_now();
    for (int i = 0; i < BENCH_MATH_N; i++)
        sink += fn(s_bench_in[i]);
    (void)sink;
    return (uint32_t)(slm_now() - t0);
}

static void bench_skip_head(const QT *t, const float *x, float *y)
{
    (void)t;
    (void)x;
    (void)y;
}

/* Cycles of the attention bucket over the iterations (the whole step when profiling is off). */
static uint32_t bench_attention(Model *m, Scratch *s, int pos)
{
    void (*head)(const QT *, const float *, float *) = m->head_matvec;
    m->head_matvec = bench_skip_head;
#ifdef LLM_PROFILE
    uint64_t a0 = s->profile.attn_us;
#endif
    uint64_t t0 = slm_now();
    for (int i = 0; i < BENCH_ATTN_ITERS; i++)
        slm_forward(m, 1, pos, s);
    uint64_t dt = slm_now() - t0;
    m->head_matvec = head;
#ifdef LLM_PROFILE
    dt = s->profile.attn_us - a0;
#endif
    return (uint32_t)dt;
}

void slm_bench_kernels(Model *m, Scratch *s,
                       void (*put)(uint32_t id, uint32_t cycles, uint32_t iters))
{
    bench_fill(-8.f, 0.f, BENCH_MATH_N);
    put(BENCH_EXPF_LIBM, bench_unary(expf), BENCH_MATH_N);
    put(BENCH_EXPF_POLY, bench_unary(slm_expf), BENCH_MATH_N);
    bench_fill(-4.f, 4.f, BENCH_MATH_N);
    put(BENCH_ERFF_LIBM, bench_unary(erff), BENCH_MATH_N);
    put(BENCH_ERFF_POLY, bench_unary(slm_erff), BENCH_MATH_N);

    bench_fill(-2.f, 2.f, E8_KERN_MAX_COLS);
    for (int i = 0; i < E8_KERN_MAX_COLS; i++)
        s_bench_x[i] = s_bench_in[i];

    const QT *qkv = &m->qkv[0];
    uint32_t cyc = 0;
    if (qkv->w8) {
        uint64_t t0 = slm_now();
        for (int i = 0; i < BENCH_Q8_ITERS; i++) {
#ifndef E8_LLM_SCALAR_ONLY
            e8_mve_quantize_act(s_bench_x, qkv->cols, s_act.xq, &s_act.x_scale);
            e8_mve_matvec_i8_range(qkv, &s_act, s->qkv, 0, qkv->rows);
#else
            e8_ref_matvec_q8(qkv, s_bench_x, s->qkv);
#endif
        }
        cyc = (uint32_t)(slm_now() - t0);
    }
    put(BENCH_MATVEC_I8, cyc, BENCH_Q8_ITERS);

    const QT *head = &m->out_head;
    int rows = head->rows < BENCH_Q4_ROWS ? head->rows : BENCH_Q4_ROWS;
    for (int r = 0; r < rows; r++)
        s_bench_fs[r] = half2float(head->scales[r]);
    uint64_t t0 = slm_now();
    for (int i = 0; i < BENCH_Q4_ITERS; i++) {
#ifndef E8_LLM_SCALAR_ONLY
        e8_mve_quantize_act(s_bench_x, head->cols, s_act.xq, &s_act.x_scale);
        s_act.sumx = e8_mve_prep_act(s_act.xq, head->cols, s_act.xe, s_act.xo);
        e8_mve_matvec_q4_range(head, &s_act, s_bench_fs, s_bench_y, 0, rows);
#else
        e8_ref_quantize_act(s_bench_x, head->cols, s_act.xq, &s_act.x_scale);
        e8_ref_matvec_q8_range(head, s_act.xq, s_act.x_scale, s_bench_y, 0, rows);
#endif
    }
    put(BENCH_MATVEC_Q4, (uint32_t)(slm_now() - t0), (uint32_t)(rows * BENCH_Q4_ITERS));

    put(BENCH_ATTN_P200, bench_attention(m, s, 200), BENCH_ATTN_ITERS);
    put(BENCH_ATTN_P255, bench_attention(m, s, m->c.seq_len - 1), BENCH_ATTN_ITERS);
}
