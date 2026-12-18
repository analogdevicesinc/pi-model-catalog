/* Copyright © 2026 Analog Devices, Inc. */
/* Helium kernels, their strict-FP scalar references, the layer matvec hook and the boot self-test.
 * The int8 and int4 matvecs are bit-exact against llm.h: the per-row int32 dot may be reordered
 * freely (|dot| <= 1016 * cols), and with one group per row the fp32 epilogue is the same
 * expression. E8_LLM_SCALAR_ONLY compiles no Helium; E8_MVE_MODEL runs the Helium source on a
 * host through kern_mve_shim.h. */
#ifndef E8_KERN_H
#define E8_KERN_H

#ifndef E8_LLM_CORE_HEADER
#define E8_LLM_CORE_HEADER "../llm_cfg.h"
#endif
#include E8_LLM_CORE_HEADER

#include <stddef.h>
#include <stdint.h>

#define E8_KERN_MAX_COLS 1024

typedef struct {
    int8_t  xq[E8_KERN_MAX_COLS];
    int8_t  xe[E8_KERN_MAX_COLS / 2 + 16];   /* xq at even columns (low nibble partners) */
    int8_t  xo[E8_KERN_MAX_COLS / 2 + 16];   /* xq at odd columns (high nibble partners) */
    float   x_scale;
    int32_t sumx;
    int32_t cols;
} e8_kern_act;

/* scalar reference (kern_ref.c, strict FP) */
void  e8_ref_quantize_act(const float *x, int n, int8_t *xq, float *x_scale);
void  e8_ref_matvec_q8_range(const QT *t, const int8_t *xq, float x_scale, float *y,
                             int row_begin, int row_end);
void  e8_ref_matvec_q8(const QT *t, const float *x, float *y);
float e8_ref_half2float(uint16_t h);
/* the same source under fast math; only the E8K_FLAGS case calls these */
void  e8_ref_quantize_act_fm(const float *x, int n, int8_t *xq, float *x_scale);
void  e8_ref_matvec_q8_range_fm(const QT *t, const int8_t *xq, float x_scale, float *y,
                                int row_begin, int row_end);
extern const int e8_ref_fastmath_twin;   /* 0 when the compiler ignores the fast-math pragma */

/* Helium */
void    e8_mve_quantize_act(const float *x, int n, int8_t *xq, float *x_scale);
int32_t e8_mve_prep_act(const int8_t *xq, int cols, int8_t *xe, int8_t *xo);
int32_t e8_mve_dot_q4_i8(const uint8_t *row, int row_bytes, const int8_t *xe, const int8_t *xo,
                         int32_t sumx);
void    e8_mve_matvec_q4_range(const QT *t, const e8_kern_act *a, const float *fscale, float *y,
                               int row_begin, int row_end);
/* over t->w8, t->scale8 (one group per row): y[r] = (0.f + (float)acc * t->scale8[r]) * x_scale */
void    e8_mve_matvec_i8_range(const QT *t, const e8_kern_act *a, float *y, int row_begin,
                               int row_end);

/* attention rows (kern_attn.c): one K or V row of H * Dh floats */
void    e8_mve_qk_row(const float *q, const float *krow, float *scores_h, int H, int Dh);
void    e8_mve_av_row(const float *w_h, const float *vrow, float *acc, int H, int Dh);

/* dispatch (kern_dispatch.c) */
extern int   e8_kern_mve_enable;
e8_kern_act *e8_kern_act_block(void);
void     slm_layer_matvec(const QT *t, const float *x, float *y);

/* Kernel microbenchmarks, ids 1..6, 9 and 10, through `put`; the bundled application does not call it */
void slm_bench_kernels(Model *m, Scratch *s,
                       void (*put)(uint32_t id, uint32_t cycles, uint32_t iters));

/* self-test (kern_selftest.c) */
typedef struct {
    uint32_t rows_checked, rows_bad, cases_run, cases_bad;
    uint32_t first_bad_kern, first_bad_row, first_bad_detail;
} e8_selftest_result;
void e8_selftest_run(e8_selftest_result *r, const Model *m, uint32_t seed);
enum {
    E8K_NONE = 0, E8K_ACT, E8K_PREP, E8K_Q4, E8K_Q8, E8K_H2F, E8K_FLAGS, E8K_REFXFER, E8K_COUNT
};

#endif
