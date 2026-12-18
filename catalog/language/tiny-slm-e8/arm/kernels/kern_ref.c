/* Copyright © 2026 Analog Devices, Inc. */
/* Strict-FP scalar references for the Helium kernels. The fast-math twins exist only so the
 * E8K_FLAGS self-test case can prove the strict flags reached this file. */
#include "kern.h"

#include <math.h>
#include <string.h>

#define E8REF(name) e8_ref_##name
#include "kern_ref_body.inc"
#undef E8REF

void e8_ref_matvec_q8(const QT *t, const float *x, float *y)
{
    static int8_t xq[LLM_Q8_MAX_INPUT];
    float xs;
    e8_ref_quantize_act(x, t->cols, xq, &xs);
    e8_ref_matvec_q8_range(t, xq, xs, y, 0, t->rows);
}

float e8_ref_half2float(uint16_t h)
{
    return half2float(h);
}

/* Only GCC honours the optimize pragma; elsewhere the twin is a plain copy and the case is
 * skipped. */
#if defined(__GNUC__) && !defined(__clang__)
const int e8_ref_fastmath_twin = 1;
#pragma GCC push_options
#pragma GCC optimize ("O3", "fast-math")
#define E8REF(name) e8_ref_##name##_fm
#include "kern_ref_body.inc"
#undef E8REF
#pragma GCC pop_options
#else
const int e8_ref_fastmath_twin = 0;
#define E8REF(name) e8_ref_##name##_fm
#include "kern_ref_body.inc"
#undef E8REF
#endif
