/* Copyright © 2026 Analog Devices, Inc. */
#ifndef SLM_SAMPLE_H
#define SLM_SAMPLE_H
#include <stdint.h>
#define SLM_NCAND 256

typedef struct { int32_t id; float logit; } slm_cand;
typedef struct { float temperature; int top_k; float top_p; } slm_sample_params;   /* temperature 0 = greedy; top_k 0 = off; top_p >= 1 = off */
typedef struct { uint32_t state; } slm_rng;

void     slm_rng_seed(slm_rng *r, uint32_t seed);       /* xorshift32; seed 0 becomes 0x9E3779B9 */
uint32_t slm_rng_u32(slm_rng *r);                       /* x ^= x<<13; x ^= x>>17; x ^= x<<5 */
float    slm_rng_unit(slm_rng *r);                      /* (u32 >> 8) * (1.0f / 16777216.0f), in [0,1) */

/* Sort c[0..n) by logit descending, ties by id ascending. Insertion sort; n <= SLM_NCAND. */
void     slm_cand_sort(slm_cand *c, int n);
/* Top `cap` of a dense logit array by value (ties by lower id). out has room for cap. Returns the count written. */
int      slm_topn_dense(const float *logits, int n, int cap, slm_cand *out);
/* Insert (id, logit) into the sorted list c[0..*n) of capacity cap, keeping the top cap (ties by lower id). */
void     slm_cand_insert(slm_cand *c, int *n, int cap, int32_t id, float logit);
/* Pick one id from c[0..n) (any order). Sorts c in place. Greedy when temperature == 0.
 * Writes *top1 = c[0].logit and *gap = c[0].logit - c[1].logit (0 when n == 1) after sorting. */
int32_t  slm_sample(slm_cand *c, int n, const slm_sample_params *p, slm_rng *rng, float *top1, float *gap);
#endif
