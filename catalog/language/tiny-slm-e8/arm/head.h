/* Copyright © 2026 Analog Devices, Inc. */
/* Output head engines. Both produce a sorted candidate list for the sampler.
 * M55: exact int4 matvec over every row, then the top SLM_NCAND by logit.
 * U85: coarse int8 logits for every row on the Ethos-U85, then rows picked out of them and
 * refined exactly on the Cortex-M55 with the M55 engine's arithmetic. The rows depend on what the
 * sampler will read. Greedy refines the rows within SLM_HEAD_MARGIN coarse LSB of the maximum,
 * the set the exact argmax is guaranteed to be in. A sampling request with top_k in
 * [1, SLM_NCAND) refines the rows within the margin of the k-th largest coarse value, which holds
 * the exact top k, and hands the sampler exactly those k (two when k is 1, for an exact gap); the
 * sampler reads no further. Any other sampling request refines the top SLM_NCAND rows by coarse
 * value. */
#ifndef SLM_HEAD_H
#define SLM_HEAD_H

#include "llm_cfg.h"
#include "sample.h"

#define SLM_HEAD_M55 1
#define SLM_HEAD_U85 2
#define SLM_HEAD_MARGIN  6          /* coarse LSB margin for the guaranteed set */
#define SLM_HEAD_MAX_SET 4096       /* |A| above this runs the M55 engine for the token */
#define SLM_HEAD_GREEDY_SET 64      /* greedy candidates above this run the M55 engine */
#define SLM_HEAD_TOPK_SET 1024      /* top-k candidates above this take the SLM_NCAND selection */

/* Options above the engine byte of slm_head_select's `requested`. Every bit clear selects the
 * default path, which the bundled application uses. */
#define SLM_HEAD_ENGINE_MASK  0x000000FFu
#define SLM_HEAD_OPT_TOPN     0x00000100u  /* refine the top SLM_NCAND rows on every request */

typedef struct {
    int      engine;               /* engine in force for the current request */
    int      opts;                 /* SLM_HEAD_OPT_* in force for the current request */
    int      greedy;               /* 1 when the request's temperature is zero */
    int      top_k;                /* the request's top_k, 0 when off */
    int      u85_ok;               /* 1 when the U85 path initialised and passed its vector test */
    int      skip;                 /* 1 during prefill positions that need no logits */
    int      ncand;                /* candidates produced by the last call */
    slm_cand cand[SLM_NCAND];      /* sorted by logit descending on both engines */
    uint32_t last_set_size;        /* rows refined by the last U85 call (diagnostic) */
    uint32_t fallbacks;            /* tokens that left their selection: a greedy or SLM_NCAND
                                      overrun runs the M55 engine, a top-k overrun the SLM_NCAND
                                      selection */
    uint32_t npu_cycles;           /* NPU PMU cycles of the last invocation (0 when PMU off) */
} slm_head;
extern slm_head g_head;

/* Build the fp32 scale table and, when a head blob is present and SLM_HAVE_U85, allocate the U85
 * arena in SRAM, initialise the NPU (once per boot: slm_npu_init is idempotent) and run the vector
 * test, which also checks the Helium selection kernels against their scalar twins. The blob must
 * sit in on-chip SRAM: the NPU reads its command stream and weights in place. Fills the ST_NPU_*
 * status words. Returns 0; U85 failure is not an error (u85_ok = 0). */
int  slm_head_init(Model *m, const uint8_t *head_blob, uint32_t head_len,
                   void *(*alloc_sram)(size_t));
/* Model::head_matvec. Produces g_head.cand/ncand; on the M55 engine y receives all t->rows logits;
 * on the U85 engine y is untouched. Returns immediately when g_head.skip. */
void slm_head_matvec(const QT *t, const float *x, float *y);
/* Start of a request. In `requested` the low byte is 0 for auto,
 * SLM_HEAD_M55 or SLM_HEAD_U85, the rest are SLM_HEAD_OPT_*. `greedy` is 1 when the request's
 * temperature is zero and `top_k` is the request's, because the head has to choose its selection
 * before the sampler runs. Returns the engine. */
int  slm_head_select(int requested, int greedy, int top_k);
/* Microbenchmarks of the head on its boot test vector, ids 7, 8 and 12 to 16, through `put`;
 * the bundled application does not call it. */
void slm_bench_npu(void (*put)(uint32_t id, uint32_t cycles, uint32_t iters));

#endif
