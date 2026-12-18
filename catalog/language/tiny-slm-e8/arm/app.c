/* Copyright © 2026 Analog Devices, Inc. */
/* TinyStories SLM on the Alif Ensemble E8 Cortex-M55-HP, with the output head on the Ethos-U85.
 *
 * One run continues one prompt. The host writes a request (slm_request_t below: the prompt as
 * token ids and the sampling settings) as the input, the image generates up to max_new tokens and
 * appends one slm_token_rec_t per token to the output, and the result line carries the counts and
 * cycle totals. The tokenizer runs on the host: the device takes ids and returns ids.
 *
 * Memory: weights/model.bin is region 0 of the external PSRAM and is read in place (the per-layer
 * embedding table one row per token); the hot set is copied on chip at setup. The Ethos-U85 head
 * blob, weights/head_u85.bin, is the program the image links into on-chip SRAM, and the NPU reads
 * it in place. Single-threaded with interrupts masked; nothing is allocated after setup.
 */
#include <stdint.h>
#include <string.h>

#include "board_hal.h"
#include "e8fw_mailbox.h"
#include "e8fw_internal.h"
#include "e8fw_psram.h"
#include "e8fw_sample.h"

#include "forward_e8.h"
#include "head.h"
#include "head_blob.h"
#include "kernels/kern.h"
#include "model.h"
#include "sample.h"
#include "status.h"
#include "platform/e8_mem.h"
#include "platform/e8_time.h"

#define SLM_REQ_MAGIC      0x31505354u   /* 'TSP1' */
#define SLM_REQ_STOP_EOS   1u            /* flags bit 0: end the run at the end-of-text token */
#define SLM_LANDING_BYTES  (2u * 1024u * 1024u)
#define SLM_Q16_ONE        65536.0f

/* The input: this header, then prompt_n uint16 token ids. Little-endian. */
typedef struct {
    uint32_t magic;       /* SLM_REQ_MAGIC */
    uint32_t prompt_n;    /* 1 .. SLM_MAX_CONTEXT - 1 */
    uint32_t max_new;     /* 1 .. SLM_MAX_CONTEXT - 1; clamped to the room the context leaves */
    uint32_t flags;       /* SLM_REQ_STOP_EOS */
    uint32_t temp_q16;    /* temperature x 65536; 0 is greedy */
    uint32_t top_k;       /* 0 is off */
    uint32_t top_p_q16;   /* top-p x 65536; 65536 is off */
    uint32_t seed;
} slm_request_t;

/* The output: one record per generated token. `cycles` runs from the start of the token's
 * forward pass to the end of its sampling (for the first token, only its sampling: the forward
 * pass that produced its logits is the end of the prefill). Every token after the first is also
 * one call in the mailbox's per-call counters and log: a generation step, forward pass, head and
 * sampling together. */
typedef struct {
    uint16_t id;
    uint16_t pos;
    uint32_t cycles;
} slm_token_rec_t;

_Static_assert(sizeof(slm_request_t) == 32, "request layout");
_Static_assert(sizeof(slm_token_rec_t) == 8, "token record layout");

extern const uint8_t  model_pte[];       /* weights/head_u85.bin, linked by the board build */
extern const uint32_t model_pte_len;

static slm_model g_sm;
static uint16_t g_prompt[SLM_MAX_CONTEXT];

uint64_t slm_now(void) { return e8_time_now(); }

static uint32_t sat32(uint64_t v) { return v > 0xFFFFFFFFull ? 0xFFFFFFFFu : (uint32_t)v; }

static void read_request(slm_request_t *rq)
{
    uint32_t n, fmt;
    const uint8_t *in = e8fw_input(&n, &fmt, NULL, NULL);
    if (fmt != E8FW_IN_BYTES || n < sizeof *rq) e8fw_fail(E8FW_ERR_INPUT, n, "input is not a request");
    memcpy(rq, in, sizeof *rq);
    if (rq->magic != SLM_REQ_MAGIC) e8fw_fail(E8FW_ERR_INPUT, rq->magic, "bad request magic");
    if (rq->prompt_n < 1u || rq->prompt_n >= SLM_MAX_CONTEXT || rq->max_new < 1u ||
        rq->max_new >= SLM_MAX_CONTEXT || rq->top_k > SLM_TOP_K_MAX ||
        rq->temp_q16 > SLM_TEMP_MAX_Q16 || rq->top_p_q16 > SLM_TOP_P_ONE_Q16 ||
        n < sizeof *rq + 2u * rq->prompt_n)
        e8fw_fail(E8FW_ERR_INPUT, SLM_ERR_PARAM, "request out of range");
    memcpy(g_prompt, in + sizeof *rq, 2u * rq->prompt_n);
}

/* Bind the model in PSRAM, promote the hot set, bring up both head engines and check the Helium
 * kernels. Returns 0 or a negative SLM_ERR_*. */
static int setup(void)
{
    int rc = slm_model_setup(&g_sm, e8fw_psram_region(0), e8fw_psram_regions[0].bytes);
    slm_status_put(ST_GUARD_FLAGS, g_sm.guard_flags);
    if (rc != 0) return rc;

    const slmh_hdr *h = (const slmh_hdr *)(const void *)model_pte;
    int blob_ok = model_pte_len >= SLMH_HDR_BYTES && h->magic == SLMH_MAGIC;
    slm_head_init(&g_sm.m, blob_ok ? model_pte : NULL, blob_ok ? model_pte_len : 0u,
                  e8_mem_alloc_sram);
    slm_forward_init(&g_sm.m, e8_mem_alloc_dtcm);
    if (e8_mem_failed()) return -SLM_ERR_MEM;

    e8_selftest_result st;
    e8_kern_mve_enable = 1;
    e8_selftest_run(&st, &g_sm.m, 0);
    slm_status_put(ST_SELFTEST_ROWS, st.rows_checked);
    slm_status_put(ST_SELFTEST_BAD, st.rows_bad + st.cases_bad);
    slm_status_put(ST_SELFTEST_KERN, st.first_bad_kern);
    if (st.rows_bad || st.cases_bad) e8_kern_mve_enable = 0;

    g_sm.m.layer_matvec = slm_layer_matvec;
    g_sm.m.head_matvec = slm_head_matvec;
    slm_status_put(ST_MEM_SRAM, e8_mem_hwm_sram());
    slm_status_put(ST_MEM_DTCM, e8_mem_hwm_dtcm());
    return 0;
}

static const char *reason_name(uint32_t r)
{
    switch (r) {
    case SLM_REASON_EOS: return "eos";
    case SLM_REASON_MAX_TOKENS: return "max_tokens";
    case SLM_REASON_CONTEXT: return "context";
    default: return "error";
    }
}

int main(void)
{
    slm_request_t rq;

    board_init();
    e8_time_init();
    if (e8_mem_init() != 0) e8fw_fail(E8FW_ERR_PTE_LOAD, SLM_ERR_ARENA, "arena");
    read_request(&rq);

    /* The landing buffer comes out of the SRAM arena and goes back before the model is set up. */
    uint32_t mark = e8_mem_mark_sram();
    uint8_t *landing = e8_mem_alloc_sram(SLM_LANDING_BYTES);
    if (!landing) e8fw_fail(E8FW_ERR_PTE_LOAD, SLM_ERR_MEM, "no room for the landing buffer");
    uint32_t staged = e8fw_psram_load(landing, SLM_LANDING_BYTES);
    e8_mem_release_sram(mark);

    int rc = setup();
    if (rc != 0) e8fw_fail(E8FW_ERR_PTE_LOAD, (uint32_t)-rc, "model setup failed");

    Model *m = &g_sm.m;
    Scratch *s = &g_sm.s;
    uint32_t n = rq.prompt_n, max_new = rq.max_new, clamped = 0;
    for (uint32_t i = 0; i < n; i++)
        if (g_prompt[i] >= (uint32_t)m->out_vocab) e8fw_fail(E8FW_ERR_INPUT, g_prompt[i], "token id out of range");
    if (n + max_new > SLM_MAX_CONTEXT) {
        max_new = SLM_MAX_CONTEXT - n;
        clamped = 1;
    }

    slm_sample_params params = {
        .temperature = (float)rq.temp_q16 / SLM_Q16_ONE,
        .top_k = (int)rq.top_k,
        .top_p = (float)rq.top_p_q16 / SLM_Q16_ONE,
    };
    slm_rng rng;
    slm_rng_seed(&rng, rq.seed);
    uint32_t sampling = rq.temp_q16 != 0u;
    g_head.engine = slm_head_select(0, !sampling, (int)rq.top_k);
    g_head.fallbacks = 0;
    slm_status_put(ST_HEAD_ENGINE, (uint32_t)g_head.engine);

    uint64_t t0 = e8_time_now();
    for (uint32_t i = 0; i < n; i++) {
        g_head.skip = (i != n - 1u);
        slm_forward(m, g_prompt[i], (int)i, s);
    }
    uint64_t prefill = e8_time_now() - t0;

    uint64_t t_gen = e8_time_now(), t_step = t_gen;
    uint32_t reason = SLM_REASON_MAX_TOKENS, generated = 0;
    for (uint32_t i = 0;; i++) {
        float top1, gap;
        int32_t tok = slm_sample(g_head.cand, g_head.ncand, &params, &rng, &top1, &gap);
        slm_token_rec_t rec = { (uint16_t)tok, (uint16_t)(n + i), sat32(e8_time_now() - t_step) };
        e8fw_output_append(&rec, sizeof rec, E8FW_OUT_BYTES);
        if (i > 0u) e8fw_exec_record(rec.cycles);
        generated = i + 1u;

        if ((rq.flags & SLM_REQ_STOP_EOS) && tok == SLM_EOS_ID) {
            reason = SLM_REASON_EOS;
            break;
        }
        if (i + 1u == max_new) {
            reason = clamped ? SLM_REASON_CONTEXT : SLM_REASON_MAX_TOKENS;
            break;
        }
        t_step = e8_time_now();
        slm_forward(m, tok, (int)(n + i), s);
    }
    uint64_t decode = e8_time_now() - t_gen;
    slm_status_put(ST_HEAD_FALLBACKS, g_head.fallbacks);
    slm_status_put(ST_HEAD_SET, g_head.last_set_size);

    e8fw_result_printf("\"tokens\":%lu,\"prompt_tokens\":%lu,\"reason\":\"%s\",\"prefill_cycles\":%lu,"
                       "\"decode_cycles\":%lu,\"head\":\"%s\",\"fallbacks\":%lu,\"selftest_bad\":%lu,"
                       "\"u85_test_bad\":%lu,\"psram_staged\":%lu",
                       (unsigned long)generated, (unsigned long)n, reason_name(reason),
                       (unsigned long)sat32(prefill), (unsigned long)sat32(decode),
                       g_head.engine == SLM_HEAD_U85 ? "u85" : "m55",
                       (unsigned long)g_head.fallbacks,
                       (unsigned long)slm_status_get(ST_SELFTEST_BAD),
                       (unsigned long)slm_status_get(ST_NPU_TEST_BAD), (unsigned long)staged);
    e8fw_finish();
}
