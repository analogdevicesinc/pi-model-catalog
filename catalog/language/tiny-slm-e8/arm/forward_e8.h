/* Copyright © 2026 Analog Devices, Inc. */
/* slm_forward: llm_forward with the attention block read row by row (one K and one V row read per
 * position serves all heads), a vectorised softmax and a RoPE table built at boot. */
#ifndef SLM_FORWARD_E8_H
#define SLM_FORWARD_E8_H
#include "llm_cfg.h"

/* The one default: app.c reports it in ST_CAPS and forward_e8.c compiles to it. */
#ifndef SLM_FORWARD_E8
#define SLM_FORWARD_E8 1
#endif

/* One decode or prefill step. With SLM_FORWARD_E8 = 1 this is the E8 forward below;
 * with 0 it calls llm_forward. Same Model, Scratch, KV layout and profile buckets either way. */
void slm_forward(Model *m, int token, int pos, Scratch *s);
void slm_forward_init(Model *m, void *(*alloc_dtcm)(size_t));   /* RoPE table and the scores block; no-op when SLM_FORWARD_E8 = 0 */
#endif
