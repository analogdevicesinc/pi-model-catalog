/* Copyright © 2026 Analog Devices, Inc. */
/* See pre_post.h. Both functions delegate: no arithmetic is reimplemented here. */

#include <stddef.h>

#include "pre_post.h"

int slm_pre_room_to_generate(int n_prompt, int seq_len)
{
    if (n_prompt <= 0 || seq_len <= 0) return 0;
    if (n_prompt >= seq_len) return 0;
    return seq_len - n_prompt;
}

int32_t slm_post_token_from_logits(const float *logits, int n,
                                   const slm_sample_params *p, slm_rng *rng,
                                   float *top1, float *gap)
{
    slm_cand cand[SLM_NCAND];
    int ncand;

    if (logits == NULL || n <= 0 || p == NULL) return -1;

    /* The selection is the same one the Cortex-M55 head performs: the top
     * SLM_NCAND rows by logit, ties to the lower id, so a greedy pick and a
     * sampled pick read the same ordering. */
    ncand = slm_topn_dense(logits, n, SLM_NCAND, cand);
    if (ncand <= 0) return -1;

    /* slm_sample sorts in place and writes top1 and gap after sorting, so the
     * margin it reports is against the true runner-up and not against whatever
     * happened to be adjacent beforehand. */
    return slm_sample(cand, ncand, p, rng, top1, gap);
}
