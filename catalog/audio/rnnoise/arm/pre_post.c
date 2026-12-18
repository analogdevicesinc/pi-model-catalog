/* Copyright © 2026 Analog Devices, Inc. */
#include "pre_post.h"

#include <string.h>

#include "rnnoise_npu.h"

void rnnoise_ctx_init(rnnoise_ctx_t *ctx)
{
    rnnoise_dsp_init(&ctx->dsp);
    memset(ctx->ifm, 0, sizeof(ctx->ifm));
    memcpy(&ctx->ifm[RNNOISE_IFM_CONV2_HIST], rnnoise_conv1_rest,
           sizeof(rnnoise_conv1_rest));
    memcpy(&ctx->ifm[RNNOISE_IFM_CONV2_HIST + RNNOISE_CONV1_SIZE],
           rnnoise_conv1_rest, sizeof(rnnoise_conv1_rest));
}

int rnnoise_frame_analyse(rnnoise_ctx_t *ctx, const float *pcm)
{
    float features[RNNOISE_FEAT_DIM];
    float *newest = &ctx->ifm[RNNOISE_IFM_CONV2_HIST - RNNOISE_FEAT_DIM];
    int silent = rnnoise_dsp_analyse(&ctx->dsp, pcm, features);
    if (silent) {
        return 1;
    }
    /* Slide the window one frame older and append this frame, so the newest
     * frame is always the last of the three. */
    memmove(&ctx->ifm[RNNOISE_IFM_FRAMES],
            &ctx->ifm[RNNOISE_IFM_FRAMES + RNNOISE_FEAT_DIM],
            sizeof(float) * (RNNOISE_CTX_FRAMES - 1) * RNNOISE_FEAT_DIM);
    for (int i = 0; i < RNNOISE_FEAT_DIM; ++i) {
        newest[i] = features[i] * rnnoise_feat_inv_scale[i];
    }
    return 0;
}

void rnnoise_frame_apply(rnnoise_ctx_t *ctx, const float *ofm, float *vad)
{
    rnnoise_dsp_apply_gains(&ctx->dsp, &ofm[RNNOISE_OFM_GAINS]);
    if (vad != NULL) {
        *vad = ofm[RNNOISE_OFM_VAD];
    }
    /* The recurrence, as a copy: this hop's states are the next hop's inputs. */
    memcpy(&ctx->ifm[RNNOISE_IFM_STATE], &ofm[RNNOISE_OFM_STATE],
           sizeof(float) * RNNOISE_STATE_LEN);
}

void rnnoise_frame_synthesise(rnnoise_ctx_t *ctx, float *pcm_out)
{
    rnnoise_dsp_synthesise(&ctx->dsp, pcm_out);
}
