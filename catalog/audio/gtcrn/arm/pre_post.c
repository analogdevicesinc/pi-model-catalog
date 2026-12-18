/*
 * DSP glue for GTCRN: the STFT front end and the masked iSTFT back end around
 * the Ethos-U program. Mirrors python/demo.py: 512-point FFT, 256 hop,
 * sqrt-Hann window, and the complex ratio mask of python/model.py's Mask.
 */

#include "pre_post.h"

#include <math.h>
#include <string.h>

void gtcrn_pre_init(gtcrn_ctx_t *ctx, float *ifm) {
    stft_init(&ctx->stft);
    memset(ctx->real, 0, sizeof(ctx->real));
    memset(ctx->imag, 0, sizeof(ctx->imag));
    memset(ifm, 0, sizeof(float) * GTCRN_IFM_LEN);   /* all caches and states start at zero */
}

void gtcrn_pre_step(gtcrn_ctx_t *ctx, const float *audio_in_hop, float *ifm) {
    stft_forward(&ctx->stft, audio_in_hop, ctx->real, ctx->imag);
    for (int k = 0; k < GTCRN_BINS; k++) {
        float re = ctx->real[k], im = ctx->imag[k];
        ifm[k]                  = sqrtf(re * re + im * im + 1e-12f);
        ifm[GTCRN_BINS + k]     = re;
        ifm[2 * GTCRN_BINS + k] = im;
    }
}

void gtcrn_carry_state(const float *ofm, float *ifm) {
    memcpy(&ifm[GTCRN_IFM_STATE], &ofm[GTCRN_OFM_STATE], sizeof(float) * GTCRN_STATE_LEN);
}

void gtcrn_post_step(gtcrn_ctx_t *ctx, const float *ofm, float *audio_out_hop) {
    const float *mr = &ofm[0];
    const float *mi = &ofm[GTCRN_BINS];
    float out_r[GTCRN_BINS];
    float out_i[GTCRN_BINS];
    for (int k = 0; k < GTCRN_BINS; k++) {
        out_r[k] = ctx->real[k] * mr[k] - ctx->imag[k] * mi[k];
        out_i[k] = ctx->imag[k] * mr[k] + ctx->real[k] * mi[k];
    }
    istft_inverse(&ctx->stft, out_r, out_i, audio_out_hop);
}
