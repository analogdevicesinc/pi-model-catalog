/*
 * PrNet pre/post. Input is a per-satellite 6-feature vector; the network
 * emits a single pseudorange bias in metres. Feature normalization is inside
 * the model graph, so preprocessing is an identity copy and post-processing
 * subtracts the predicted bias from the measured residual (feature index 3).
 */

#include "pre_post.h"

void pn_prepare_input(const pn_sat_t *sat, float *model_in) {
    for (int i = 0; i < PN_INPUT_DIM; i++) {
        model_in[i] = sat->feat[i];
    }
}

void pn_prepare_batch(const pn_sat_t *sats, uint32_t n, float *model_in) {
    for (uint32_t r = 0; r < PN_BATCH; r++) {
        if (r < n) pn_prepare_input(&sats[r], &model_in[r * PN_INPUT_DIM]);
        else for (int i = 0; i < PN_INPUT_DIM; i++) model_in[r * PN_INPUT_DIM + i] = 0.0f;
    }
}

void pn_postprocess(const pn_sat_t *sat, const float *model_out,
                    pn_correction_t *out) {
    const float bias = model_out[0];
    out->bias_m = bias;
    out->residual_in = sat->feat[3];   /* pr_residual_m */
    out->residual_out = sat->feat[3] - bias;
}
