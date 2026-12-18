/* Copyright © 2026 Analog Devices, Inc. */
/*
 * VQ-BeT observation front-end.
 *
 * No STFT, no mel: the transformer takes a (VQBET_SEQ_LEN, VQBET_OBS_DIM)
 * observation window, exactly the window the Python demo feeds (python/demo.py
 * via load_scenario()). The observation standardisation lives inside the
 * exported graph, so the front-end hands over native units. preprocess_sample() reproduces that
 * identity by seeding from the baked bundled demo window so the device model
 * input equals the Python model input value-for-value.
 */
#include "pre_post.h"

#include <stdio.h>
#include <string.h>

/* Baked demo observation window (the final 8 steps of input/pick_block.npz),
 * (VQBET_SEQ_LEN, VQBET_OBS_DIM) row-major float32 -- the last of the windows
 * the Python demo feeds across that demonstration. */
extern const float    vq_bet_obs[VQBET_INPUT_LEN];
extern const unsigned vq_bet_obs_t;
extern const unsigned vq_bet_obs_dim;

void preprocess_sample(float *input, int len) {
    if (input == NULL || len <= 0) {
        return;
    }
    /* Identity preprocessing: copy the baked demo observation window into the
     * model-input buffer. On a real board this is replaced by a live
     * (VQBET_SEQ_LEN, VQBET_OBS_DIM) observation capture (same units, no
     * scaling). */
    int n = (int)VQBET_INPUT_LEN;
    if (n > len) {
        n = len;
    }
    memcpy(input, vq_bet_obs, (size_t)n * sizeof(float));
    if (len > n) {
        memset(input + n, 0, (size_t)(len - n) * sizeof(float));
    }
}

void postprocess_result(const float *output, int len) {
    /* (VQBET_SEQ_LEN, VQBET_ACT_DIM) predicted continuous action sequence. */
    for (int i = 0; i < len; i++) {
        printf("output[%d] = %.4f\n", i, (double)output[i]);
    }
}
