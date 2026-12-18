/* Copyright © 2026 Analog Devices, Inc. */
#ifndef VQ_BET_PRE_POST_H
#define VQ_BET_PRE_POST_H

#include <stdint.h>

/* VQ-BeT (Vector-Quantized Behavior Transformer) is NOT audio: no STFT / mel.
 * The model input is a (VQBET_SEQ_LEN, VQBET_OBS_DIM) observation window; the
 * model predicts a (VQBET_SEQ_LEN, VQBET_ACT_DIM) continuous action sequence
 * (transformer -> VQ token argmax -> VQ-VAE decode).
 *
 * Preprocessing: the inference path feeds the observation window straight to
 * the model (pred = model(obs)). The Python demo runs the whole 64-step
 * demonstration as consecutive VQBET_SEQ_LEN-step windows; the window baked
 * here is the last of them, from the default bundled scenario,
 * input/pick_block.npz, which is what a device's observation ring buffer holds
 * at the end of the episode. The transformer's observation standardisation
 * lives inside the exported graph, so the front-end hands over native units.
 * preprocess_sample() here reproduces that identity: it fills the model-input
 * buffer with the baked observation window. */
#define VQBET_SEQ_LEN    8
#define VQBET_OBS_DIM    20
#define VQBET_ACT_DIM    7
#define VQBET_INPUT_LEN  (VQBET_SEQ_LEN * VQBET_OBS_DIM)   /* 160 */
#define VQBET_OUTPUT_LEN (VQBET_SEQ_LEN * VQBET_ACT_DIM)   /* 56 */

/* Fill `input` (length `len` floats) with the preprocessed model-input window.
 * The baked demo observation window is copied in (identity preprocessing). A
 * board with a live sensor replaces the baked source
 * with a live (VQBET_SEQ_LEN, VQBET_OBS_DIM) observation capture. */
void preprocess_sample(float *input, int len);

void postprocess_result(const float *output, int len);

#endif
