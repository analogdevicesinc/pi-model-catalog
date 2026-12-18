/* Copyright © 2026 Analog Devices, Inc. */
#ifndef RNNOISE_PRE_POST_H
#define RNNOISE_PRE_POST_H

#include <stdint.h>

#include "rnnoise_dsp.h"

/*
 * RNNoise v0.2 firmware boundary: the audio the codec delivers on one side,
 * the Ethos-U program's flat tensors on the other.
 *
 * Per 10 ms hop at 48 kHz (480 samples):
 *
 *   pcm[480] -> rnnoise_frame_analyse()  -> features[65]
 *               three-frame feature window + conv2 history + three GRU
 *               states -> ifm[1603]
 *               et_method_execute
 *               ofm[1441] -> gains[32], vad, new conv2 history, three new
 *               GRU states
 *            -> rnnoise_frame_synthesise() -> pcm_out[480]
 *
 * Each convolution runs once per hop over its own three-frame history, as the
 * reference C library computes it. The feature history is kept here; conv1's
 * output for the two previous hops (conv2_hist) and the three GRU states are
 * returned by the program, so the recurrence is one copy in this loop: the
 * state slice of the OFM goes straight back into the state slice of the IFM.
 * The two slices have the same layout and length, RNNOISE_STATE_LEN.
 *
 * Each feature is written into the IFM multiplied by rnnoise_feat_inv_scale
 * (rnnoise_npu.h), a fixed power of two folded into the program's conv1
 * weights, so features and states share one input range.
 *
 * The suppressor's algorithmic delay is two hops, 20 ms: one for the
 * overlap-add and one because a frame's gains are chosen after that frame's
 * own spectrum has been observed and are applied to the frame before it.
 *
 * The DSP either side of the program is rnnoise_dsp.c, which is portable C99.
 */

#define RNNOISE_HOP        RNNOISE_FRAME
#define RNNOISE_N_BANDS    RNNOISE_BANDS
#define RNNOISE_GRU_SIZE   384
#define RNNOISE_CONV1_SIZE 128
#define RNNOISE_CTX_FRAMES 3   /* conv1 and conv2 are kernel 3, valid */

/* Element offsets into the flat input tensor, in `forward` argument order:
 * (frames, conv2_hist, h1, h2, h3). */
#define RNNOISE_IFM_FRAMES     0
#define RNNOISE_IFM_CONV2_HIST (RNNOISE_CTX_FRAMES * RNNOISE_FEAT_DIM)
#define RNNOISE_IFM_GRU1       (RNNOISE_IFM_CONV2_HIST + 2 * RNNOISE_CONV1_SIZE)
#define RNNOISE_IFM_GRU2       (RNNOISE_IFM_GRU1 + RNNOISE_GRU_SIZE)
#define RNNOISE_IFM_GRU3       (RNNOISE_IFM_GRU2 + RNNOISE_GRU_SIZE)
#define RNNOISE_IFM_LEN        (RNNOISE_IFM_GRU3 + RNNOISE_GRU_SIZE)

/* Element offsets into the flat output tensor, in return order:
 * (gains, vad, conv2_hist, h1, h2, h3). */
#define RNNOISE_OFM_GAINS      0
#define RNNOISE_OFM_VAD        (RNNOISE_OFM_GAINS + RNNOISE_N_BANDS)
#define RNNOISE_OFM_CONV2_HIST (RNNOISE_OFM_VAD + 1)
#define RNNOISE_OFM_GRU1       (RNNOISE_OFM_CONV2_HIST + 2 * RNNOISE_CONV1_SIZE)
#define RNNOISE_OFM_GRU2       (RNNOISE_OFM_GRU1 + RNNOISE_GRU_SIZE)
#define RNNOISE_OFM_GRU3       (RNNOISE_OFM_GRU2 + RNNOISE_GRU_SIZE)
#define RNNOISE_OFM_LEN        (RNNOISE_OFM_GRU3 + RNNOISE_GRU_SIZE)

/* The state slice: conv2_hist then the three GRU states, same layout on
 * both sides. */
#define RNNOISE_IFM_STATE  RNNOISE_IFM_CONV2_HIST
#define RNNOISE_OFM_STATE  RNNOISE_OFM_CONV2_HIST
#define RNNOISE_STATE_LEN  (RNNOISE_IFM_LEN - RNNOISE_IFM_STATE)

typedef struct {
    rnnoise_dsp_t dsp;
    float ifm[RNNOISE_IFM_LEN];
} rnnoise_ctx_t;

/* Start a fresh stream: zero feature history and GRU states, and conv2_hist
 * at conv1's response to zero features (rnnoise_conv1_rest). */
void rnnoise_ctx_init(rnnoise_ctx_t *ctx);

/*
 * One 480-sample hop in, in int16 units: rnnoise_dsp.h's silence threshold and
 * band energies are calibrated to that scale, and a codec that delivers
 * normalized floats is scaled into it by the caller. Runs the front end, slides
 * the three-frame feature window in ctx->ifm and leaves the state slice as the
 * previous hop wrote it, so ctx->ifm is ready to hand to the program.
 *
 * Returns 1 when the frame is silence. On silence the program must NOT be run:
 * the features are meaningless, and running the network on them would drag the
 * recurrent state during a pause. Skip straight to
 * rnnoise_frame_synthesise(), which passes the audio through.
 */
int rnnoise_frame_analyse(rnnoise_ctx_t *ctx, const float *pcm);

/* Take the program's flat output: apply the 32 band gains and copy the state
 * slice (conv2_hist and the three GRU states) back into ctx->ifm. Call only when
 * rnnoise_frame_analyse() returned 0. `vad` may be NULL. */
void rnnoise_frame_apply(rnnoise_ctx_t *ctx, const float *ofm, float *vad);

/* Emit this hop's 480 output samples, in the same int16 units the hop came in
 * as, and advance the overlap-add. Always called, silence or not. */
void rnnoise_frame_synthesise(rnnoise_ctx_t *ctx, float *pcm_out);

#endif /* RNNOISE_PRE_POST_H */
