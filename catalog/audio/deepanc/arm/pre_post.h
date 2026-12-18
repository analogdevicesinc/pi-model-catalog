/* Copyright © 2026 Analog Devices, Inc. */
#ifndef DEEPANC_PRE_POST_H
#define DEEPANC_PRE_POST_H

#include <stdint.h>

/*
 * DeepANC -- persistent state threaded through every hop.
 *
 * A hop is 16 samples (1 ms at 16 kHz). The NN graph is static-shape
 * over that block, but its recurrent state (conv tap history + GRU
 * hidden) has to live outside the .pte so successive calls see each
 * other. The three state tensors below match the export's I/O contract.
 */

#define DEEPANC_SR       16000
#define DEEPANC_HOP      16       /* samples per block = 1 ms   */
#define DEEPANC_HIDDEN   160      /* GRU hidden width           */
#define DEEPANC_CONV_CH  32       /* conv feature map width     */
#define DEEPANC_CONV_TAPS 2       /* causal conv needs 2 past samples */

typedef struct {
    float conv_state[DEEPANC_CONV_TAPS];  /* last 2 ref-mic samples */
    float gru_state[DEEPANC_HIDDEN];      /* GRU hidden state       */
} deepanc_ctx_t;

void deepanc_ctx_init(deepanc_ctx_t *ctx);

#endif
