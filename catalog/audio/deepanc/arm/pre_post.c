/* Copyright © 2026 Analog Devices, Inc. */
#include "pre_post.h"
#include <string.h>

void deepanc_ctx_init(deepanc_ctx_t *ctx) {
    memset(ctx->conv_state, 0, sizeof(ctx->conv_state));
    memset(ctx->gru_state, 0, sizeof(ctx->gru_state));
}
