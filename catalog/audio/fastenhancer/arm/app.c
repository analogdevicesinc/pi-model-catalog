/*
 * FastEnhancer-S: streaming speech enhancement, one program call per 16 ms hop.
 *
 * Data flow per hop (256 samples at 16 kHz):
 *
 *    board_read_audio_hop(in, 256)          microphone block
 *    fastenhancer_pre_step(in)              -> spec (256 bins of compressed re, im)
 *    pack   input 0  = [spec | state0 | state1 | state2]   (1, 5696) float
 *    et_method_execute
 *    unpack output 0 = [mask | state0 | state1 | state2]   (1, 5696) float
 *    fastenhancer_post_step(mask) -> out    mask * spectrum, expand, irFFT, overlap-add
 *    board_write_audio_hop(out, 256)        enhanced block, one hop behind the input
 *
 * The program's boundary is one flat tensor each way: the input is the network's
 * argument list concatenated in argument order, the output its return values in
 * return order. The three new GRU states are slices of the output and are copied
 * into the context, which is what the next hop packs into the state slices of the
 * input.
 */

#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "board_hal.h"
#include "executorch_runtime.h"
#include "pre_post.h"
#ifdef E8_SAMPLE_MODE
#include "e8fw_sample.h"
#endif

extern const uint8_t  model_pte[];
extern const uint32_t model_pte_len;

/* Offsets into the flat input, in the order the network takes its arguments:
 * (spec, state0, state1, state2). */
#define FE_IFM_SPEC   0
#define FE_IFM_STATE  (FE_IFM_SPEC + FASTENHANCER_SPEC_LEN)
#define FE_IFM_LEN    (FE_IFM_STATE + FASTENHANCER_STATE_LEN)

/* Offsets into the flat output, in the order the network returns:
 * (mask, state0, state1, state2). */
#define FE_OFM_MASK   0
#define FE_OFM_STATE  (FE_OFM_MASK + FASTENHANCER_SPEC_LEN)
#define FE_OFM_LEN    (FE_OFM_STATE + FASTENHANCER_STATE_LEN)

/* Static so the per-hop stack stays flat. */
static float ifm[FE_IFM_LEN];
static float ofm[FE_OFM_LEN];
static fastenhancer_ctx_t ctx;

int main(void) {
    board_init();
    board_uart_printf("fastenhancer app\r\n");

    et_program_t *program = et_program_load(model_pte, model_pte_len);
    if (program == NULL) {
        board_uart_printf("pte load failed\r\n");
        return 1;
    }
    et_method_t *method = et_program_method(program, "forward");

    if (fastenhancer_ctx_init(&ctx) != 0) {
        board_uart_printf("stft init failed\r\n");
        return 1;
    }
    board_uart_printf("ready hop=%d sr=%d bins=%d\r\n",
                      FASTENHANCER_HOP, FASTENHANCER_SR, FASTENHANCER_N_BINS);

    float in[FASTENHANCER_HOP];
    float out[FASTENHANCER_HOP];

    while (1) {
        if (board_read_audio_hop(in, FASTENHANCER_HOP) != 0) {
            continue;
        }

        /* Analysis: the previous hop and this one, windowed, transformed,
         * compressed. The spectrum is written straight into the input slice. */
        fastenhancer_pre_step(&ctx, in, &ifm[FE_IFM_SPEC]);
        memcpy(&ifm[FE_IFM_STATE], ctx.state, sizeof(float) * FASTENHANCER_STATE_LEN);

        et_method_set_input_float(method, 0, ifm, FE_IFM_LEN);
        if (et_method_execute(method) != ET_OK) {
            board_uart_printf("exec err\r\n");
            memset(out, 0, sizeof(out));
            board_write_audio_hop(out, FASTENHANCER_HOP);
            continue;
        }
        et_method_get_output_float(method, 0, ofm, FE_OFM_LEN);

        memcpy(ctx.state, &ofm[FE_OFM_STATE], sizeof(float) * FASTENHANCER_STATE_LEN);

        /* Synthesis: mask * compressed spectrum, expand, irFFT, overlap-add. */
        fastenhancer_post_step(&ctx, &ofm[FE_OFM_MASK], out);
        board_write_audio_hop(out, FASTENHANCER_HOP);
#ifdef E8_SAMPLE_MODE
        {
            /* Sample mode: hops come from the host-written buffer and the HAL
             * ends the run after the last one. */
            static long hops;
            hops++;
            e8fw_result_printf("\"answer\":\"enhanced\",\"hops\":%ld,"
                               "\"samples_out\":%ld", hops, hops * FASTENHANCER_HOP);
        }
#endif
    }
    return 0;
}
