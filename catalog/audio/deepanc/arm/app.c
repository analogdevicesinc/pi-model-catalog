/* Copyright © 2026 Analog Devices, Inc. */
/*
 * DeepANC -- streaming feedforward active noise cancellation.
 *
 * Target: hearables on the Alif Ensemble E4 / E6 / E8. The selling point is
 * algorithmic latency. One hop = 16 samples at 16 kHz = 1 ms, and the
 * net is strictly causal, so the total algorithmic delay is the hop
 * size plus the ADC/DAC pair (about 1 ms in practice).
 *
 * The program's boundary is one flat tensor each way. The IFM is the
 * signal block followed by the two state tensors; the OFM is the
 * anti-noise block followed by the two updated state tensors. Offsets are
 * below and are the whole contract between this loop and the program.
 *
 * Data flow per hop:
 *
 *    board_read_audio_hop(ref_in, 16)          reference-mic block
 *    pack   input 0 = [ref_in | conv_state | gru_state]   (1, 178) float
 *    et_method_execute
 *    unpack output 0 = [anti_noise | conv_state | gru_state] (1, 178) float
 *    board_write_audio_hop(anti_noise, 16)      driven out to earcanal speaker
 *
 * The two state tensors are round-tripped through the .pte each hop: the
 * new-state slices of the OFM are copied into the context, and the context
 * is what the next hop packs into the state slices of the IFM. Keeping the
 * state in app.c (rather than inside the program) lets the Ethos-U and
 * XNNPACK partitioners each see a static, feed-forward graph.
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

/* Element offsets into the flat input tensor, in the order the model's
 * forward takes its arguments: (ref, conv_state, gru_state). */
#define DEEPANC_IFM_REF   0
#define DEEPANC_IFM_CONV  (DEEPANC_IFM_REF + DEEPANC_HOP)
#define DEEPANC_IFM_GRU   (DEEPANC_IFM_CONV + DEEPANC_CONV_TAPS)
#define DEEPANC_IFM_LEN   (DEEPANC_IFM_GRU + DEEPANC_HIDDEN)

/* Element offsets into the flat output tensor, in the order the model
 * returns: (anti_noise, conv_state, gru_state). */
#define DEEPANC_OFM_ANTI  0
#define DEEPANC_OFM_CONV  (DEEPANC_OFM_ANTI + DEEPANC_HOP)
#define DEEPANC_OFM_GRU   (DEEPANC_OFM_CONV + DEEPANC_CONV_TAPS)
#define DEEPANC_OFM_LEN   (DEEPANC_OFM_GRU + DEEPANC_HIDDEN)

/* Static so the per-hop stack stays flat. */
static float ifm[DEEPANC_IFM_LEN];
static float ofm[DEEPANC_OFM_LEN];

int main(void) {
    board_init();
    board_uart_printf("deepanc v0.1 app\r\n");

    et_program_t *program = et_program_load(model_pte, model_pte_len);
    if (program == NULL) {
        board_uart_printf("pte load failed\r\n");
        return 1;
    }
    et_method_t *method = et_program_method(program, "forward");

    static deepanc_ctx_t ctx;
    deepanc_ctx_init(&ctx);
    board_uart_printf("ready hop=%d sr=%d hidden=%d\r\n",
                      DEEPANC_HOP, DEEPANC_SR, DEEPANC_HIDDEN);

    float ref_in[DEEPANC_HOP];
    float anti_noise[DEEPANC_HOP];

    while (1) {
        if (board_read_audio_hop(ref_in, DEEPANC_HOP) != 0) {
            continue;
        }

        memcpy(&ifm[DEEPANC_IFM_REF], ref_in,
               sizeof(float) * DEEPANC_HOP);
        memcpy(&ifm[DEEPANC_IFM_CONV], ctx.conv_state,
               sizeof(float) * DEEPANC_CONV_TAPS);
        memcpy(&ifm[DEEPANC_IFM_GRU], ctx.gru_state,
               sizeof(float) * DEEPANC_HIDDEN);

        et_method_set_input_float(method, 0, ifm, DEEPANC_IFM_LEN);

        if (et_method_execute(method) != ET_OK) {
            board_uart_printf("exec err\r\n");
            memset(anti_noise, 0, sizeof(anti_noise));
            board_write_audio_hop(anti_noise, DEEPANC_HOP);
            continue;
        }

        et_method_get_output_float(method, 0, ofm, DEEPANC_OFM_LEN);

        memcpy(anti_noise, &ofm[DEEPANC_OFM_ANTI],
               sizeof(float) * DEEPANC_HOP);
        memcpy(ctx.conv_state, &ofm[DEEPANC_OFM_CONV],
               sizeof(float) * DEEPANC_CONV_TAPS);
        memcpy(ctx.gru_state, &ofm[DEEPANC_OFM_GRU],
               sizeof(float) * DEEPANC_HIDDEN);

        board_write_audio_hop(anti_noise, DEEPANC_HOP);
#ifdef E8_SAMPLE_MODE
        {
            /* Sample mode: the reference-mic hops come from the host-written
             * buffer, the anti-noise goes to the output buffer, and the HAL
             * ends the run after the last hop. */
            static long hops;
            hops++;
            e8fw_result_printf("\"answer\":\"anti_noise\",\"hops\":%ld,"
                               "\"samples_out\":%ld", hops, hops * DEEPANC_HOP);
        }
#endif
    }
    return 0;
}
