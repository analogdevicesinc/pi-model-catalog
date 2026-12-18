/*
 * GTCRN: streaming speech enhancement, Cortex-M55 + Ethos-U85.
 *
 * Pipeline per HOP (256 samples = 16 ms at 16 kHz):
 *   board read -> audio_in[HOP]
 *   STFT and |X| (DSP, Helium)           -> feature slice of the IFM
 *   ExecuTorch .pte, one Ethos-U delegate -> OFM = mask | new state
 *   copy the OFM's state block into the next hop's IFM
 *   mask x STFT frame, iSTFT (DSP, Helium)
 *   audio_out[HOP] -> board write
 *
 * The network's memory across frames (temporal-conv caches and GRU states)
 * lives in the IFM/OFM state block; see pre_post.h for the layout.
 */

#include <stdint.h>
#include <stdio.h>

#include "board_hal.h"
#include "executorch_runtime.h"
#include "pre_post.h"
#ifdef E8_SAMPLE_MODE
#include "e8fw_sample.h"
#endif

extern const uint8_t  model_pte[];
extern const uint32_t model_pte_len;

/* Static so the per-hop stack stays flat. */
static float ifm[GTCRN_IFM_LEN];
static float ofm[GTCRN_OFM_LEN];

int main(void) {
    board_init();
    board_uart_printf("gtcrn app\r\n");

    et_program_t *program = et_program_load(model_pte, model_pte_len);
    if (program == NULL) {
        board_uart_printf("pte load failed\r\n");
        return 1;
    }
    et_method_t *method = et_program_method(program, "forward");

    static gtcrn_ctx_t ctx;
    gtcrn_pre_init(&ctx, ifm);
    board_uart_printf("ready hop=%d bins=%d ifm=%d ofm=%d\r\n",
                      GTCRN_HOP, GTCRN_BINS, GTCRN_IFM_LEN, GTCRN_OFM_LEN);

    float audio_in[GTCRN_HOP];
    float audio_out[GTCRN_HOP];

    while (1) {
        if (board_read_audio_hop(audio_in, GTCRN_HOP) != 0) {
            continue;
        }
        gtcrn_pre_step(&ctx, audio_in, ifm);

        et_method_set_input_float(method, 0, ifm, GTCRN_IFM_LEN);
        if (et_method_execute(method) != ET_OK) {
            board_uart_printf("exec err\r\n");
            continue;
        }
        et_method_get_output_float(method, 0, ofm, GTCRN_OFM_LEN);

        gtcrn_carry_state(ofm, ifm);
        gtcrn_post_step(&ctx, ofm, audio_out);
        board_write_audio_hop(audio_out, GTCRN_HOP);
#ifdef E8_SAMPLE_MODE
        {
            /* Sample mode: hops come from the host-written buffer and the HAL
             * ends the run after the last one. */
            static long hops;
            hops++;
            e8fw_result_printf("\"answer\":\"enhanced\",\"hops\":%ld,"
                               "\"samples_out\":%ld", hops, hops * GTCRN_HOP);
        }
#endif
    }
    return 0;
}
