/*
 * NSNet2 -- STFT-domain noise suppression on ARM.
 *
 * Target: Alif Ensemble E4 / E6 / E8 (DK-E8). Processes one 10 ms hop at a time. An analysis ring
 * buffer assembles 160-sample hops into 512-sample frames to produce 257
 * STFT magnitude bins. Two GRU(400) layers predict a spectral mask. Both GRU
 * hidden states persist across frames.
 *
 * Data flow per hop:
 *
 *    board_read_audio_hop(pcm, 160)           16 kHz mono, 10 ms
 *    nsnet2_stft_magnitude(ctx, pcm, mag)     257 bins (when primed)
 *    pack   input 0 = [mag | gru1_state | gru2_state]    (1, 1057) float
 *    et_method_execute
 *    unpack output 0 = [mask | gru1_state | gru2_state]  (1, 1057) float
 *    nsnet2_apply_mask_and_reconstruct(ctx, mask, enhanced)
 *    board_write_audio_hop(enhanced, 160)
 *
 * The program's boundary is one flat tensor each way: the IFM is the
 * model's argument list concatenated in argument order, the OFM its return
 * values in return order. Both GRU states are the same width, so the order
 * is the signature's and not something a reader can infer from the shapes:
 * gru1 is the first layer's state on both sides, gru2 the second layer's.
 * The new-state slices of the OFM are copied into the context, which is
 * what the next hop packs into the state slices of the IFM.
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
 * forward takes its arguments: (x, h1, h2). */
#define NSNET2_IFM_MAG    0
#define NSNET2_IFM_GRU1   (NSNET2_IFM_MAG + NSNET2_N_BINS)
#define NSNET2_IFM_GRU2   (NSNET2_IFM_GRU1 + NSNET2_GRU_HIDDEN)
#define NSNET2_IFM_LEN    (NSNET2_IFM_GRU2 + NSNET2_GRU_HIDDEN)

/* Element offsets into the flat output tensor, in the order the model
 * returns: (mask, h1, h2). */
#define NSNET2_OFM_MASK   0
#define NSNET2_OFM_GRU1   (NSNET2_OFM_MASK + NSNET2_N_BINS)
#define NSNET2_OFM_GRU2   (NSNET2_OFM_GRU1 + NSNET2_GRU_HIDDEN)
#define NSNET2_OFM_LEN    (NSNET2_OFM_GRU2 + NSNET2_GRU_HIDDEN)

/* Static so the per-hop stack stays flat. */
static float ifm[NSNET2_IFM_LEN];
static float ofm[NSNET2_OFM_LEN];

int main(void) {
    board_init();
    board_uart_printf("nsnet2 v0.1 app\r\n");

    et_program_t *program = et_program_load(model_pte, model_pte_len);
    if (program == NULL) {
        board_uart_printf("pte load failed\r\n");
        return 1;
    }
    et_method_t *method = et_program_method(program, "forward");

    static nsnet2_ctx_t ctx;
    nsnet2_ctx_init(&ctx);
    board_uart_printf("ready hop=%d sr=%d bins=%d gru=%d\r\n",
                      NSNET2_HOP, NSNET2_SR, NSNET2_N_BINS,
                      NSNET2_GRU_HIDDEN);

    float pcm[NSNET2_HOP];
    float mag[NSNET2_N_BINS];
    float mask[NSNET2_N_BINS];
    float enhanced[NSNET2_HOP];

#ifdef E8_SAMPLE_MODE
    /* Sample mode (input from a host-written buffer): the HAL serves the
     * clip one hop at a time and ends the run after the last one. */
    long hops = 0;
#endif
    while (1) {
        if (board_read_audio_hop(pcm, NSNET2_HOP) != 0) {
            continue;
        }

        /* Analysis: assemble a 512-sample frame from 160-sample hops, emit
         * 257-bin magnitude. During warm-up the magnitudes are zeroed; the NN
         * still runs so both GRU states ramp consistently with the Python
         * reference. */
        nsnet2_stft_magnitude(&ctx, pcm, mag);

        memcpy(&ifm[NSNET2_IFM_MAG], mag,
               sizeof(float) * NSNET2_N_BINS);
        memcpy(&ifm[NSNET2_IFM_GRU1], ctx.gru1_state,
               sizeof(float) * NSNET2_GRU_HIDDEN);
        memcpy(&ifm[NSNET2_IFM_GRU2], ctx.gru2_state,
               sizeof(float) * NSNET2_GRU_HIDDEN);

        et_method_set_input_float(method, 0, ifm, NSNET2_IFM_LEN);

        if (et_method_execute(method) != ET_OK) {
            board_uart_printf("exec err\r\n");
            memset(enhanced, 0, sizeof(enhanced));
            board_write_audio_hop(enhanced, NSNET2_HOP);
            continue;
        }

        et_method_get_output_float(method, 0, ofm, NSNET2_OFM_LEN);

        memcpy(mask, &ofm[NSNET2_OFM_MASK],
               sizeof(float) * NSNET2_N_BINS);
        memcpy(ctx.gru1_state, &ofm[NSNET2_OFM_GRU1],
               sizeof(float) * NSNET2_GRU_HIDDEN);
        memcpy(ctx.gru2_state, &ofm[NSNET2_OFM_GRU2],
               sizeof(float) * NSNET2_GRU_HIDDEN);

        /* Synthesis: mask * complex spectrum -> iSTFT -> overlap-add. */
        nsnet2_apply_mask_and_reconstruct(&ctx, mask, enhanced);
        board_write_audio_hop(enhanced, NSNET2_HOP);
#ifdef E8_SAMPLE_MODE
        hops++;
        e8fw_result_printf("\"answer\":\"enhanced\",\"hops\":%ld,"
                           "\"samples_out\":%ld",
                           hops, hops * (long)NSNET2_HOP);
#endif
    }
    return 0;
}
