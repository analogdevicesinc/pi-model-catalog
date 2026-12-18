/* Copyright © 2026 Analog Devices, Inc. */
/*
 * RNNoise v0.2 band-gain noise suppression on ARM.
 *
 * One 10 ms hop at 48 kHz (480 samples) per iteration. The front end in
 * rnnoise_dsp.c reduces the hop to a 65-dim feature; the last three of those,
 * plus conv1's output for the two previous hops and the three GRU states, are
 * the program's flat input; the program returns 32 band gains, a
 * voice-activity probability and the new conv2 history and GRU states; the
 * back end applies the gains and overlap-adds. About 2.88 M parameters. On
 * Alif Ensemble E4 / E6 / E8 the whole network runs on the Ethos-U85 with 8-bit activations and
 * 8-bit weights; the DSP either side runs on the M55 in fp32.
 *
 * Per hop:
 *
 *    board_read_audio_hop(pcm, 480)               [-1, 1) from the codec
 *    pcm *= 32767                                 to the int16 units the DSP reads
 *    rnnoise_frame_analyse(&ctx, pcm)             -> ctx.ifm[1603], or silence
 *    et_method_set_input_float(0, ctx.ifm, 1603)
 *    et_method_execute
 *    et_method_get_output_float(0, ofm, 1441)
 *    rnnoise_frame_apply(&ctx, ofm, &vad)         gains applied, state slice fed back
 *    rnnoise_frame_synthesise(&ctx, enhanced)
 *    enhanced *= 1/32767                          back to [-1, 1) for the codec
 *    board_write_audio_hop(enhanced, 480)
 *
 * The two scalings are the boundary between the board and the model. A codec
 * hop is a normalized float; the front end's band energies, its silence
 * threshold and the feature the network was trained on are all in int16 units,
 * the scale rnnoise_dsp.h states and the scale python/demo.py works in. A port
 * whose codec already delivers int16 units drops both lines and keeps the
 * scale it has; what must not happen is a front end reading one scale and a
 * threshold written for the other.
 *
 * A silent hop skips the program entirely: its features carry no information
 * and running the network on them would drag the recurrent state through the
 * pause. The audio passes through and the states are held.
 *
 * Output lags input by two hops, 20 ms. That is the algorithm, not the
 * implementation: one hop for the overlap-add, one because a frame's gains are
 * chosen after that frame's own spectrum has been observed.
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

/* int16 full scale. board_read_audio_hop hands [-1, 1) and rnnoise_dsp.h is
 * calibrated in int16 units, so the hop is scaled into that range on the way in
 * and back out of it on the way to the codec. */
#define RNNOISE_PCM_SCALE 32767.0f

/* Static so the per-hop stack stays flat. */
static rnnoise_ctx_t ctx;
static float ofm[RNNOISE_OFM_LEN];

int main(void) {
    board_init();
    board_uart_printf("rnnoise v0.2 app\r\n");

    et_program_t *program = et_program_load(model_pte, model_pte_len);
    if (program == NULL) {
        board_uart_printf("pte load failed\r\n");
        return 1;
    }
    et_method_t *method = et_program_method(program, "forward");

    rnnoise_ctx_init(&ctx);
    board_uart_printf("ready hop=%d sr=%d feat=%d bands=%d ifm=%d ofm=%d\r\n",
                      RNNOISE_HOP, RNNOISE_SR, RNNOISE_FEAT_DIM,
                      RNNOISE_N_BANDS, RNNOISE_IFM_LEN, RNNOISE_OFM_LEN);

    float pcm[RNNOISE_HOP];
    float enhanced[RNNOISE_HOP];
    float vad = 0.0f;

#ifdef E8_SAMPLE_MODE
    /* Sample mode (input from a host-written buffer): the HAL serves the
     * clip one hop at a time and ends the run after the last one. */
    long hops = 0;
#endif
    while (1) {
        if (board_read_audio_hop(pcm, RNNOISE_HOP) != 0) {
            continue;
        }
        for (int i = 0; i < RNNOISE_HOP; ++i) {
            pcm[i] *= RNNOISE_PCM_SCALE;
        }

        if (rnnoise_frame_analyse(&ctx, pcm) == 0) {
            et_method_set_input_float(method, 0, ctx.ifm, RNNOISE_IFM_LEN);
            if (et_method_execute(method) != ET_OK) {
                board_uart_printf("exec err\r\n");
                memset(enhanced, 0, sizeof(enhanced));
                board_write_audio_hop(enhanced, RNNOISE_HOP);
                continue;
            }
            et_method_get_output_float(method, 0, ofm, RNNOISE_OFM_LEN);
            rnnoise_frame_apply(&ctx, ofm, &vad);
        }

        rnnoise_frame_synthesise(&ctx, enhanced);
        for (int i = 0; i < RNNOISE_HOP; ++i) {
            enhanced[i] *= 1.0f / RNNOISE_PCM_SCALE;
        }
        board_write_audio_hop(enhanced, RNNOISE_HOP);
#ifdef E8_SAMPLE_MODE
        hops++;
        e8fw_result_printf("\"answer\":\"enhanced\",\"hops\":%ld,"
                           "\"samples_out\":%ld",
                           hops, hops * (long)RNNOISE_HOP);
#endif
    }
    return 0;
}
