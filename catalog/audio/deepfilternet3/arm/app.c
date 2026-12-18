/*
 * DeepFilterNet3 -- streaming 48 kHz speech enhancement on the Alif Ensemble E4 / E6 / E8.
 *
 * Pipeline per 10 ms hop (480 samples @ 48 kHz):
 *
 *   board_read_audio_hop    ->  audio_in[DFN3_HOP]
 *   dfn3_pre_step           ->  STFT + ERB features (in pre_post.c)
 *   pack   input 0  = [feat_erb | feat_spec | state]          (1, 2720) float
 *   et_method_execute       ->  NN: enc -> erb_dec, df_dec
 *   unpack output 0 = [m_erb | df_coefs | lsnr | state]       (1, 3489) float
 *   dfn3_post_step          ->  ERB mask + 5-tap deep filter + iSTFT + OLA
 *   board_write_audio_hop   <-  audio_out[DFN3_HOP]
 *
 * The program's boundary is one flat tensor each way: the IFM is the network's
 * argument list concatenated in argument order, the OFM its return values in
 * return order. pre_post.h holds the offsets. State across hops is held in two
 * places, both by this loop:
 *   - dfn3_ctx_t carries the STFT overlap, the EMA feature-norm state, the
 *     deep-filter history, and the ring buffers.
 *   - the state slices of the IFM carry the network's own memory of the
 *     previous hops: three GRU hidden states and the feature history of the
 *     convolutions whose kernel spans more than one hop. The program returns
 *     the next hop's values in the matching OFM slices, and the five slices are
 *     contiguous and in the same order on both sides, so one memcpy moves them.
 *     A loop that leaves them zero runs the network with no memory of the
 *     previous hop, which is a different and much worse denoiser.
 *
 * The network does not run on the first DFN3_LOOKAHEAD hops of a stream. Its
 * output describes the frame DFN3_LOOKAHEAD hops back, which for those hops is
 * before the stream starts, and the Python path never feeds the network those
 * frames (its lookahead pad drops them), so the network's first call sees
 * frame DFN3_LOOKAHEAD with zero state, as it does in Python. The audio delay
 * this pipeline imposes is DFN3_ALGO_DELAY samples (pre_post.h).
 */

#include <stddef.h>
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

/* Static so the per-hop stack stays flat. Zero-initialised, which is the state
 * a stream starts from and what the first hop of the reference run reads. */
static float ifm[DFN3_IFM_LEN];
static float ofm[DFN3_OFM_LEN];

int main(void)
{
    board_init();
    board_uart_printf("deepfilternet3 v0.5.6 app\r\n");

    et_program_t *program = et_program_load(model_pte, model_pte_len);
    if (program == NULL) {
        board_uart_printf("pte load failed\r\n");
        return 1;
    }
    et_method_t *method = et_program_method(program, "forward");

    static dfn3_ctx_t ctx;
    dfn3_init(&ctx);
    board_uart_printf("dfn3 init ok, n_fft=%d hop=%d sr=%d ifm=%d ofm=%d\r\n",
                      DFN3_N_FFT, DFN3_HOP, DFN3_SR, DFN3_IFM_LEN, DFN3_OFM_LEN);

    float audio_in[DFN3_HOP];
    float audio_out[DFN3_HOP];
    float lsnr_db = 0.0f;
    long hops = 0;
    board_uart_printf("ready\r\n");

    while (1) {
        if (board_read_audio_hop(audio_in, DFN3_HOP) != 0) {
            continue;
        }
        dfn3_pre_step(&ctx, audio_in);
        hops++;

        /* Until the stream is DFN3_LOOKAHEAD hops old the mask and the
         * coefficients stay zero, and so does the frame they apply to. */
        if (hops > DFN3_LOOKAHEAD) {
            /* Features into their slices, at the packing gain. feat_spec is
             * the 96 real parts then the 96 imaginary parts, the exporter's
             * (B, 2, T, F) convention flattened. The state slices already hold
             * what the previous hop returned. */
            for (int b = 0; b < DFN3_NB_ERB; b++) {
                ifm[DFN3_IFM_FEAT_ERB + b] = ctx.feat_erb[b] * DFN3_GAIN_FEAT_ERB;
            }
            for (int k = 0; k < DFN3_NB_DF; k++) {
                ifm[DFN3_IFM_FEAT_SPEC + k] = ctx.feat_spec_real[k] * DFN3_GAIN_FEAT_SPEC;
                ifm[DFN3_IFM_FEAT_SPEC + DFN3_NB_DF + k] =
                    ctx.feat_spec_imag[k] * DFN3_GAIN_FEAT_SPEC;
            }
            et_method_set_input_float(method, 0, ifm, DFN3_IFM_LEN);

            if (et_method_execute(method) != ET_OK) {
                board_uart_printf("exec err\r\n");
                /* The hop produced no state, so the stream restarts from zero
                 * rather than carrying whatever the last good hop left. */
                memset(&ifm[DFN3_IFM_H_ENC], 0, sizeof(float) * DFN3_STATE_LEN);
                memset(audio_out, 0, sizeof(audio_out));
                board_write_audio_hop(audio_out, DFN3_HOP);
                continue;
            }

            et_method_get_output_float(method, 0, ofm, DFN3_OFM_LEN);

            for (int b = 0; b < DFN3_NB_ERB; b++) {
                ctx.m_erb[b] = ofm[DFN3_OFM_M_ERB + b] / DFN3_GAIN_M_ERB;
            }
            /* Coefficients arrive bin-major, (bin, 2 * tap); the deep filter
             * reads separate real and imaginary tracks indexed (tap, bin). */
            for (int k = 0; k < DFN3_NB_DF; k++) {
                const float *c = &ofm[DFN3_OFM_DF_COEFS + k * 2 * DFN3_DF_ORDER];
                for (int o = 0; o < DFN3_DF_ORDER; o++) {
                    ctx.df_out_real[o * DFN3_NB_DF + k] =
                        c[2 * o] / DFN3_GAIN_DF_COEFS;
                    ctx.df_out_imag[o * DFN3_NB_DF + k] =
                        c[2 * o + 1] / DFN3_GAIN_DF_COEFS;
                }
            }
            lsnr_db = ofm[DFN3_OFM_LSNR] / DFN3_GAIN_LSNR * DFN3_LSNR_SCALE
                    + DFN3_LSNR_OFFSET;
            (void)lsnr_db;   /* the pipeline does not use the local SNR estimate */

            /* The state this hop produced is the state the next hop reads. */
            memcpy(&ifm[DFN3_IFM_H_ENC], &ofm[DFN3_OFM_H_ENC],
                   sizeof(float) * DFN3_STATE_LEN);
        }

        dfn3_post_step(&ctx, audio_out);
        board_write_audio_hop(audio_out, DFN3_HOP);
#ifdef E8_SAMPLE_MODE
        {
            /* Sample mode: hops come from the host-written buffer, the output
             * goes to the output buffer, and the HAL ends the run after the
             * last hop. */
            e8fw_result_printf("\"answer\":\"enhanced\",\"hops\":%ld,"
                               "\"samples_out\":%ld,\"lsnr_db\":%.2f",
                               hops, hops * DFN3_HOP, (double)lsnr_db);
        }
#endif
    }
    return 0;
}
