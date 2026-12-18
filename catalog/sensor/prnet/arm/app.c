/*
 * PrNet -- GNSS pseudorange bias-correction firmware.
 *
 * The GNSS receiver front-end decodes raw measurements (NMEA/UBX over the
 * console UART) into a per-satellite feature row: CN0, elevation, azimuth,
 * pre-fit pseudorange residual, pseudorange rate, and broadcast clock bias.
 * For each satellite in the current epoch the RouteR head predicts the
 * pseudorange bias; the app subtracts it from the residual and hands the
 * corrected residual back to the position solver.
 *
 * The per-satellite MLP has no state across satellites. The program reads
 * (1, PN_BATCH, 6), so the model runs once per epoch with the epoch's
 * satellites in the first rows and zeros after them.
 */

#include <stdint.h>
#include <stdio.h>
#include "board_hal.h"
#include "executorch_runtime.h"
#include "pre_post.h"

#ifdef E8_SAMPLE_MODE
#include "e8fw_mailbox.h"
#include "e8fw_sample.h"
#endif

extern const uint8_t  model_pte[];
extern const uint32_t model_pte_len;

/* One epoch of satellite features, filled by the receiver measurement
 * callback, which the integration provides. Without it the app runs the graph
 * once on a zeroed epoch. */
extern int board_gnss_read_epoch(pn_sat_t *sats, uint32_t max_sats,
                                 uint32_t *n_sats) __attribute__((weak));

int main(void) {
    board_init();
    board_uart_printf("prnet v1.0 gnss pseudorange debiaser\r\n");

    et_program_t *program = et_program_load(model_pte, model_pte_len);
    if (!program) { board_uart_printf("pte load failed\r\n"); return 1; }
    et_method_t *method = et_program_method(program, "forward");
    if (!method) { board_uart_printf("method 'forward' missing\r\n"); return 1; }

    board_uart_printf("ready (features=%d, max_sats=%d)\r\n",
                      PN_INPUT_DIM, PN_MAX_SATS);

    static pn_sat_t sats[PN_MAX_SATS];
    static float model_in[PN_BATCH * PN_INPUT_DIM];
    static float model_out[PN_BATCH * PN_OUTPUT_DIM];
    uint32_t epoch = 0;

#ifdef E8_SAMPLE_MODE
    /* Sample mode (input from a host-written buffer): every satellite row of
     * the file (the six feature columns, in file order), PN_BATCH rows per
     * program call, as python/demo.py runs each epoch through the network.
     * The output buffer holds one float32 bias per row; the answer is the
     * mean absolute correction over all rows. */
    {
        uint32_t fmt = 0, cols = 0, rows = 0;
        const float *in = (const float *)e8fw_input(NULL, &fmt, &cols, &rows);
        if (fmt != E8FW_IN_F32 || cols != PN_INPUT_DIM)
            e8fw_fail(E8FW_ERR_INPUT, cols, "need float32 rows of the 6 satellite features");
        static pn_sat_t batch[PN_BATCH];
        double sum_abs = 0.0;
        for (uint32_t base = 0; base < rows; base += PN_BATCH) {
            uint32_t n = rows - base < PN_BATCH ? rows - base : PN_BATCH;
            for (uint32_t i = 0; i < n; i++)
                for (int k = 0; k < PN_INPUT_DIM; k++)
                    batch[i].feat[k] = in[(base + i) * PN_INPUT_DIM + (uint32_t)k];
            pn_prepare_batch(batch, n, model_in);
            et_method_set_input_float(method, 0, model_in, PN_BATCH * PN_INPUT_DIM);
            if (et_method_execute(method) != ET_OK)
                e8fw_fail(E8FW_ERR_EXECUTE, base, "forward failed");
            et_method_get_output_float(method, 0, model_out, PN_BATCH * PN_OUTPUT_DIM);
            for (uint32_t i = 0; i < n; i++) {
                pn_correction_t corr;
                pn_postprocess(&batch[i], &model_out[i * PN_OUTPUT_DIM], &corr);
                e8fw_output_append(&corr.bias_m, sizeof corr.bias_m, E8FW_OUT_F32);
                sum_abs += corr.bias_m < 0.0f ? -corr.bias_m : corr.bias_m;
            }
        }
        e8fw_result_printf("\"answer\":\"mean |bias| %.4f m\",\"mean_bias_correction_m\":%.6f,\"satellites\":%lu",
                           rows ? sum_abs / rows : 0.0, rows ? sum_abs / rows : 0.0, (unsigned long)rows);
        e8fw_finish();
    }
#endif

    while (1) {
        uint32_t n_sats = 0;
        if (board_gnss_read_epoch) {
            if (board_gnss_read_epoch(sats, PN_MAX_SATS, &n_sats) != 0) continue;
        } else {
            /* No receiver wired: run one zeroed epoch through the graph. */
            n_sats = PN_MAX_SATS;
            for (uint32_t i = 0; i < n_sats; i++)
                for (int k = 0; k < PN_INPUT_DIM; k++) sats[i].feat[k] = 0.0f;
        }
        if (n_sats == 0) continue;

        float sum_abs_bias = 0.0f;
        pn_prepare_batch(sats, n_sats, model_in);
        et_method_set_input_float(method, 0, model_in, PN_BATCH * PN_INPUT_DIM);
        if (et_method_execute(method) != ET_OK) continue;
        et_method_get_output_float(method, 0, model_out, PN_BATCH * PN_OUTPUT_DIM);
        for (uint32_t i = 0; i < n_sats; i++) {
            pn_correction_t corr;
            pn_postprocess(&sats[i], &model_out[i * PN_OUTPUT_DIM], &corr);
            sum_abs_bias += corr.bias_m < 0.0f ? -corr.bias_m : corr.bias_m;
        }

        board_uart_printf("epoch=%u sats=%u mean_bias=%.3f m\r\n",
                          (unsigned)epoch, (unsigned)n_sats,
                          (double)(sum_abs_bias / (float)n_sats));
        epoch++;

        if (!board_gnss_read_epoch) break;  /* single zeroed pass without a receiver */
    }
    return 0;
}
