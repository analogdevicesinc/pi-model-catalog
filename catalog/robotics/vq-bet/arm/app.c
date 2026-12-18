/* Copyright © 2026 Analog Devices, Inc. */
/*
 * VQ-BeT -- ARM Cortex-M application.
 * Runs the transformer + VQ-VAE decoder for action prediction.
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

int main(void) {
    board_init();
    board_uart_printf("vq_bet v1.0 app\r\n");

    et_program_t *program = et_program_load(model_pte, model_pte_len);
    if (program == NULL) { board_uart_printf("pte load failed\r\n"); return 1; }
    et_method_t *method = et_program_method(program, "forward");

    /* VQBET_SEQ_LEN timesteps x VQBET_OBS_DIM observation = 160 floats.
     * preprocess_sample() fills it with the bundled demo observation window (the
     * same values the Python demo feeds; identity preprocessing -- no scaling). */
    float input[VQBET_INPUT_LEN];
#ifdef E8_SAMPLE_MODE
    /* Sample mode: the host writes a demonstration's observations as float32
     * rows of VQBET_OBS_DIM (an .npz `obs`). The policy runs on consecutive
     * VQBET_SEQ_LEN-step windows over every whole window, as the laptop demo
     * does, and each window's VQBET_SEQ_LEN x VQBET_ACT_DIM actions go to the
     * output buffer. */
    {
        uint32_t fmt = 0, w = 0, h = 0;
        const float *obs = (const float *)e8fw_input(NULL, &fmt, &w, &h);
        if (fmt != E8FW_IN_F32 || w != (uint32_t)VQBET_OBS_DIM || h < (uint32_t)VQBET_SEQ_LEN)
            e8fw_fail(E8FW_ERR_INPUT, w, "input is not float32 rows of 20 observation values (8 or more rows)");
        const uint32_t windows = h / (uint32_t)VQBET_SEQ_LEN;
        float act[VQBET_OUTPUT_LEN];
        for (uint32_t k = 0; k < windows; k++) {
            for (int i = 0; i < VQBET_INPUT_LEN; i++)
                input[i] = obs[k * (uint32_t)VQBET_INPUT_LEN + (uint32_t)i];
            if (et_method_set_input_float(method, 0, input, VQBET_INPUT_LEN) != ET_OK)
                e8fw_fail(E8FW_ERR_INPUT, k, "set_input refused");
            if (et_method_execute(method) != ET_OK)
                e8fw_fail(E8FW_ERR_EXECUTE, k, "inference failed");
            if (et_method_get_output_float(method, 0, act, VQBET_OUTPUT_LEN) != ET_OK)
                e8fw_fail(E8FW_ERR_EXECUTE, k, "output read failed");
            (void)e8fw_output_append(act, sizeof act, E8FW_OUT_F32);
            if (k == 0)
                e8fw_result_printf("\"answer\":\"%u windows\",\"first_action\":[%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f]",
                                   (unsigned)windows, (double)act[0], (double)act[1], (double)act[2],
                                   (double)act[3], (double)act[4], (double)act[5], (double)act[6]);
        }
        e8fw_finish();
    }
#endif
    preprocess_sample(input, VQBET_INPUT_LEN);

    et_method_set_input_float(method, 0, input, VQBET_INPUT_LEN);
    if (et_method_execute(method) != ET_OK) {
        board_uart_printf("inference failed\r\n");
        return 1;
    }

    float output[VQBET_OUTPUT_LEN];  /* VQBET_SEQ_LEN x VQBET_ACT_DIM = 56 floats */
    int out_len = et_method_get_output_float(method, 0, output, VQBET_OUTPUT_LEN);
    postprocess_result(output, out_len);

    return 0;
}
