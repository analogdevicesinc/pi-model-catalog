/* Copyright © 2026 Analog Devices, Inc. */
/*
 * L2CS-Gaze: gaze-angle regressor on the Alif Ensemble E8.
 * Reads a 224x224 RGB frame from the CSI camera pipeline, runs the two-head
 * regressor, and emits a UART line per inference with pitch/yaw in degrees.
 *
 * Typical DMS pipeline: an upstream face detector (yunet) crops the driver's
 * face to 224x224, hands that buffer to this model, then feeds the gaze
 * output into the drowsiness classifier.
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
    board_uart_printf("l2cs_gaze v1.0 app\r\n");
    board_camera_init(L2CS_W, L2CS_H);

    et_program_t *program = et_program_load(model_pte, model_pte_len);
    if (program == NULL) { board_uart_printf("pte load failed\r\n"); return 1; }
    et_method_t *method = et_program_method(program, "forward");
    board_uart_printf("ready\r\n");

    static l2cs_rgb_t rgb;
    static l2cs_input_t input;
    static float out_raw[L2CS_OUT_FLOATS];
    static l2cs_result_t result;

    while (1) {
#ifdef E8_SAMPLE_MODE
        {
            /* Sample mode: the host's image at its own size, resized here. */
            uint32_t w = 0, h = 0;
            const uint8_t *img = (const uint8_t *)e8fw_input(NULL, NULL, &w, &h);
            if (l2cs_resize(img, w, h, &rgb) != 0)
                e8fw_fail(E8FW_ERR_INPUT, w, "image size outside the resize range");
        }
#else
        if (board_camera_read_frame(&rgb) != 0) continue;
#endif
        l2cs_preprocess(&rgb, &input);
        et_method_set_input_float(method, 0, (const float *)input.chw,
                                  L2CS_C * L2CS_H * L2CS_W);
        if (et_method_execute(method) != ET_OK) {
#ifdef E8_SAMPLE_MODE
            e8fw_fail(E8FW_ERR_EXECUTE, 0, "forward failed");
#endif
            continue;
        }
        et_method_get_output_float(method, 0, out_raw, L2CS_OUT_FLOATS);
        l2cs_postprocess(out_raw, &result);
#ifdef E8_SAMPLE_MODE
        /* One frame: pitch and yaw in degrees, also as two float32 outputs. */
        {
            const float v[2] = { result.pitch_deg, result.yaw_deg };
            e8fw_output_append(v, sizeof v, E8FW_OUT_F32);
            e8fw_result_printf("\"answer\":\"pitch=%+.2f yaw=%+.2f\",\"pitch_deg\":%.4f,\"yaw_deg\":%.4f",
                               (double)result.pitch_deg, (double)result.yaw_deg,
                               (double)result.pitch_deg, (double)result.yaw_deg);
            e8fw_finish();
        }
#endif

        board_uart_printf("pitch=%+.1f yaw=%+.1f\r\n",
                          (double)result.pitch_deg, (double)result.yaw_deg);
    }
    return 0;
}
