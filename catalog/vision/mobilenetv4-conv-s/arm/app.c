/* Copyright © 2026 Analog Devices, Inc. */
/*
 * MobileNetV4-Conv-S: image classifier for Alif Ensemble E4 / E6 / E8.
 * Grabs a 224x224 RGB frame from the camera pipeline, runs the model,
 * emits top-3 labels + probabilities over UART.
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

/* Front end for an image larger than the model input, as the laptop demo
 * applies it: short side to RESIZE_SHORT_SIDE, centre crop. */
#define RESIZE_SHORT_SIDE 256u
#define RESIZE_FILTER     IMAGENET_FILTER_BICUBIC
#define TOP_K 3

extern const uint8_t  model_pte[];
extern const uint32_t model_pte_len;

int main(void) {
    board_init();
    board_uart_printf("mobilenetv4-conv-s v1.0 app\r\n");
    board_camera_init(IMAGENET_W, IMAGENET_H);

    et_program_t *program = et_program_load(model_pte, model_pte_len);
    if (program == NULL) { board_uart_printf("pte load failed\r\n"); return 1; }
    et_method_t *method = et_program_method(program, "forward");
    board_uart_printf("ready\r\n");

    static imagenet_rgb_t   rgb;
    static imagenet_input_t input;
    static float        logits[IMAGENET_CLASSES];
    static imagenet_result_t results[TOP_K];

    while (1) {
#ifdef E8_SAMPLE_MODE
        {
            /* Sample mode: the host's image at its own size, resized and
             * cropped here. */
            uint32_t w = 0, h = 0;
            const uint8_t *img = (const uint8_t *)e8fw_input(NULL, NULL, &w, &h);
            if (imagenet_resize_crop(img, w, h, RESIZE_SHORT_SIDE, RESIZE_FILTER, &rgb) != 0)
                e8fw_fail(E8FW_ERR_INPUT, w, "image size outside the resize range");
        }
#else
        if (board_camera_read_frame(&rgb) != 0) continue;
#endif
        imagenet_preprocess(&rgb, &input);

        et_method_set_input_float(method, 0, (const float *)input.chw,
                                  IMAGENET_C * IMAGENET_H * IMAGENET_W);
        if (et_method_execute(method) != ET_OK) {
#ifdef E8_SAMPLE_MODE
            e8fw_fail(E8FW_ERR_EXECUTE, 0, "forward failed");
#endif
            continue;
        }
        et_method_get_output_float(method, 0, logits, IMAGENET_CLASSES);

        imagenet_topk(logits, results, TOP_K);
        for (uint32_t i = 0; i < TOP_K; i++) {
            board_uart_printf("%u. idx=%u p=%.3f\r\n",
                              (unsigned)(i + 1),
                              (unsigned)results[i].class_idx,
                              (double)results[i].probability);
        }
        board_uart_printf("---\r\n");
#ifdef E8_SAMPLE_MODE
        {
            /* One frame: the top-1 class index and probability, then the top-K. */
            char top[24 * TOP_K];
            uint32_t n = 0;
            for (uint32_t i = 0; i < TOP_K && n < sizeof top; i++)
                n += (uint32_t)snprintf(top + n, sizeof top - n, "%s[%u,%.4f]", i ? "," : "",
                                        (unsigned)results[i].class_idx,
                                        (double)results[i].probability);
            e8fw_result_printf("\"answer\":%u,\"score\":%.4f,\"top\":[%s]",
                               (unsigned)results[0].class_idx,
                               (double)results[0].probability, top);
            e8fw_finish();
        }
#endif
    }
    return 0;
}
