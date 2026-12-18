/* Copyright © 2026 Analog Devices, Inc. */
/*
 * NanoDet-Plus-m: 80-class object detector on Alif Ensemble E4 / E6 / E8.
 * Reads a 320x320 RGB frame from the CSI camera, runs inference,
 * decodes GFL + NMS, emits one UART line per detection.
 *
 * Sample mode (E8_SAMPLE_MODE) runs python/demo.py's detection on the host's
 * image instead of a camera frame: the image resized to 320x320 as the demo
 * resizes it, the same decode and NMS, and every box scaled back to the
 * image's own pixels.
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

#define SCORE_THRESHOLD 0.35f
#define IOU_THRESHOLD   0.6f

extern const uint8_t  model_pte[];
extern const uint32_t model_pte_len;

#ifdef E8_SAMPLE_MODE
/* Sample-mode answer: a summary in the result line, and every box in input
 * image pixels as JSON text in the output buffer, highest score first. */
static void report_detections(const nanodet_detection_t *d, uint32_t n,
                              float sx, float sy) {
    char buf[160];
    int len = snprintf(buf, sizeof buf, "{\"size\":%u,\"dets\":[", (unsigned)NANODET_W);
    e8fw_output_append(buf, (uint32_t)len, E8FW_OUT_TEXT);
    for (uint32_t i = 0; i < n; i++) {
        len = snprintf(buf, sizeof buf,
                       "%s{\"cls\":%u,\"label\":\"%s\",\"score\":%.4f,"
                       "\"box\":[%.2f,%.2f,%.2f,%.2f]}",
                       i ? "," : "", (unsigned)d[i].class_idx,
                       nanodet_class_names[d[i].class_idx], (double)d[i].score,
                       (double)(d[i].x1 * sx), (double)(d[i].y1 * sy),
                       (double)(d[i].x2 * sx), (double)(d[i].y2 * sy));
        e8fw_output_append(buf, (uint32_t)len, E8FW_OUT_TEXT);
    }
    e8fw_output_append("]}", 2u, E8FW_OUT_TEXT);
    e8fw_result_printf("\"answer\":\"%u detections\",\"top\":\"%s\",\"top_score\":%.4f,"
                       "\"size\":%u",
                       (unsigned)n, n ? nanodet_class_names[d[0].class_idx] : "none",
                       n ? (double)d[0].score : 0.0, (unsigned)NANODET_W);
}
#endif

int main(void) {
    board_init();
    board_uart_printf("nanodet-plus-m v1.0 app\r\n");
    board_camera_init(NANODET_W, NANODET_H);

    et_program_t *program = et_program_load(model_pte, model_pte_len);
    if (program == NULL) { board_uart_printf("pte load failed\r\n"); return 1; }
    et_method_t *method = et_program_method(program, "forward");

    static nanodet_rgb_t   rgb;
    static nanodet_detection_t dets[NANODET_MAX_DETS];

    /* The program's float input and output are 1.2 MB and 0.95 MB. The app holds
     * no copy of either: it normalizes the frame straight into the runtime's
     * input buffer and decodes straight from its output, so the program, its
     * arena and both tensors fit the on-chip SRAM together. */
    const uint32_t in_n  = (uint32_t)(NANODET_C * NANODET_H * NANODET_W);
    const uint32_t out_n = (uint32_t)(NANODET_NUM_ANCHORS * NANODET_OUT_DIM);
    nanodet_input_t *input = (nanodet_input_t *)et_method_input_float_buffer(method, 0, in_n);

    board_uart_printf("ready\r\n");

    while (1) {
        /* Box scale from the 320x320 input to the image's own pixels. */
        float sx = 1.0f, sy = 1.0f;
#ifdef E8_SAMPLE_MODE
        {
            /* Sample mode: the host's image at its own size, resized here. */
            uint32_t w = 0, h = 0;
            const uint8_t *img = (const uint8_t *)e8fw_input(NULL, NULL, &w, &h);
            if (nanodet_resize(img, w, h, &rgb) != 0)
                e8fw_fail(E8FW_ERR_INPUT, w, "image size outside the resize range");
            sx = (float)w / (float)NANODET_W;
            sy = (float)h / (float)NANODET_H;
        }
#else
        if (board_camera_read_frame(&rgb) != 0) continue;
#endif
        nanodet_preprocess(&rgb, input);

        et_method_commit_input_float(method, 0, in_n);
        if (et_method_execute(method) != ET_OK) {
#ifdef E8_SAMPLE_MODE
            e8fw_fail(E8FW_ERR_EXECUTE, 0, "forward failed");
#endif
            continue;
        }
        const float *raw = et_method_output_float_data(method, 0, out_n);

        const uint32_t n = nanodet_postprocess(raw,
                                               SCORE_THRESHOLD, IOU_THRESHOLD,
                                               dets, NANODET_MAX_DETS);
#ifdef E8_SAMPLE_MODE
        report_detections(dets, n, sx, sy);
        e8fw_finish();
#endif
        board_uart_printf("dets=%u\r\n", (unsigned)n);
        for (uint32_t i = 0; i < n; i++) {
            board_uart_printf("  %s score=%.2f bbox=%.0f,%.0f,%.0f,%.0f\r\n",
                              nanodet_class_names[dets[i].class_idx],
                              (double)dets[i].score,
                              (double)(dets[i].x1 * sx), (double)(dets[i].y1 * sy),
                              (double)(dets[i].x2 * sx), (double)(dets[i].y2 * sy));
        }
        board_uart_printf("---\r\n");
    }
    return 0;
}
