/*
 * yolov9t - COCO object detector, ExecuTorch -> Ethos-U85 (all-NPU).
 *
 * Input resolution is YOLO_SIZE, which the board build sets from NPU_SIZE to
 * match the .pte it selected. Every buffer below is sized from it.
 *
 * Pipeline per frame:
 *   1. Camera driver delivers a YOLO_SIZE x YOLO_SIZE RGB frame.
 *   2. yolo_preprocess    - HWC uint8 -> int8 NCHW (input quant).
 *   3. ExecuTorch forward pass. Vela places 100% of the backbone + neck + the
 *      6 raw Detect-head convs on the U85 (0 CPU fallback). Output: 6 int8
 *      tensors, box + class per stride level.
 *   4. yolo_decode_int8   - dequant + DFL decode + sigmoid + class-aware NMS
 *      on the M55 (see arm/npu/quant_params.json -> quant_params.h).
 *   5. UART-log surviving detections.
 *
 * Every runtime call is checked. A refused set_input or get_output leaves the
 * buffer holding whatever was there before, and a decoder run over that prints
 * detections that were never computed, so a refusal stops the application
 * rather than being counted as a frame.
 */

#include <stdint.h>
#include <stdio.h>

#include "board_hal.h"
#include "executorch_runtime.h"
#include "pre_post.h"
#include "quant_params.h"

#ifdef E8_SAMPLE_MODE
#include "e8fw_mailbox.h"
#include "e8fw_sample.h"

/* COCO-80 class names in the checkpoint's class-index order. */
static const char *const COCO80[YOLO_CLASSES] = {
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train",
    "truck", "boat", "traffic light", "fire hydrant", "stop sign",
    "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag",
    "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite",
    "baseball bat", "baseball glove", "skateboard", "surfboard",
    "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon",
    "bowl", "banana", "apple", "sandwich", "orange", "broccoli", "carrot",
    "hot dog", "pizza", "donut", "cake", "chair", "couch", "potted plant",
    "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote",
    "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
    "hair drier", "toothbrush",
};

/* Sample-mode answer: a summary in the result line, and every box in input
 * image pixels as JSON text in the output buffer, highest score first. */
static void report_detections(const yolo_det_t *d, uint32_t n) {
    char buf[160];
    int len = snprintf(buf, sizeof buf, "{\"size\":%u,\"dets\":[", (unsigned)YOLO_SIZE);
    e8fw_output_append(buf, (uint32_t)len, E8FW_OUT_TEXT);
    for (uint32_t i = 0; i < n; i++) {
        len = snprintf(buf, sizeof buf,
                       "%s{\"cls\":%u,\"label\":\"%s\",\"score\":%.4f,"
                       "\"box\":[%.2f,%.2f,%.2f,%.2f]}",
                       i ? "," : "", (unsigned)d[i].class_id, COCO80[d[i].class_id],
                       (double)d[i].score, (double)d[i].x1, (double)d[i].y1,
                       (double)d[i].x2, (double)d[i].y2);
        e8fw_output_append(buf, (uint32_t)len, E8FW_OUT_TEXT);
    }
    e8fw_output_append("]}", 2u, E8FW_OUT_TEXT);
    e8fw_result_printf("\"answer\":\"%u detections\",\"top\":\"%s\",\"top_score\":%.4f,"
                       "\"size\":%u",
                       (unsigned)n, n ? COCO80[d[0].class_id] : "none",
                       n ? (double)d[0].score : 0.0, (unsigned)YOLO_SIZE);
}
#endif

#define CONF_THRESH 0.25f
#define IOU_THRESH  0.7f

#define BOX_CH (4 * YOLO_REG_MAX)   /* 64 */
#define CLS_CH YOLO_CLASSES         /* 80 */

#define YOLO_IFM_LEN ((uint32_t)(YOLO_C * YOLO_H * YOLO_W))
#define YOLO_NHEAD   6

extern const uint8_t  model_pte[];
extern const uint32_t model_pte_len;

/* int8 NPU output buffers per level (ch*grid*grid), P3/P4/P5. Sized from
 * YOLO_SIZE so they follow the .pte the board build selected; 1.2 MB at 640,
 * 774 kB at 512. Static to keep the stack flat. */
static int8_t box_p3[BOX_CH * YOLO_G_P3 * YOLO_G_P3];
static int8_t cls_p3[CLS_CH * YOLO_G_P3 * YOLO_G_P3];
static int8_t box_p4[BOX_CH * YOLO_G_P4 * YOLO_G_P4];
static int8_t cls_p4[CLS_CH * YOLO_G_P4 * YOLO_G_P4];
static int8_t box_p5[BOX_CH * YOLO_G_P5 * YOLO_G_P5];
static int8_t cls_p5[CLS_CH * YOLO_G_P5 * YOLO_G_P5];

/* Output order: 0 box_p3, 1 cls_p3, 2 box_p4, 3 cls_p4, 4 box_p5, 5 cls_p5. */
static int8_t *const head_buf[YOLO_NHEAD] = {
    box_p3, cls_p3, box_p4, cls_p4, box_p5, cls_p5,
};
static const uint32_t head_len[YOLO_NHEAD] = {
    (uint32_t)sizeof(box_p3), (uint32_t)sizeof(cls_p3),
    (uint32_t)sizeof(box_p4), (uint32_t)sizeof(cls_p4),
    (uint32_t)sizeof(box_p5), (uint32_t)sizeof(cls_p5),
};
static const char *const head_name[YOLO_NHEAD] = {
    "box_p3", "cls_p3", "box_p4", "cls_p4", "box_p5", "cls_p5",
};

int main(void) {
    board_init();
    board_uart_printf("yolov9t et-u85 app\r\n");
    board_camera_init(YOLO_W, YOLO_H);

    et_program_t *program = et_program_load(model_pte, model_pte_len);
    if (!program) {
        board_uart_printf("pte load failed\r\n");
        return 1;
    }
    et_method_t *method = et_program_method(program, "forward");
    if (!method) {
        board_uart_printf("no forward method\r\n");
        return 1;
    }

    /* The program states its own shapes, so the resolution the C side was
     * compiled for is checked against the program rather than assumed. A
     * runtime with no program to ask answers 0 and the app keeps its own. */
    const uint32_t in_len = et_method_input_numel(method, 0);
    if (in_len != 0 && in_len != YOLO_IFM_LEN) {
        board_uart_printf("program takes %u input values, this app stages %u: "
                          "it was built for a different resolution\r\n",
                          (unsigned)in_len, (unsigned)YOLO_IFM_LEN);
        return 1;
    }
    for (uint32_t i = 0; i < YOLO_NHEAD; i++) {
        const uint32_t n = et_method_output_numel(method, (int)i);
        if (n != 0 && n != head_len[i]) {
            board_uart_printf("program head %u (%s) is %u values, this app reads %u\r\n",
                              (unsigned)i, head_name[i], (unsigned)n,
                              (unsigned)head_len[i]);
            return 1;
        }
    }
    board_uart_printf("ready\r\n");

    static yolo_rgb_t   rgb;
    static yolo_input_t input;
    static yolo_det_t   dets[YOLO_MAX_DETS];
#ifdef E8_SAMPLE_MODE
    static yolo_letterbox_t lb;
#endif

    while (1) {
#ifdef E8_SAMPLE_MODE
        {
            /* Sample mode: the host's image at its own size, letterboxed
             * here into the YOLO_SIZE square. */
            uint32_t w = 0, h = 0;
            const uint8_t *img = (const uint8_t *)e8fw_input(NULL, NULL, &w, &h);
            if (yolo_letterbox(img, w, h, &rgb, &lb) != 0)
                e8fw_fail(E8FW_ERR_INPUT, w, "image size outside the letterbox range");
        }
#else
        if (board_camera_read_frame(&rgb) != 0) continue;
#endif

        yolo_preprocess(&rgb, &input, YOLO_IN_SCALE, YOLO_IN_ZP);

        if (et_method_set_input_int8(method, 0, (const int8_t *)input.chw,
                                     YOLO_IFM_LEN) != ET_OK) {
            board_uart_printf("set_input refused: the program's input is not "
                              "%u int8 values\r\n", (unsigned)YOLO_IFM_LEN);
            return 1;
        }
        if (et_method_execute(method) != ET_OK) {
            board_uart_printf("inference failed\r\n");
#ifdef E8_SAMPLE_MODE
            e8fw_fail(E8FW_ERR_EXECUTE, 0, "forward failed");
#endif
            return 1;
        }
        for (uint32_t i = 0; i < YOLO_NHEAD; i++) {
            if (et_method_get_output_int8(method, (int)i, head_buf[i],
                                          head_len[i]) != ET_OK) {
                board_uart_printf("get_output %u (%s) refused: the program's head "
                                  "is not %u int8 values\r\n",
                                  (unsigned)i, head_name[i],
                                  (unsigned)head_len[i]);
                return 1;
            }
        }

        const yolo_head_t box[YOLO_NL] = {
            { box_p3, YOLO_BOX_SCALE[0], YOLO_BOX_ZP[0] },
            { box_p4, YOLO_BOX_SCALE[1], YOLO_BOX_ZP[1] },
            { box_p5, YOLO_BOX_SCALE[2], YOLO_BOX_ZP[2] },
        };
        const yolo_head_t cls[YOLO_NL] = {
            { cls_p3, YOLO_CLS_SCALE[0], YOLO_CLS_ZP[0] },
            { cls_p4, YOLO_CLS_SCALE[1], YOLO_CLS_ZP[1] },
            { cls_p5, YOLO_CLS_SCALE[2], YOLO_CLS_ZP[2] },
        };

        const uint32_t n = yolo_decode_int8(box, cls, CONF_THRESH, IOU_THRESH,
                                            dets, YOLO_MAX_DETS);

        board_uart_printf("detections=%u\r\n", (unsigned)n);
        for (uint32_t i = 0; i < n; i++) {
            board_uart_printf("  %u. cls=%u conf=%.3f x1=%d y1=%d x2=%d y2=%d\r\n",
                              (unsigned)(i + 1),
                              (unsigned)dets[i].class_id,
                              (double)dets[i].score,
                              (int)dets[i].x1, (int)dets[i].y1,
                              (int)dets[i].x2, (int)dets[i].y2);
        }
        board_uart_printf("---\r\n");
#ifdef E8_SAMPLE_MODE
        yolo_unletterbox(dets, n, &lb);
        report_detections(dets, n);
        e8fw_finish();
#endif
    }
    return 0;
}
