/*
 * yolov26n - COCO object detector, ExecuTorch -> Ethos-U85.
 *
 * Input resolution is YOLO_SIZE, which arm/build.sh sets from NPU_SIZE to
 * match the .pte it selected. Every buffer below is sized from it.
 *
 * Pipeline per frame:
 *   1. Camera driver delivers a YOLO_SIZE x YOLO_SIZE RGB frame.
 *   2. yolo_preprocess - HWC uint8 -> float32 CHW in [0, 1].
 *   3. ExecuTorch forward pass. Vela places every compute operator of the
 *      backbone, the neck and the 6 raw Detect-head convs on the U85. The
 *      quantise at the input and the dequantise on each of the 6 heads belong
 *      to the program and run on the M55, so the method takes one float32
 *      tensor and hands back 6 float32 tensors, box + class per stride level.
 *      arm/npu/quant_params.json records the int8 scales those boundary steps
 *      apply; the application never applies them itself.
 *   4. yolo_decode - ltrb box decode + sigmoid + class-aware NMS on the M55.
 *   5. UART-log surviving detections.
 *
 * Every set_input and get_output return code is checked and the head element
 * counts are read from the program before the first frame. A refused read
 * leaves a head buffer holding whatever it held before, and boxes decoded out
 * of that print exactly like real ones.
 */

#include <stdint.h>
#include <stdio.h>

#include "board_hal.h"
#include "executorch_runtime.h"
#include "pre_post.h"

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

#define BOX_CH YOLO_BOX_CH          /* 4 (YOLO26 regresses ltrb directly) */
#define CLS_CH YOLO_CLASSES         /* 80 */

#define N_HEADS 6

extern const uint8_t  model_pte[];
extern const uint32_t model_pte_len;

/* float32 head buffers per level (ch*grid*grid), P3/P4/P5, sized from
 * YOLO_SIZE so they follow the .pte arm/build.sh selected. Static to keep the
 * stack flat. */
static float box_p3[BOX_CH * YOLO_G_P3 * YOLO_G_P3];
static float cls_p3[CLS_CH * YOLO_G_P3 * YOLO_G_P3];
static float box_p4[BOX_CH * YOLO_G_P4 * YOLO_G_P4];
static float cls_p4[CLS_CH * YOLO_G_P4 * YOLO_G_P4];
static float box_p5[BOX_CH * YOLO_G_P5 * YOLO_G_P5];
static float cls_p5[CLS_CH * YOLO_G_P5 * YOLO_G_P5];

/* Method output order, which is also arm/npu/quant_params.json's head order. */
static const char *const HEAD_NAME[N_HEADS] = {
    "box_p3", "cls_p3", "box_p4", "cls_p4", "box_p5", "cls_p5"
};

int main(void) {
    board_init();
    board_uart_printf("yolov26n et-u85 app\r\n");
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

    float *const head[N_HEADS] = { box_p3, cls_p3, box_p4, cls_p4, box_p5, cls_p5 };
    const uint32_t head_len[N_HEADS] = {
        (uint32_t)(sizeof(box_p3) / sizeof(float)),
        (uint32_t)(sizeof(cls_p3) / sizeof(float)),
        (uint32_t)(sizeof(box_p4) / sizeof(float)),
        (uint32_t)(sizeof(cls_p4) / sizeof(float)),
        (uint32_t)(sizeof(box_p5) / sizeof(float)),
        (uint32_t)(sizeof(cls_p5) / sizeof(float)),
    };
    const uint32_t in_len = (uint32_t)(YOLO_C * YOLO_H * YOLO_W);

    /* The program carries its own shapes, so they are read here rather than
     * assumed: a program built for another resolution, or one whose head was
     * cut at a different point, answers with different counts and this
     * application stops instead of decoding buffers it could not fill. A
     * runtime holding no program answers 0, which is not a disagreement. */
    const uint32_t declared_in = et_method_input_numel(method, 0);
    if (declared_in != 0 && declared_in != in_len) {
        board_uart_printf("program takes %u input values, this app feeds %u\r\n",
                          (unsigned)declared_in, (unsigned)in_len);
        return 1;
    }
    for (int i = 0; i < N_HEADS; i++) {
        const uint32_t declared = et_method_output_numel(method, i);
        if (declared != 0 && declared != head_len[i]) {
            board_uart_printf("program head %d (%s) holds %u values, this app reads %u\r\n",
                              i, HEAD_NAME[i], (unsigned)declared,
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

        yolo_preprocess(&rgb, &input);

        if (et_method_set_input_float(method, 0, (const float *)input.chw,
                                      in_len) != ET_OK) {
            board_uart_printf("set_input refused\r\n");
            return 1;
        }
        if (et_method_execute(method) != ET_OK) {
            board_uart_printf("inference failed\r\n");
#ifdef E8_SAMPLE_MODE
            e8fw_fail(E8FW_ERR_EXECUTE, 0, "forward failed");
#endif
            return 1;
        }
        for (int i = 0; i < N_HEADS; i++) {
            if (et_method_get_output_float(method, i, head[i],
                                           head_len[i]) != ET_OK) {
                board_uart_printf("head %d (%s) refused\r\n", i, HEAD_NAME[i]);
                return 1;
            }
        }

        const float *box[YOLO_NL] = { box_p3, box_p4, box_p5 };
        const float *cls[YOLO_NL] = { cls_p3, cls_p4, cls_p5 };

        const uint32_t n = yolo_decode(box, cls, CONF_THRESH, IOU_THRESH,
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
