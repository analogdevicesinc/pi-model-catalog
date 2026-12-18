/*
 * YOLOv11n-seg: 256x256 COCO instance segmentation.
 *
 * Pipeline per frame:
 *   1. Camera driver delivers a 256x256 RGB frame.
 *   2. yolo_preprocess:  HWC uint8 -> CHW float, scale to [0, 1].
 *   3. ExecuTorch forward pass on the Ethos-U85 program.
 *   4. yolo_decode_and_nms: DFL box decode, class sigmoid, greedy NMS.
 *   5. yolo_compose_masks: sigmoid(coeffs x protos) per survivor, cropped
 *      to the box, unioned into the 64x64 occupancy grid.
 *   6. UART-log detections + free-space fraction.
 *
 * The program is the Segment head cut at its raw convs, so it hands back ten
 * float32 tensors: box, class and mask coefficients per stride level, and one
 * stride-4 prototype tensor. Every element count is read off the method before
 * the first frame and every set_input / get_output return code is checked: a
 * refused read leaves a buffer holding whatever it held before, and masks
 * composed out of that print exactly like real ones.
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

/* Sample-mode answer: a summary in the result line, and every instance box in
 * input-image pixels as JSON text in the output buffer, highest score first.
 * The free-space fraction is over the YOLO_SIZE square, letterbox border
 * included. */
static void report_instances(const yolo_det_t *d, uint32_t n, float free_frac) {
    char buf[160];
    int len = snprintf(buf, sizeof buf, "{\"size\":%u,\"free_space\":%.4f,\"dets\":[",
                       (unsigned)YOLO_SIZE, (double)free_frac);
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
    e8fw_result_printf("\"answer\":\"%u instances\",\"top\":\"%s\",\"top_score\":%.4f,"
                       "\"free_space\":%.4f,\"size\":%u",
                       (unsigned)n, n ? COCO80[d[0].class_id] : "none",
                       n ? (double)d[0].score : 0.0, (double)free_frac, (unsigned)YOLO_SIZE);
}
#endif

#define CONF_THRESH 0.25f
#define IOU_THRESH  0.7f

#define N_LEVELS  3
#define N_OUTPUTS (3 * N_LEVELS + 1)

extern const uint8_t  model_pte[];
extern const uint32_t model_pte_len;

/* The frame and the network input are finished with once set_input has copied
 * the input into the program's own tensor, and the head outputs are filled only
 * after execute, so the two sides share one buffer: about 1.47 MB of head
 * outputs (per stride level plus the stride-4 prototypes) over the 0.98 MB of
 * frame and input. Kept static so the stack stays flat and the heap is
 * untouched. */
static union {
    struct {
        yolo_rgb_t   rgb;
        yolo_input_t input;
    } in;
    struct {
        float box_p3[4 * YOLO_REG_MAX * (YOLO_SIZE / 8) * (YOLO_SIZE / 8)];
        float cls_p3[YOLO_CLASSES * (YOLO_SIZE / 8) * (YOLO_SIZE / 8)];
        float coe_p3[YOLO_MASK_COEFFS * (YOLO_SIZE / 8) * (YOLO_SIZE / 8)];
        float box_p4[4 * YOLO_REG_MAX * (YOLO_SIZE / 16) * (YOLO_SIZE / 16)];
        float cls_p4[YOLO_CLASSES * (YOLO_SIZE / 16) * (YOLO_SIZE / 16)];
        float coe_p4[YOLO_MASK_COEFFS * (YOLO_SIZE / 16) * (YOLO_SIZE / 16)];
        float box_p5[4 * YOLO_REG_MAX * (YOLO_SIZE / 32) * (YOLO_SIZE / 32)];
        float cls_p5[YOLO_CLASSES * (YOLO_SIZE / 32) * (YOLO_SIZE / 32)];
        float coe_p5[YOLO_MASK_COEFFS * (YOLO_SIZE / 32) * (YOLO_SIZE / 32)];
        float proto[YOLO_MASK_COEFFS * YOLO_PROTO_H * YOLO_PROTO_W];
    } out;
} frame;

#define box_p3    frame.out.box_p3
#define cls_p3    frame.out.cls_p3
#define coe_p3    frame.out.coe_p3
#define box_p4    frame.out.box_p4
#define cls_p4    frame.out.cls_p4
#define coe_p4    frame.out.coe_p4
#define box_p5    frame.out.box_p5
#define cls_p5    frame.out.cls_p5
#define coe_p5    frame.out.coe_p5
#define proto_out frame.out.proto

static const char *const OUT_NAME[N_OUTPUTS] = {
    "box_p3", "cls_p3", "coeff_p3",
    "box_p4", "cls_p4", "coeff_p4",
    "box_p5", "cls_p5", "coeff_p5",
    "proto"
};

int main(void) {
    board_init();
    board_uart_printf("yolov11n-seg v1.0 app\r\n");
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

    float *const out_buf[N_OUTPUTS] = {
        box_p3, cls_p3, coe_p3,
        box_p4, cls_p4, coe_p4,
        box_p5, cls_p5, coe_p5,
        proto_out
    };
    const uint32_t out_len[N_OUTPUTS] = {
        (uint32_t)(sizeof(box_p3) / sizeof(float)),
        (uint32_t)(sizeof(cls_p3) / sizeof(float)),
        (uint32_t)(sizeof(coe_p3) / sizeof(float)),
        (uint32_t)(sizeof(box_p4) / sizeof(float)),
        (uint32_t)(sizeof(cls_p4) / sizeof(float)),
        (uint32_t)(sizeof(coe_p4) / sizeof(float)),
        (uint32_t)(sizeof(box_p5) / sizeof(float)),
        (uint32_t)(sizeof(cls_p5) / sizeof(float)),
        (uint32_t)(sizeof(coe_p5) / sizeof(float)),
        (uint32_t)(sizeof(proto_out) / sizeof(float)),
    };
    const uint32_t in_len = (uint32_t)(YOLO_C * YOLO_H * YOLO_W);

    /* A detector cut of this same checkpoint has six outputs and no mask or
     * prototype head. Composing masks out of buffers such a program never
     * filled would print an occupancy grid that looks exactly like a real one,
     * so the shapes are read off the method and a disagreement stops the run.
     * A runtime holding no program answers 0, which is not a disagreement. */
    const uint32_t declared_in = et_method_input_numel(method, 0);
    if (declared_in != 0 && declared_in != in_len) {
        board_uart_printf("program takes %u input values, this app feeds %u\r\n",
                          (unsigned)declared_in, (unsigned)in_len);
        return 1;
    }
    for (int i = 0; i < N_OUTPUTS; i++) {
        const uint32_t declared = et_method_output_numel(method, i);
        if (declared != 0 && declared != out_len[i]) {
            board_uart_printf("program output %d (%s) holds %u values, this app reads %u\r\n",
                              i, OUT_NAME[i], (unsigned)declared, (unsigned)out_len[i]);
            return 1;
        }
    }
    board_uart_printf("ready\r\n");
#ifdef E8_SAMPLE_MODE
    static yolo_letterbox_t lb;
#endif

    yolo_rgb_t *const   rgb = &frame.in.rgb;
    yolo_input_t *const input = &frame.in.input;
    static yolo_det_t   dets[YOLO_MAX_DETS];
    static uint8_t      grid[YOLO_GRID_H][YOLO_GRID_W];

    while (1) {
#ifdef E8_SAMPLE_MODE
        {
            /* Sample mode: the host's image at its own size, letterboxed
             * here into the YOLO_SIZE square. */
            uint32_t w = 0, h = 0;
            const uint8_t *img = (const uint8_t *)e8fw_input(NULL, NULL, &w, &h);
            if (yolo_letterbox(img, w, h, rgb, &lb) != 0)
                e8fw_fail(E8FW_ERR_INPUT, w, "image size outside the letterbox range");
        }
#else
        if (board_camera_read_frame(rgb) != 0) continue;
#endif

        yolo_preprocess(rgb, input);

        if (et_method_set_input_float(method, 0, (const float *)input->chw,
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
        for (int i = 0; i < N_OUTPUTS; i++) {
            if (et_method_get_output_float(method, i, out_buf[i],
                                           out_len[i]) != ET_OK) {
                board_uart_printf("output %d (%s) refused\r\n", i, OUT_NAME[i]);
                return 1;
            }
        }

        const float *box[N_LEVELS]   = { box_p3, box_p4, box_p5 };
        const float *cls[N_LEVELS]   = { cls_p3, cls_p4, cls_p5 };
        const float *coeff[N_LEVELS] = { coe_p3, coe_p4, coe_p5 };

        const uint32_t n = yolo_decode_and_nms(box, cls,
                                               CONF_THRESH, IOU_THRESH,
                                               dets, YOLO_MAX_DETS);
        const float free_frac = yolo_compose_masks(dets, n, coeff, proto_out, grid);

        board_uart_printf("instances=%u free_space=%.1f%%\r\n",
                          (unsigned)n, (double)(free_frac * 100.0f));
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
        report_instances(dets, n, free_frac);
        e8fw_finish();
#endif
    }
    return 0;
}
