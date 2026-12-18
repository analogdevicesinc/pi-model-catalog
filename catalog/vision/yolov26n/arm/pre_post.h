#ifndef YOLO_PRE_POST_H
#define YOLO_PRE_POST_H

#include <stdint.h>

/*
 * YOLO26 pre/post-processing for the ExecuTorch -> Ethos-U85 all-NPU
 * deployment. The program carries YOLO26's one-to-many Detect branch
 * (reg_max = 1, so each box side is one value, not a DFL distribution); the
 * NMS-free one-to-one branch is not in it.
 *
 * The .pte (arm/npu/<id>_<YOLO_SIZE>_ethosu85.pte, the size below) runs the backbone + neck
 * + the 6 raw Detect-head convs on the NPU: Vela places every compute operator
 * on the U85, and what stays on the Cortex-M55 is the program's own boundary,
 * the quantise on the input and the dequantise on each of the 6 heads. The
 * method therefore takes one float32 tensor and hands back 6 float32 tensors,
 * box + class per stride level, already dequantised.
 * arm/npu/quant_params.json records the int8 scales that boundary applies.
 * Box decode + sigmoid + class-aware NMS run here on the Cortex-M55.
 *
 * Output tensor order (ExecuTorch method output index):
 *   0 box_p3  1 cls_p3  2 box_p4  3 cls_p4  4 box_p5  5 cls_p5
 *
 * Element layout, input and output: linear C-contiguous NCHW float32.
 * Channel c of grid cell (gy,gx) is at c*grid*grid + gy*grid + gx. It is
 * NOT NHWC. The Ethos-U reads and writes feature maps NHWC internally,
 * but the ARM backend's dim-order conversion sits inside the partition,
 * so the tensor the host stages and the tensor it reads back are torch's
 * own NCHW. Measured on silicon; arm/npu/quant_params.json
 * carries the same statement in "output_layout".
 */

/*
 * Input resolution. Every buffer, grid and quant constant below is derived
 * from it, so it MUST match the .pte the board build links. The build
 * passes -DNPU_SIZE=<n> to CMake, which defines YOLO_SIZE here, so
 * overriding NPU_SIZE re-sizes the C side with it. The fallback is
 * arm/CMakeLists.txt's own NPU_SIZE default, used only when this file is
 * compiled without arm/CMakeLists.txt,
 * which always defines it.
 */
#ifndef YOLO_SIZE
#define YOLO_SIZE     448
#endif
#if (YOLO_SIZE % 32) != 0
#error "YOLO_SIZE must be a multiple of 32: the stride-32 level needs YOLO_SIZE/32 cells"
#endif

#define YOLO_H        YOLO_SIZE
#define YOLO_W        YOLO_SIZE
#define YOLO_C        3
#define YOLO_CLASSES  80
#define YOLO_NL       3      /* stride levels 8/16/32 */
/* DFL bins per box side, taken from the checkpoint's Detect.reg_max. YOLO26
 * regresses the box distances directly (reg_max = 1, dfl = Identity), so its
 * box head is 4 channels per cell, not 64. */
#define YOLO_REG_MAX  1
#define YOLO_BOX_CH   (4 * YOLO_REG_MAX)   /* box channels per grid cell */
#define YOLO_MAX_DETS 32

/* Grid size (H=W) per stride level, derived from the input resolution. */
#define YOLO_G_P3     (YOLO_SIZE / 8)
#define YOLO_G_P4     (YOLO_SIZE / 16)
#define YOLO_G_P5     (YOLO_SIZE / 32)

extern const uint16_t YOLO_GRID[YOLO_NL];    /* {S/8, S/16, S/32} */
extern const uint16_t YOLO_STRIDE[YOLO_NL];  /* {8,16,32}        */

typedef struct { uint8_t rgb[YOLO_H][YOLO_W][YOLO_C]; } yolo_rgb_t;
/* Model input feature map: float32 CHW in [0, 1]. The program quantises it
 * to int8 itself, at its own boundary. */
typedef struct { float chw[YOLO_C][YOLO_H][YOLO_W]; } yolo_input_t;

typedef struct {
    float    x1, y1, x2, y2;   /* pixel coords in the YOLO_W x YOLO_H input */
    float    score;
    uint16_t class_id;         /* 0..79 */
} yolo_det_t;

/* uint8 HWC RGB [0,255] -> float32 CHW in [0,1]: v = rgb / 255. */
void yolo_preprocess(const yolo_rgb_t *rgb, yolo_input_t *out);

/* Decode the 6 float32 head tensors into detections above `conf`, then
 * class-aware greedy NMS at `iou`. `box`/`cls` are indexed by level
 * (P3,P4,P5), each pointing at [ch*grid*grid] linear NCHW floats. The box channels are DFL bins when YOLO_REG_MAX > 1 and ltrb distances when
 * it is 1. 
 * Returns the number of surviving detections (0..max_out). */
uint32_t yolo_decode(const float *box[YOLO_NL],
                     const float *cls[YOLO_NL],
                     float conf, float iou,
                     yolo_det_t *out, uint32_t max_out);

/* Letterbox geometry: where an image of any size sits in the YOLO_SIZE
 * square, so detections can be mapped back to the image's own pixels. */
typedef struct {
    uint32_t src_w, src_h;   /* source image */
    uint32_t new_w, new_h;   /* its size inside the square */
    int32_t  pad_x, pad_y;   /* left and top padding */
    float    gain;           /* new / source */
} yolo_letterbox_t;

/* Fit an HWC RGB888 image of any size into the YOLO_SIZE square the way
 * Ultralytics' predictor letterboxes before inference: scale by
 * min(S/h, S/w) with the size rounded half to even, bilinear sampling at
 * pixel centres (11-bit fixed-point weights, no antialiasing), centred, the
 * border filled with 114. Returns 0, or -1 for an empty or oversized image. */
int yolo_letterbox(const uint8_t *src, uint32_t w, uint32_t h,
                   yolo_rgb_t *dst, yolo_letterbox_t *geo);

/* Map detections from the YOLO_SIZE square back to source-image pixels:
 * remove the padding, divide by the gain, clip to the image. */
void yolo_unletterbox(yolo_det_t *dets, uint32_t n, const yolo_letterbox_t *geo);

#endif
