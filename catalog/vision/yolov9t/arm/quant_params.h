/* Generated from
 * arm/npu/yolov9t_<size>_ethosu85_quant_params.json. Do not edit by hand.
 *
 * One block per exported resolution. Each resolution is a separate PT2E
 * calibration, so its scales and zero-points differ from the others';
 * YOLO_SIZE (NPU_SIZE, set through CMake) selects the block that
 * belongs to the .pte actually being flashed. Exported here:
 *   256, 320, 384, 448, 512, 640
 *
 * Head order is the ExecuTorch method-output order that app.c indexes:
 *   0 box_p3  1 cls_p3  2 box_p4  3 cls_p4  4 box_p5  5 cls_p5
 */
#ifndef YOLO_QUANT_PARAMS_H
#define YOLO_QUANT_PARAMS_H

#include "pre_post.h"   /* YOLO_SIZE */

#if YOLO_SIZE == 256
/* 256x256: 1344 anchors, reg_max 16, 80 classes. */
#define YOLO_IN_SCALE 0.00391965359f
#define YOLO_IN_ZP    (-128)

/* P3, P4, P5 (strides 8,16,32). */
static const float YOLO_BOX_SCALE[3] = {0.0843952969f, 0.0807498842f, 0.0594562665f};
static const int   YOLO_BOX_ZP[3]    = {-62, -59, -62};
static const float YOLO_CLS_SCALE[3] = {0.12168479f, 0.164863274f, 0.123713747f};
static const int   YOLO_CLS_ZP[3]    = {123, 106, 103};

#elif YOLO_SIZE == 320
/* 320x320: 2100 anchors, reg_max 16, 80 classes. */
#define YOLO_IN_SCALE 0.00391965359f
#define YOLO_IN_ZP    (-128)

/* P3, P4, P5 (strides 8,16,32). */
static const float YOLO_BOX_SCALE[3] = {0.083134301f, 0.0783020332f, 0.0613713451f};
static const int   YOLO_BOX_ZP[3]    = {-62, -59, -58};
static const float YOLO_CLS_SCALE[3] = {0.114493519f, 0.162269995f, 0.126454815f};
static const int   YOLO_CLS_ZP[3]    = {123, 109, 108};

#elif YOLO_SIZE == 384
/* 384x384: 3024 anchors, reg_max 16, 80 classes. */
#define YOLO_IN_SCALE 0.00391965359f
#define YOLO_IN_ZP    (-128)

/* P3, P4, P5 (strides 8,16,32). */
static const float YOLO_BOX_SCALE[3] = {0.0823648795f, 0.0785687789f, 0.0623202771f};
static const int   YOLO_BOX_ZP[3]    = {-60, -57, -54};
static const float YOLO_CLS_SCALE[3] = {0.110508576f, 0.157013372f, 0.134738222f};
static const int   YOLO_CLS_ZP[3]    = {123, 110, 104};

#elif YOLO_SIZE == 448
/* 448x448: 4116 anchors, reg_max 16, 80 classes. */
#define YOLO_IN_SCALE 0.00391965359f
#define YOLO_IN_ZP    (-128)

/* P3, P4, P5 (strides 8,16,32). */
static const float YOLO_BOX_SCALE[3] = {0.0816216692f, 0.0767670572f, 0.0614199713f};
static const int   YOLO_BOX_ZP[3]    = {-59, -56, -55};
static const float YOLO_CLS_SCALE[3] = {0.108960479f, 0.152953833f, 0.136705533f};
static const int   YOLO_CLS_ZP[3]    = {123, 110, 103};

#elif YOLO_SIZE == 512
/* 512x512: 5376 anchors, reg_max 16, 80 classes. */
#define YOLO_IN_SCALE 0.00391965359f
#define YOLO_IN_ZP    (-128)

/* P3, P4, P5 (strides 8,16,32). */
static const float YOLO_BOX_SCALE[3] = {0.0808920115f, 0.0751451403f, 0.0620179139f};
static const int   YOLO_BOX_ZP[3]    = {-59, -56, -52};
static const float YOLO_CLS_SCALE[3] = {0.105617449f, 0.153458431f, 0.138185114f};
static const int   YOLO_CLS_ZP[3]    = {127, 108, 101};

#elif YOLO_SIZE == 640
/* 640x640: 8400 anchors, reg_max 16, 80 classes. */
#define YOLO_IN_SCALE 0.00391965359f
#define YOLO_IN_ZP    (-128)

/* P3, P4, P5 (strides 8,16,32). */
static const float YOLO_BOX_SCALE[3] = {0.0780470967f, 0.0723963678f, 0.0598260537f};
static const int   YOLO_BOX_ZP[3]    = {-59, -58, -52};
static const float YOLO_CLS_SCALE[3] = {0.107414246f, 0.142896309f, 0.135681063f};
static const int   YOLO_CLS_ZP[3]    = {127, 116, 101};

#else
#error "no calibration for this YOLO_SIZE; see arm/npu/ for the exported resolutions"
#endif

#endif
