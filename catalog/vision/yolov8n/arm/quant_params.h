/* Generated from
 * arm/npu/yolov8n_<size>_ethosu85_quant_params.json. Do not edit by hand.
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
static const float YOLO_BOX_SCALE[3] = {0.0961999819f, 0.0784616023f, 0.0645435378f};
static const int   YOLO_BOX_ZP[3]    = {-68, -64, -63};
static const float YOLO_CLS_SCALE[3] = {0.107257426f, 0.154936731f, 0.153304756f};
static const int   YOLO_CLS_ZP[3]    = {126, 110, 108};

#elif YOLO_SIZE == 320
/* 320x320: 2100 anchors, reg_max 16, 80 classes. */
#define YOLO_IN_SCALE 0.00391965359f
#define YOLO_IN_ZP    (-128)

/* P3, P4, P5 (strides 8,16,32). */
static const float YOLO_BOX_SCALE[3] = {0.14997752f, 0.106164694f, 0.0850963742f};
static const int   YOLO_BOX_ZP[3]    = {-46, -45, -51};
static const float YOLO_CLS_SCALE[3] = {0.0247862078f, 0.0272767227f, 0.0259602536f};
static const int   YOLO_CLS_ZP[3]    = {-7, -18, -12};

#elif YOLO_SIZE == 384
/* 384x384: 3024 anchors, reg_max 16, 80 classes. */
#define YOLO_IN_SCALE 0.00391965359f
#define YOLO_IN_ZP    (-128)

/* P3, P4, P5 (strides 8,16,32). */
static const float YOLO_BOX_SCALE[3] = {0.0969637185f, 0.0772918686f, 0.072987318f};
static const int   YOLO_BOX_ZP[3]    = {-64, -62, -44};
static const float YOLO_CLS_SCALE[3] = {0.102946341f, 0.152173802f, 0.181531325f};
static const int   YOLO_CLS_ZP[3]    = {127, 111, 110};

#elif YOLO_SIZE == 448
/* 448x448: 4116 anchors, reg_max 16, 80 classes. */
#define YOLO_IN_SCALE 0.00391965359f
#define YOLO_IN_ZP    (-128)

/* P3, P4, P5 (strides 8,16,32). */
static const float YOLO_BOX_SCALE[3] = {0.0965694413f, 0.0767904222f, 0.0736967102f};
static const int   YOLO_BOX_ZP[3]    = {-62, -61, -42};
static const float YOLO_CLS_SCALE[3] = {0.100175813f, 0.146136403f, 0.168893889f};
static const int   YOLO_CLS_ZP[3]    = {127, 118, 108};

#elif YOLO_SIZE == 512
/* 512x512: 5376 anchors, reg_max 16, 80 classes. */
#define YOLO_IN_SCALE 0.00391965359f
#define YOLO_IN_ZP    (-128)

/* P3, P4, P5 (strides 8,16,32). */
static const float YOLO_BOX_SCALE[3] = {0.0948145613f, 0.075717099f, 0.0718320385f};
static const int   YOLO_BOX_ZP[3]    = {-62, -59, -44};
static const float YOLO_CLS_SCALE[3] = {0.101144575f, 0.14488636f, 0.161144599f};
static const int   YOLO_CLS_ZP[3]    = {127, 118, 108};

#elif YOLO_SIZE == 640
/* 640x640: 8400 anchors, reg_max 16, 80 classes. */
#define YOLO_IN_SCALE 0.00391965359f
#define YOLO_IN_ZP    (-128)

/* P3, P4, P5 (strides 8,16,32). */
static const float YOLO_BOX_SCALE[3] = {0.0916172862f, 0.075255692f, 0.069867447f};
static const int   YOLO_BOX_ZP[3]    = {-63, -58, -44};
static const float YOLO_CLS_SCALE[3] = {0.105823524f, 0.13939859f, 0.163755193f};
static const int   YOLO_CLS_ZP[3]    = {127, 118, 107};

#else
#error "no calibration for this YOLO_SIZE; see arm/npu/ for the exported resolutions"
#endif

#endif
