/* Generated from
 * arm/npu/yolov26n_<size>_ethosu85_quant_params.json. Do not edit by hand.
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
/* 256x256: 1344 anchors, reg_max 1, 80 classes. */
#define YOLO_IN_SCALE 0.00391965359f
#define YOLO_IN_ZP    (-128)

/* P3, P4, P5 (strides 8,16,32). */
static const float YOLO_BOX_SCALE[3] = {0.0449103937f, 0.0453402027f, 0.0312559716f};
static const int   YOLO_BOX_ZP[3]    = {-112, -124, -127};
static const float YOLO_CLS_SCALE[3] = {0.12752074f, 0.19199124f, 0.262428373f};
static const int   YOLO_CLS_ZP[3]    = {127, 116, 118};

#elif YOLO_SIZE == 320
/* 320x320: 2100 anchors, reg_max 1, 80 classes. */
#define YOLO_IN_SCALE 0.00391965359f
#define YOLO_IN_ZP    (-128)

/* P3, P4, P5 (strides 8,16,32). */
static const float YOLO_BOX_SCALE[3] = {0.0447373986f, 0.0489061661f, 0.0408360064f};
static const int   YOLO_BOX_ZP[3]    = {-114, -125, -126};
static const float YOLO_CLS_SCALE[3] = {0.127784073f, 0.195661381f, 0.293498516f};
static const int   YOLO_CLS_ZP[3]    = {127, 117, 118};

#elif YOLO_SIZE == 384
/* 384x384: 3024 anchors, reg_max 1, 80 classes. */
#define YOLO_IN_SCALE 0.00391965359f
#define YOLO_IN_ZP    (-128)

/* P3, P4, P5 (strides 8,16,32). */
static const float YOLO_BOX_SCALE[3] = {0.0455379784f, 0.0489406399f, 0.0491340049f};
static const int   YOLO_BOX_ZP[3]    = {-115, -125, -128};
static const float YOLO_CLS_SCALE[3] = {0.122030206f, 0.203005686f, 0.325890213f};
static const int   YOLO_CLS_ZP[3]    = {127, 113, 119};

#elif YOLO_SIZE == 448
/* 448x448: 4116 anchors, reg_max 1, 80 classes. */
#define YOLO_IN_SCALE 0.00391965359f
#define YOLO_IN_ZP    (-128)

/* P3, P4, P5 (strides 8,16,32). */
static const float YOLO_BOX_SCALE[3] = {0.0459781028f, 0.0493683144f, 0.0558685064f};
static const int   YOLO_BOX_ZP[3]    = {-114, -125, -126};
static const float YOLO_CLS_SCALE[3] = {0.123382419f, 0.18496342f, 0.32983619f};
static const int   YOLO_CLS_ZP[3]    = {127, 120, 119};

#elif YOLO_SIZE == 512
/* 512x512: 5376 anchors, reg_max 1, 80 classes. */
#define YOLO_IN_SCALE 0.00391965359f
#define YOLO_IN_ZP    (-128)

/* P3, P4, P5 (strides 8,16,32). */
static const float YOLO_BOX_SCALE[3] = {0.0462388396f, 0.0507239215f, 0.058471825f};
static const int   YOLO_BOX_ZP[3]    = {-116, -125, -127};
static const float YOLO_CLS_SCALE[3] = {0.120525315f, 0.183356628f, 0.340935707f};
static const int   YOLO_CLS_ZP[3]    = {127, 120, 116};

#elif YOLO_SIZE == 640
/* 640x640: 8400 anchors, reg_max 1, 80 classes. */
#define YOLO_IN_SCALE 0.00391965359f
#define YOLO_IN_ZP    (-128)

/* P3, P4, P5 (strides 8,16,32). */
static const float YOLO_BOX_SCALE[3] = {0.0463176928f, 0.0524526052f, 0.0684059262f};
static const int   YOLO_BOX_ZP[3]    = {-116, -125, -128};
static const float YOLO_CLS_SCALE[3] = {0.119700626f, 0.189376816f, 0.333414495f};
static const int   YOLO_CLS_ZP[3]    = {127, 115, 114};

#else
#error "no calibration for this YOLO_SIZE; see arm/npu/ for the exported resolutions"
#endif

#endif
