/* Generated from
 * arm/npu/yolov5n_<size>_ethosu85_quant_params.json. Do not edit by hand.
 *
 * One block per exported resolution. Each resolution is a separate PT2E
 * calibration, so its scales and zero-points differ from the others';
 * YOLO_SIZE (NPU_SIZE, set through CMake) selects the block that
 * belongs to the .pte actually being flashed. Exported here:
 *   256, 320, 448, 512, 640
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
static const float YOLO_BOX_SCALE[3] = {0.101984747f, 0.0811657608f, 0.0672816187f};
static const int   YOLO_BOX_ZP[3]    = {-58, -65, -64};
static const float YOLO_CLS_SCALE[3] = {0.0958971232f, 0.134479463f, 0.172238648f};
static const int   YOLO_CLS_ZP[3]    = {127, 117, 111};

#elif YOLO_SIZE == 320
/* 320x320: 2100 anchors, reg_max 16, 80 classes. */
#define YOLO_IN_SCALE 0.00391965359f
#define YOLO_IN_ZP    (-128)

/* P3, P4, P5 (strides 8,16,32). */
static const float YOLO_BOX_SCALE[3] = {0.101149738f, 0.0807497129f, 0.0701865554f};
static const int   YOLO_BOX_ZP[3]    = {-57, -60, -56};
static const float YOLO_CLS_SCALE[3] = {0.0943529829f, 0.13880977f, 0.180490777f};
static const int   YOLO_CLS_ZP[3]    = {127, 119, 112};

#elif YOLO_SIZE == 448
/* 448x448: 4116 anchors, reg_max 16, 80 classes. */
#define YOLO_IN_SCALE 0.00391965359f
#define YOLO_IN_ZP    (-128)

/* P3, P4, P5 (strides 8,16,32). */
static const float YOLO_BOX_SCALE[3] = {0.0968502685f, 0.0803104416f, 0.0722565427f};
static const int   YOLO_BOX_ZP[3]    = {-57, -56, -49};
static const float YOLO_CLS_SCALE[3] = {0.0947276652f, 0.129150227f, 0.178709507f};
static const int   YOLO_CLS_ZP[3]    = {127, 120, 112};

#elif YOLO_SIZE == 512
/* 512x512: 5376 anchors, reg_max 16, 80 classes. */
#define YOLO_IN_SCALE 0.00391965359f
#define YOLO_IN_ZP    (-128)

/* P3, P4, P5 (strides 8,16,32). */
static const float YOLO_BOX_SCALE[3] = {0.0964067504f, 0.0779472515f, 0.0724225864f};
static const int   YOLO_BOX_ZP[3]    = {-56, -57, -45};
static const float YOLO_CLS_SCALE[3] = {0.0940366834f, 0.142157242f, 0.177876249f};
static const int   YOLO_CLS_ZP[3]    = {127, 108, 109};

#elif YOLO_SIZE == 640
/* 640x640: 8400 anchors, reg_max 16, 80 classes. */
#define YOLO_IN_SCALE 0.00391965359f
#define YOLO_IN_ZP    (-128)

/* P3, P4, P5 (strides 8,16,32). */
static const float YOLO_BOX_SCALE[3] = {0.0938197598f, 0.0779017508f, 0.0709430948f};
static const int   YOLO_BOX_ZP[3]    = {-55, -53, -45};
static const float YOLO_CLS_SCALE[3] = {0.0940543264f, 0.119356304f, 0.160047963f};
static const int   YOLO_CLS_ZP[3]    = {127, 118, 110};

#else
#error "no calibration for this YOLO_SIZE; see arm/npu/ for the exported resolutions"
#endif

#endif
