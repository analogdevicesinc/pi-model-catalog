/* Generated from
 * arm/npu/yolov10n_<size>_ethosu85_quant_params.json. Do not edit by hand.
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
static const float YOLO_BOX_SCALE[3] = {0.0854564905f, 0.0685095191f, 0.0557187013f};
static const int   YOLO_BOX_ZP[3]    = {-71, -69, -71};
static const float YOLO_CLS_SCALE[3] = {0.0926876888f, 0.129407555f, 0.101131573f};
static const int   YOLO_CLS_ZP[3]    = {127, 108, 101};

#elif YOLO_SIZE == 320
/* 320x320: 2100 anchors, reg_max 16, 80 classes. */
#define YOLO_IN_SCALE 0.00391965359f
#define YOLO_IN_ZP    (-128)

/* P3, P4, P5 (strides 8,16,32). */
static const float YOLO_BOX_SCALE[3] = {0.0838547349f, 0.0675263926f, 0.0564429648f};
static const int   YOLO_BOX_ZP[3]    = {-72, -70, -68};
static const float YOLO_CLS_SCALE[3] = {0.0923605114f, 0.128138438f, 0.106074847f};
static const int   YOLO_CLS_ZP[3]    = {127, 107, 98};

#elif YOLO_SIZE == 384
/* 384x384: 3024 anchors, reg_max 16, 80 classes. */
#define YOLO_IN_SCALE 0.00391965359f
#define YOLO_IN_ZP    (-128)

/* P3, P4, P5 (strides 8,16,32). */
static const float YOLO_BOX_SCALE[3] = {0.0824530199f, 0.0664609596f, 0.0577927269f};
static const int   YOLO_BOX_ZP[3]    = {-70, -69, -63};
static const float YOLO_CLS_SCALE[3] = {0.092016615f, 0.127066672f, 0.107159562f};
static const int   YOLO_CLS_ZP[3]    = {127, 104, 99};

#elif YOLO_SIZE == 448
/* 448x448: 4116 anchors, reg_max 16, 80 classes. */
#define YOLO_IN_SCALE 0.00391965359f
#define YOLO_IN_ZP    (-128)

/* P3, P4, P5 (strides 8,16,32). */
static const float YOLO_BOX_SCALE[3] = {0.0812816545f, 0.0653852597f, 0.0590960979f};
static const int   YOLO_BOX_ZP[3]    = {-69, -68, -61};
static const float YOLO_CLS_SCALE[3] = {0.0906744152f, 0.123215668f, 0.106487133f};
static const int   YOLO_CLS_ZP[3]    = {127, 107, 100};

#elif YOLO_SIZE == 512
/* 512x512: 5376 anchors, reg_max 16, 80 classes. */
#define YOLO_IN_SCALE 0.00391965359f
#define YOLO_IN_ZP    (-128)

/* P3, P4, P5 (strides 8,16,32). */
static const float YOLO_BOX_SCALE[3] = {0.0800876245f, 0.0644720569f, 0.0568221211f};
static const int   YOLO_BOX_ZP[3]    = {-69, -69, -64};
static const float YOLO_CLS_SCALE[3] = {0.0906467959f, 0.118081048f, 0.104826733f};
static const int   YOLO_CLS_ZP[3]    = {127, 108, 104};

#elif YOLO_SIZE == 640
/* 640x640: 8400 anchors, reg_max 16, 80 classes. */
#define YOLO_IN_SCALE 0.00391965359f
#define YOLO_IN_ZP    (-128)

/* P3, P4, P5 (strides 8,16,32). */
static const float YOLO_BOX_SCALE[3] = {0.0773021504f, 0.0643959194f, 0.0551955625f};
static const int   YOLO_BOX_ZP[3]    = {-69, -65, -64};
static const float YOLO_CLS_SCALE[3] = {0.091287367f, 0.115233377f, 0.104096867f};
static const int   YOLO_CLS_ZP[3]    = {127, 104, 104};

#else
#error "no calibration for this YOLO_SIZE; see arm/npu/ for the exported resolutions"
#endif

#endif
