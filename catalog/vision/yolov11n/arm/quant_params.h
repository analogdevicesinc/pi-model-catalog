/* Generated from
 * arm/npu/yolov11n_<size>_ethosu85_quant_params.json. Do not edit by hand.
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
static const float YOLO_BOX_SCALE[3] = {0.106579736f, 0.0799982995f, 0.0656972975f};
static const int   YOLO_BOX_ZP[3]    = {-61, -64, -67};
static const float YOLO_CLS_SCALE[3] = {0.0974073559f, 0.152641699f, 0.141492039f};
static const int   YOLO_CLS_ZP[3]    = {127, 111, 107};

#elif YOLO_SIZE == 320
/* 320x320: 2100 anchors, reg_max 16, 80 classes. */
#define YOLO_IN_SCALE 0.00391965359f
#define YOLO_IN_ZP    (-128)

/* P3, P4, P5 (strides 8,16,32). */
static const float YOLO_BOX_SCALE[3] = {0.105659328f, 0.0789198577f, 0.0678274408f};
static const int   YOLO_BOX_ZP[3]    = {-58, -63, -61};
static const float YOLO_CLS_SCALE[3] = {0.099166818f, 0.136477202f, 0.159752771f};
static const int   YOLO_CLS_ZP[3]    = {127, 116, 109};

#elif YOLO_SIZE == 384
/* 384x384: 3024 anchors, reg_max 16, 80 classes. */
#define YOLO_IN_SCALE 0.00391965359f
#define YOLO_IN_ZP    (-128)

/* P3, P4, P5 (strides 8,16,32). */
static const float YOLO_BOX_SCALE[3] = {0.101908259f, 0.0777692273f, 0.0701919571f};
static const int   YOLO_BOX_ZP[3]    = {-59, -62, -53};
static const float YOLO_CLS_SCALE[3] = {0.102835774f, 0.135277271f, 0.156181484f};
static const int   YOLO_CLS_ZP[3]    = {127, 117, 107};

#elif YOLO_SIZE == 448
/* 448x448: 4116 anchors, reg_max 16, 80 classes. */
#define YOLO_IN_SCALE 0.00391965359f
#define YOLO_IN_ZP    (-128)

/* P3, P4, P5 (strides 8,16,32). */
static const float YOLO_BOX_SCALE[3] = {0.101592734f, 0.0780769065f, 0.074649699f};
static const int   YOLO_BOX_ZP[3]    = {-55, -61, -46};
static const float YOLO_CLS_SCALE[3] = {0.100125f, 0.145925745f, 0.150046915f};
static const int   YOLO_CLS_ZP[3]    = {127, 113, 105};

#elif YOLO_SIZE == 512
/* 512x512: 5376 anchors, reg_max 16, 80 classes. */
#define YOLO_IN_SCALE 0.00391965359f
#define YOLO_IN_ZP    (-128)

/* P3, P4, P5 (strides 8,16,32). */
static const float YOLO_BOX_SCALE[3] = {0.100905798f, 0.0765169337f, 0.0736432672f};
static const int   YOLO_BOX_ZP[3]    = {-55, -59, -43};
static const float YOLO_CLS_SCALE[3] = {0.0980557129f, 0.154398113f, 0.149437204f};
static const int   YOLO_CLS_ZP[3]    = {127, 112, 107};

#elif YOLO_SIZE == 640
/* 640x640: 8400 anchors, reg_max 16, 80 classes. */
#define YOLO_IN_SCALE 0.00391965359f
#define YOLO_IN_ZP    (-128)

/* P3, P4, P5 (strides 8,16,32). */
static const float YOLO_BOX_SCALE[3] = {0.0967301652f, 0.075192377f, 0.071621716f};
static const int   YOLO_BOX_ZP[3]    = {-54, -58, -45};
static const float YOLO_CLS_SCALE[3] = {0.0981067419f, 0.131131142f, 0.149906397f};
static const int   YOLO_CLS_ZP[3]    = {127, 118, 107};

#else
#error "no calibration for this YOLO_SIZE; see arm/npu/ for the exported resolutions"
#endif

#endif
