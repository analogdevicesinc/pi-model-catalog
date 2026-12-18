/* Copyright © 2026 Analog Devices, Inc. */
#ifndef IMAGENET_PRE_POST_H
#define IMAGENET_PRE_POST_H

#include <stdint.h>

#define IMAGENET_H 224
#define IMAGENET_W 224
#define IMAGENET_C 3
#define IMAGENET_CLASSES 1000

typedef struct { uint8_t rgb[IMAGENET_H][IMAGENET_W][IMAGENET_C]; } imagenet_rgb_t;
typedef struct { float chw[IMAGENET_C][IMAGENET_H][IMAGENET_W]; } imagenet_input_t;
typedef struct { uint16_t class_idx; float probability; } imagenet_result_t;

void imagenet_preprocess(const imagenet_rgb_t *rgb, imagenet_input_t *out);
/* Resize filters, as Pillow names them. */
#define IMAGENET_FILTER_BILINEAR 0
#define IMAGENET_FILTER_BICUBIC  1

/* Resize a packed RGB888 image (w x h) so its short side is short_side, as
 * torchvision's Resize does with Pillow (antialiased), and take the centred
 * IMAGENET_W x IMAGENET_H crop. Returns 0, or -1 when the image is smaller
 * than the crop or more than 10x (bicubic) / 20x (bilinear) the resized size. */
int imagenet_resize_crop(const uint8_t *src, uint32_t w, uint32_t h,
                         uint32_t short_side, int filter, imagenet_rgb_t *out);
void imagenet_topk(const float *logits, imagenet_result_t *results, uint32_t k);

#endif
