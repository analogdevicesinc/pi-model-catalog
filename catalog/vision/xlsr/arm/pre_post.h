/* Copyright © 2026 Analog Devices, Inc. */
#ifndef XLSR_PRE_POST_H
#define XLSR_PRE_POST_H

#include <stdint.h>

#define XL_IN_W   128
#define XL_IN_H   128
#define XL_OUT_W  512
#define XL_OUT_H  512
#define XL_C      3
#define XL_SCALE  4

/* Output quantization of npu/xlsr_ethosu85.pte and npu/xlsr_ethosu55-256.pte, as their manifests record it under
 * `outputs`: value = (code - XL_OUT_ZERO_POINT) * XL_OUT_SCALE, with value the RGB
 * CHW image in [0, 1]. */
#define XL_OUT_SCALE       0.004946368280798197f
#define XL_OUT_ZERO_POINT  (-107)

/* Low-res input tile: RGB HWC uint8 in [0, 255]. */
typedef struct { uint8_t rgb[XL_IN_H][XL_IN_W][XL_C]; } xl_lr_t;

/* Network input: RGB CHW float in [0, 1], the scale the program's input tensor is on. */
typedef struct { float chw[XL_C][XL_IN_H][XL_IN_W]; } xl_input_t;

/* Network output: the program's RGB CHW int8 codes, x4 upscaled. */
typedef struct { int8_t chw[XL_C][XL_OUT_H][XL_OUT_W]; } xl_output_t;

/* Super-resolved tile: RGB HWC uint8, ready for the display/framebuffer. */
typedef struct { uint8_t rgb[XL_OUT_H][XL_OUT_W][XL_C]; } xl_hr_t;

/* RGB HWC uint8 low-res tile -> RGB CHW float network input in [0, 1]. */
void xl_preprocess(const xl_lr_t *lr, xl_input_t *out);

/* RGB CHW int8 network output -> RGB HWC uint8 super-resolved tile, each code
 * dequantized with XL_OUT_SCALE / XL_OUT_ZERO_POINT and clamped to [0, 255].
 * Returns the sum of every output byte. */
uint64_t xl_postprocess(const xl_output_t *net, xl_hr_t *hr);

/* The front end python/demo.py applies to a whole image, as OpenCV computes it.
 * xl_reference: the centre square of an RGB HWC image of w x h pixels, resized
 * to the 512x512 reference with OpenCV's INTER_CUBIC. Returns 0, or -1 for an
 * empty image. */
int xl_reference(const uint8_t *rgb, uint32_t w, uint32_t h, xl_hr_t *ref);

/* The 512x512 reference to the 128x128 tile, OpenCV's INTER_AREA at the exact
 * factor 4 (the mean of each 4x4 block, rounded half to even). */
void xl_area_down(const xl_hr_t *ref, xl_lr_t *lr);

/* PSNR in dB against the reference, as python/demo.py computes it (99 when the
 * images are equal). xl_psnr_sr reads the super-resolved pixels straight from
 * the program's codes, the pixels xl_postprocess writes, and stores their sum
 * in *sum when sum is not NULL. xl_psnr_bicubic upscales the tile with OpenCV's
 * INTER_CUBIC row by row, the baseline the demo prints beside it. */
double xl_psnr_sr(const xl_output_t *net, const xl_hr_t *ref, uint64_t *sum);
double xl_psnr_bicubic(const xl_lr_t *lr, const xl_hr_t *ref);

#endif
