#ifndef YOLOV11N_SEG_PRE_POST_H
#define YOLOV11N_SEG_PRE_POST_H

#include <stdint.h>

/*
 * YOLOv11n-seg pre/post-processing helpers.
 *
 * Input:  YOLO_SIZE x YOLO_SIZE RGB from the camera pipeline (HWC uint8).
 * Output: DFL-decoded + NMS-filtered boxes with per-box COCO class id and
 *         confidence, plus per-instance binary masks composed from the
 *         stride-4 prototype head, collapsed into a 64x64 occupancy grid.
 *
 * The Ethos-U85 program under arm/npu/ is the Segment head cut at its raw
 * convs: per stride level a box tensor (DFL logits), a class tensor and a
 * mask-coefficient tensor, plus one stride-4 prototype tensor, ten in all.
 * Its method takes one float32 tensor and hands all ten back as float32; the
 * quantise on the input and the dequantise on each output are the program's
 * own boundary and run on the Cortex-M55.
 *
 * Method output order:
 *   0 box_p3  1 cls_p3  2 coeff_p3
 *   3 box_p4  4 cls_p4  5 coeff_p4
 *   6 box_p5  7 cls_p5  8 coeff_p5
 *   9 proto
 *
 * Element layout: linear C-contiguous NCHW. Channel c of grid cell (gy,gx) is
 * at c*grid*grid + gy*grid + gx, not NHWC.
 */

/*
 * Deployment resolution. The anchor count, the prototype resolution and the
 * input buffer all derive from it, so it must match the graph being run.
 * The board build passes -DNPU_SIZE=<n> to CMake, which defines it here.
 *
 * This is NOT metadata.yaml's `input.shape`, and the difference is deliberate.
 * metadata.yaml declares the model's native 640x640; arm/npu/ ships builds at
 * 256/320/384/448/512/640 and the default below is 256 because the 64x64
 * occupancy grid is written for it. Build another size by
 * passing the matching -DNPU_SIZE and the matching .pte together.
 */
#ifndef YOLO_SIZE
#define YOLO_SIZE    256
#endif
#if (YOLO_SIZE % 32) != 0
#error "YOLO_SIZE must be a multiple of 32: the stride-32 level needs YOLO_SIZE/32 cells"
#endif

#define YOLO_H       YOLO_SIZE
#define YOLO_W       YOLO_SIZE
#define YOLO_C       3
#define YOLO_CLASSES 80

/* Head geometry: three strides with (S/8)^2 + (S/16)^2 + (S/32)^2 anchors,
 * 1344 at 256x256. DFL encodes each box edge as a 16-bin distribution. The
 * seg branch adds 32 mask coefficients per anchor and a 32-channel prototype
 * tensor at stride 4. */
#define YOLO_NUM_ANCHORS  ((YOLO_SIZE / 8) * (YOLO_SIZE / 8) +   \
                           (YOLO_SIZE / 16) * (YOLO_SIZE / 16) + \
                           (YOLO_SIZE / 32) * (YOLO_SIZE / 32))
#define YOLO_REG_MAX      16
#define YOLO_MAX_DETS     32
#define YOLO_MASK_COEFFS  32
#define YOLO_PROTO_H      (YOLO_SIZE / 4)
#define YOLO_PROTO_W      (YOLO_SIZE / 4)

/* Occupancy grid output: a fixed 64x64 grid, and yolo_compose_masks writes
 * prototype cells into it 1:1, which only holds
 * while the prototype resolution IS 64x64, i.e. at YOLO_SIZE 256. Any other
 * deployment size needs a resample step that does not exist yet, so refuse at
 * compile time rather than silently writing a different-sized grid. */
#define YOLO_GRID_H  64
#define YOLO_GRID_W  64
#if YOLO_PROTO_H != YOLO_GRID_H || YOLO_PROTO_W != YOLO_GRID_W
#error "yolo_compose_masks maps prototype cells to occupancy cells 1:1; that holds only at YOLO_SIZE 256"
#endif

typedef struct { uint8_t rgb[YOLO_H][YOLO_W][YOLO_C]; } yolo_rgb_t;
typedef struct { float chw[YOLO_C][YOLO_H][YOLO_W]; }   yolo_input_t;

typedef struct {
    float    x1, y1, x2, y2;   /* pixel coords in the 256x256 input */
    float    score;            /* class confidence after sigmoid */
    uint16_t class_id;         /* 0..79 */
    uint16_t level;            /* stride level 0=P3, 1=P4, 2=P5 */
    uint32_t cell;             /* gy*grid + gx within that level's plane */
} yolo_det_t;

/* Normalize uint8 HWC RGB in [0,255] to float CHW in [0,1]. */
void yolo_preprocess(const yolo_rgb_t *rgb, yolo_input_t *out);

/* Decode the per-level head tensors into candidate detections.
 *
 * Inputs:
 *   box:       per level, (4*YOLO_REG_MAX, grid, grid) DFL logits, NCHW.
 *   cls:       per level, (YOLO_CLASSES, grid, grid) class logits, pre-sigmoid.
 *   conf:      class score threshold (applied after sigmoid, e.g. 0.25).
 *   iou:       NMS IoU threshold (e.g. 0.7).
 *   out:       output buffer with capacity `max_out`; each entry records its
 *               level and cell so the caller can look up mask coefficients.
 *   max_out:   capacity (typically YOLO_MAX_DETS).
 *
 * Returns: number of surviving detections (0..max_out).
 */
uint32_t yolo_decode_and_nms(const float *box[3],
                             const float *cls[3],
                             float conf,
                             float iou,
                             yolo_det_t *out,
                             uint32_t max_out);

/* Compose per-instance masks and collapse them into the occupancy grid.
 *
 * For each detection: mask = sigmoid(coeffs[anchor] . protos), thresholded
 * at 0.5 and cropped to the (box / 4) rectangle in prototype space. The
 * union of all instance masks marks occupied cells in `grid` (1 = obstacle,
 * 0 = free).
 *
 * Inputs:
 *   dets:   NMS survivors from yolo_decode_and_nms.
 *   n:      number of detections.
 *   coeffs: per level, (YOLO_MASK_COEFFS, grid, grid) coefficients, NCHW.
 *   protos: (YOLO_MASK_COEFFS, YOLO_PROTO_H, YOLO_PROTO_W) prototypes.
 *   grid:   output occupancy grid (YOLO_GRID_H x YOLO_GRID_W).
 *
 * Returns: free-space fraction of the frame in [0, 1].
 */
float yolo_compose_masks(const yolo_det_t *dets,
                         uint32_t n,
                         const float *coeffs[3],
                         const float *protos,
                         uint8_t grid[YOLO_GRID_H][YOLO_GRID_W]);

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
