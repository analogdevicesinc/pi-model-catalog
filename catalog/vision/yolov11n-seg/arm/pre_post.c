/*
 * YOLOv11n-seg preprocess (HWC uint8 -> CHW float, scale 0-1) and
 * postprocess (DFL decode + class sigmoid + NMS + prototype-mask
 * composition into the 64x64 occupancy grid).
 *
 * The program hands back ten float32 tensors: box, class and mask-coefficient
 * per stride level, plus the stride-4 prototypes. Each is linear C-contiguous
 * NCHW, so a cell's channels are one plane apart rather than adjacent.
 *
 * The camera pipeline upstream is responsible for delivering a
 * YOLO_SIZE x YOLO_SIZE RGB frame. If the source sensor is a different size,
 * the ISP / capture driver must letterbox before calling into yolo_preprocess.
 */

#include "pre_post.h"

#include <math.h>
#include <string.h>

/* Stride layout, derived from the deployment resolution: (S/8)^2 anchors at
 * stride 8, (S/16)^2 at 16, (S/32)^2 at 32. 1024 + 256 + 64 = 1344 at 256. */
#define N_STRIDE_0 ((YOLO_SIZE / 8) * (YOLO_SIZE / 8))
#define N_STRIDE_1 ((YOLO_SIZE / 16) * (YOLO_SIZE / 16))
#define N_STRIDE_2 ((YOLO_SIZE / 32) * (YOLO_SIZE / 32))

static const uint16_t STRIDES[3] = { 8, 16, 32 };
static const uint16_t GRIDS[3]   = { YOLO_SIZE / 8, YOLO_SIZE / 16, YOLO_SIZE / 32 };

void yolo_preprocess(const yolo_rgb_t *rgb, yolo_input_t *out) {
    const float inv = 1.0f / 255.0f;
    for (int c = 0; c < YOLO_C; c++) {
        for (int y = 0; y < YOLO_H; y++) {
            for (int x = 0; x < YOLO_W; x++) {
                out->chw[c][y][x] = (float)rgb->rgb[y][x][c] * inv;
            }
        }
    }
}

static inline float sigmoidf(float v) {
    /* Clamp to avoid INF on extreme logits from a fresh PTQ model. */
    if (v < -30.0f) return 0.0f;
    if (v >  30.0f) return 1.0f;
    return 1.0f / (1.0f + expf(-v));
}

/* Softmax over one 16-bin DFL distribution and expected-value reduction. */
static float dfl_expected(const float *bins) {
    float maxv = bins[0];
    for (int i = 1; i < YOLO_REG_MAX; i++) if (bins[i] > maxv) maxv = bins[i];
    float sum = 0.0f;
    float w[YOLO_REG_MAX];
    for (int i = 0; i < YOLO_REG_MAX; i++) {
        w[i] = expf(bins[i] - maxv);
        sum += w[i];
    }
    const float inv_sum = 1.0f / sum;
    float exp_val = 0.0f;
    for (int i = 0; i < YOLO_REG_MAX; i++) {
        exp_val += ((float)i) * w[i] * inv_sum;
    }
    return exp_val;
}

static inline float box_iou(const yolo_det_t *a, const yolo_det_t *b) {
    const float xx1 = (a->x1 > b->x1) ? a->x1 : b->x1;
    const float yy1 = (a->y1 > b->y1) ? a->y1 : b->y1;
    const float xx2 = (a->x2 < b->x2) ? a->x2 : b->x2;
    const float yy2 = (a->y2 < b->y2) ? a->y2 : b->y2;
    const float iw = (xx2 > xx1) ? (xx2 - xx1) : 0.0f;
    const float ih = (yy2 > yy1) ? (yy2 - yy1) : 0.0f;
    const float inter = iw * ih;
    const float area_a = (a->x2 - a->x1) * (a->y2 - a->y1);
    const float area_b = (b->x2 - b->x1) * (b->y2 - b->y1);
    const float denom = area_a + area_b - inter + 1e-6f;
    return inter / denom;
}

/* Insertion sort keyed on score (descending). Small N (<= 256) makes this
 * cheaper than qsort + comparator overhead on Cortex-M. */
static void sort_desc_by_score(yolo_det_t *d, uint32_t n) {
    for (uint32_t i = 1; i < n; i++) {
        yolo_det_t tmp = d[i];
        int32_t j = (int32_t)i - 1;
        while (j >= 0 && d[j].score < tmp.score) {
            d[j + 1] = d[j];
            j--;
        }
        d[j + 1] = tmp;
    }
}

uint32_t yolo_decode_and_nms(const float *box[3],
                             const float *cls[3],
                             float conf,
                             float iou,
                             yolo_det_t *out,
                             uint32_t max_out) {
    /* First pass: walk every cell of every level, pick the best class, keep
     * anything above `conf`. Capped at 4x max_out candidates to bound scratch
     * usage. */
    const uint32_t cand_cap = (max_out * 4u < 256u) ? 256u : (max_out * 4u);
    static yolo_det_t scratch[256];
    uint32_t n_cand = 0;

    for (int s = 0; s < 3; s++) {
        const uint32_t g = GRIDS[s];
        const uint32_t stride = STRIDES[s];
        const float *bptr = box[s];
        const float *cptr = cls[s];
        /* NCHW: one channel is a contiguous plane of g*g cells, so a cell's
         * channels are `plane` elements apart, not adjacent. */
        const size_t plane = (size_t)g * g;

        for (uint32_t gy = 0; gy < g; gy++) {
            for (uint32_t gx = 0; gx < g; gx++) {
                const size_t cell = (size_t)gy * g + gx;

                /* Best class for this cell; sigmoid is monotonic. */
                const float *cl = cptr + cell;
                float best = cl[0];
                uint16_t best_c = 0;
                for (uint16_t c = 1; c < YOLO_CLASSES; c++) {
                    if (cl[(size_t)c * plane] > best) {
                        best = cl[(size_t)c * plane];
                        best_c = c;
                    }
                }
                const float score = sigmoidf(best);
                if (score < conf) continue;

                /* DFL decode 4 edges (left, top, right, bottom offsets). */
                const float *br = bptr + cell;
                float dist[4], bins[YOLO_REG_MAX];
                for (int side = 0; side < 4; side++) {
                    for (int i = 0; i < YOLO_REG_MAX; i++)
                        bins[i] = br[(size_t)(side * YOLO_REG_MAX + i) * plane];
                    dist[side] = dfl_expected(bins);
                }

                /* Anchor center lives at (gx + 0.5, gy + 0.5) cells. */
                const float cx = ((float)gx + 0.5f) * (float)stride;
                const float cy = ((float)gy + 0.5f) * (float)stride;
                yolo_det_t d;
                d.x1 = cx - dist[0] * (float)stride;
                d.y1 = cy - dist[1] * (float)stride;
                d.x2 = cx + dist[2] * (float)stride;
                d.y2 = cy + dist[3] * (float)stride;
                d.score    = score;
                d.class_id = best_c;
                d.level    = (uint16_t)s;
                d.cell     = (uint32_t)cell;

                if (n_cand < cand_cap && n_cand < (uint32_t)(sizeof(scratch) / sizeof(scratch[0]))) {
                    scratch[n_cand++] = d;
                }
            }
        }
    }
    (void)N_STRIDE_0; (void)N_STRIDE_1; (void)N_STRIDE_2;  /* sanity constants */

    if (n_cand == 0) return 0;
    sort_desc_by_score(scratch, n_cand);

    /* Greedy NMS, class-aware: boxes only suppress other boxes of the same class. */
    uint8_t dropped[256];
    memset(dropped, 0, sizeof(dropped));
    uint32_t kept = 0;
    for (uint32_t i = 0; i < n_cand && kept < max_out; i++) {
        if (dropped[i]) continue;
        out[kept++] = scratch[i];
        for (uint32_t j = i + 1; j < n_cand; j++) {
            if (dropped[j]) continue;
            if (scratch[j].class_id != scratch[i].class_id) continue;
            if (box_iou(&scratch[i], &scratch[j]) > iou) dropped[j] = 1;
        }
    }
    return kept;
}

float yolo_compose_masks(const yolo_det_t *dets,
                         uint32_t n,
                         const float *coeffs[3],
                         const float *protos,
                         uint8_t grid[YOLO_GRID_H][YOLO_GRID_W]) {
    memset(grid, 0, (size_t)YOLO_GRID_H * YOLO_GRID_W);

    /* Prototype space is input/4, and the occupancy grid matches it 1:1 at
     * the 256 deployment size, so the crop rectangle is just box/4. */
    for (uint32_t i = 0; i < n; i++) {
        /* The coefficients of one cell are `plane` elements apart in the
         * level's NCHW tensor, so they are gathered rather than read as a row. */
        const uint32_t g = GRIDS[dets[i].level];
        const size_t plane = (size_t)g * g;
        const float *k = coeffs[dets[i].level] + dets[i].cell;

        int px1 = (int)(dets[i].x1 * 0.25f);
        int py1 = (int)(dets[i].y1 * 0.25f);
        int px2 = (int)(dets[i].x2 * 0.25f + 0.5f);
        int py2 = (int)(dets[i].y2 * 0.25f + 0.5f);
        if (px1 < 0) px1 = 0;
        if (py1 < 0) py1 = 0;
        if (px2 > YOLO_PROTO_W - 1) px2 = YOLO_PROTO_W - 1;
        if (py2 > YOLO_PROTO_H - 1) py2 = YOLO_PROTO_H - 1;

        for (int y = py1; y <= py2; y++) {
            for (int x = px1; x <= px2; x++) {
                float acc = 0.0f;
                const size_t px = (size_t)y * YOLO_PROTO_W + (size_t)x;
                for (int c = 0; c < YOLO_MASK_COEFFS; c++) {
                    acc += k[(size_t)c * plane]
                         * protos[(size_t)c * YOLO_PROTO_H * YOLO_PROTO_W + px];
                }
                /* sigmoid(acc) > 0.5  <=>  acc > 0: skip the expf. */
                if (acc > 0.0f) grid[y][x] = 1;
            }
        }
    }

    uint32_t occupied = 0;
    for (int y = 0; y < YOLO_GRID_H; y++)
        for (int x = 0; x < YOLO_GRID_W; x++)
            occupied += grid[y][x];
    return 1.0f - ((float)occupied / (float)(YOLO_GRID_H * YOLO_GRID_W));
}

/* ---- letterbox ---------------------------------------------------------- */

#define LB_BITS 11
#define LB_ONE  (1 << LB_BITS)
#define LB_PAD  114u
#define LB_MAX_SRC 8192u

/* Source index pair and right-hand weight (of LB_ONE) for destination index
 * i of n_dst, sampling at pixel centres; edges clamp. */
static void lb_tap(uint32_t n_src, uint32_t n_dst, uint32_t i,
                   uint32_t *i0, uint32_t *i1, int32_t *a1) {
    const double scale = (double)n_src / (double)n_dst;
    float f = (float)(((double)i + 0.5) * scale - 0.5);
    const float fl = floorf(f);
    int32_t s = (int32_t)fl;
    f -= fl;
    if (s < 0) { s = 0; f = 0.0f; }
    if (s >= (int32_t)n_src - 1) { s = (int32_t)n_src - 1; f = 0.0f; }
    *i0 = (uint32_t)s;
    *i1 = (f > 0.0f) ? (uint32_t)s + 1u : (uint32_t)s;
    *a1 = (int32_t)lrintf(f * (float)LB_ONE);
}

static uint32_t lb_x0[YOLO_W], lb_x1[YOLO_W];
static int32_t  lb_a1[YOLO_W];
static int32_t  lb_row0[YOLO_W * YOLO_C], lb_row1[YOLO_W * YOLO_C];

/* One source row resampled horizontally, scaled by LB_ONE. */
static void lb_hrow(const uint8_t *src, uint32_t w, uint32_t y, uint32_t nw, int32_t *out) {
    const uint8_t *row = src + (size_t)y * w * YOLO_C;
    for (uint32_t x = 0; x < nw; x++) {
        const uint8_t *p0 = row + (size_t)lb_x0[x] * YOLO_C;
        const uint8_t *p1 = row + (size_t)lb_x1[x] * YOLO_C;
        const int32_t a1 = lb_a1[x], a0 = LB_ONE - a1;
        for (uint32_t c = 0; c < YOLO_C; c++)
            out[x * YOLO_C + c] = (int32_t)p0[c] * a0 + (int32_t)p1[c] * a1;
    }
}

int yolo_letterbox(const uint8_t *src, uint32_t w, uint32_t h,
                   yolo_rgb_t *dst, yolo_letterbox_t *geo) {
    if (!src || !dst || !geo || w == 0 || h == 0 || w > LB_MAX_SRC || h > LB_MAX_SRC)
        return -1;
    const double rh = (double)YOLO_H / (double)h, rw = (double)YOLO_W / (double)w;
    const double r = rh < rw ? rh : rw;
    uint32_t nw = (uint32_t)rint((double)w * r), nh = (uint32_t)rint((double)h * r);
    if (nw < 1u) nw = 1u;
    if (nh < 1u) nh = 1u;
    if (nw > YOLO_W) nw = YOLO_W;
    if (nh > YOLO_H) nh = YOLO_H;
    const int32_t left = (int32_t)rint((double)(YOLO_W - nw) / 2.0 - 0.1);
    const int32_t top  = (int32_t)rint((double)(YOLO_H - nh) / 2.0 - 0.1);
    geo->src_w = w; geo->src_h = h;
    geo->new_w = nw; geo->new_h = nh;
    geo->pad_x = left; geo->pad_y = top;
    geo->gain = (float)r;

    memset(dst, (int)LB_PAD, sizeof *dst);
    for (uint32_t x = 0; x < nw; x++)
        lb_tap(w, nw, x, &lb_x0[x], &lb_x1[x], &lb_a1[x]);
    for (uint32_t y = 0; y < nh; y++) {
        uint32_t y0, y1;
        int32_t b1;
        lb_tap(h, nh, y, &y0, &y1, &b1);
        const int32_t b0 = LB_ONE - b1;
        lb_hrow(src, w, y0, nw, lb_row0);
        lb_hrow(src, w, y1, nw, lb_row1);
        uint8_t *out = &dst->rgb[(uint32_t)top + y][(uint32_t)left][0];
        for (uint32_t k = 0; k < nw * YOLO_C; k++) {
            int32_t v = (lb_row0[k] * b0 + lb_row1[k] * b1 + (1 << (2 * LB_BITS - 1)))
                        >> (2 * LB_BITS);
            out[k] = (uint8_t)(v < 0 ? 0 : (v > 255 ? 255 : v));
        }
    }
    return 0;
}

static float lb_clip(float v, float hi) {
    return v < 0.0f ? 0.0f : (v > hi ? hi : v);
}

void yolo_unletterbox(yolo_det_t *dets, uint32_t n, const yolo_letterbox_t *geo) {
    const float px = (float)geo->pad_x, py = (float)geo->pad_y, g = geo->gain;
    const float wmax = (float)geo->src_w, hmax = (float)geo->src_h;
    for (uint32_t i = 0; i < n; i++) {
        dets[i].x1 = lb_clip((dets[i].x1 - px) / g, wmax);
        dets[i].y1 = lb_clip((dets[i].y1 - py) / g, hmax);
        dets[i].x2 = lb_clip((dets[i].x2 - px) / g, wmax);
        dets[i].y2 = lb_clip((dets[i].y2 - py) / g, hmax);
    }
}
