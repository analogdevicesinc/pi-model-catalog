#ifndef PRNET_PRE_POST_H
#define PRNET_PRE_POST_H

#include <stdint.h>

/* Six per-satellite input features (order must match the ONNX/pte export):
 * cn0_dbhz, elevation_deg, azimuth_deg, pr_residual_m, pr_rate_mps,
 * sv_clock_bias_m. Feature normalization is baked into the model graph, so
 * firmware feeds raw values. */
#define PN_INPUT_DIM 6
#define PN_OUTPUT_DIM 1
#define PN_MAX_SATS 24
/* Rows per program call: the shipped program reads (1, PN_BATCH, 6) and
 * writes (1, PN_BATCH, 1). An epoch fills the first rows and the rest are
 * zero; the MLP treats every row on its own, so the padding does not touch
 * the satellites' answers. */
#define PN_BATCH 64

/* One satellite's raw feature vector plus its measured pseudorange residual. */
typedef struct {
    float feat[PN_INPUT_DIM];
} pn_sat_t;

/* Corrected pseudorange output for one satellite. */
typedef struct {
    float bias_m;        /* model-predicted pseudorange bias */
    float residual_in;   /* pre-fit residual fed in (feature 3) */
    float residual_out;  /* residual after removing the bias */
} pn_correction_t;

/* Copy a satellite feature row into the model input buffer (identity copy;
 * normalization lives in the graph). */
void pn_prepare_input(const pn_sat_t *sat, float *model_in);

/* Fill the (PN_BATCH, PN_INPUT_DIM) program input with n satellites' rows
 * (n <= PN_BATCH) and zero the rest. */
void pn_prepare_batch(const pn_sat_t *sats, uint32_t n, float *model_in);

/* Turn a raw model output (bias in metres) into a correction record. */
void pn_postprocess(const pn_sat_t *sat, const float *model_out,
                    pn_correction_t *out);

#endif
