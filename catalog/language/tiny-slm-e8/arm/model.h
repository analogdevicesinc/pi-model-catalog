/* Copyright © 2026 Analog Devices, Inc. */
/* Model binding for the E8: bind the v1 image in PSRAM, check it, promote the hot set on chip,
 * stage the core to int8 in DTCM, and allocate scratch and the KV cache (placement: arm/README.md).
 */
#ifndef SLM_MODEL_H
#define SLM_MODEL_H

#include "llm_cfg.h"

#define SLM_OUT_VOCAB  25353

typedef struct {
    Model    m;
    Scratch  s;
    uint32_t guard_flags;      /* SLM_G_* bits, 0 = clean; published in ST_GUARD_FLAGS */
} slm_model;

#define SLM_G_LENGTH   (1u << 0)   /* closed-form image length != model_len in the header */
#define SLM_G_BOUNDS   (1u << 1)   /* a bound tensor runs outside the model bytes */
#define SLM_G_GROUP    (1u << 2)   /* a matvec'd tensor has n_groups != 1 */
#define SLM_G_COLS     (1u << 3)   /* a matvec'd tensor has cols > E8_KERN_MAX_COLS */
#define SLM_G_ALIGN    (1u << 4)   /* an fp32 pointer is not 4-byte aligned or a scales pointer not 2-byte aligned */
#define SLM_G_VOCAB    (1u << 5)   /* out_vocab != 25353 or vocab < out_vocab */

/* Bind the model at `model` (PSRAM), check it, cap the head to out_vocab rows, promote the hot set,
 * stage the core to int8 in DTCM, allocate scratch and KV. Returns 0 or a negative SLM_ERR_*.
 * Precondition: both arenas are empty (e8_mem_reset() or fresh boot). */
int slm_model_setup(slm_model *sm, const uint8_t *model, uint32_t model_len);

#endif
