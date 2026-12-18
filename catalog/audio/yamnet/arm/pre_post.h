#ifndef YAMNET_PRE_POST_H
#define YAMNET_PRE_POST_H

#include <stdint.h>

#include "frontend.h"

#define YM_NUM_CLASSES   521
#define YM_EMBED_DIM    1024
#define YM_BLOCK_SAMP   YM_HOP   /* the app reads 10 ms of PCM per call */

/* A single top-K result: class index + score. */
typedef struct { int cls; float score; } ym_topk_t;

/* int16 PCM -> float in [-1, 1). */
void ym_pcm_to_float(const int16_t *pcm, float *out, int n);

/* Program logits[521] -> AudioSet scores in (0, 1), in place. */
void ym_sigmoid(float *x, int n);

/* Fill top[0..k-1] with the highest-scoring classes from scores[521].
 * Returns the number written (min(k, YM_NUM_CLASSES)). */
int ym_topk(const float *scores, int k, ym_topk_t *top);

#endif
