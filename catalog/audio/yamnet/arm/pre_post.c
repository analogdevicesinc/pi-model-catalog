/*
 * YAMNet pre/post. The log-mel front end is in frontend.c; this file converts PCM,
 * turns the program's logits into sigmoid scores, and scans for the top K.
 */

#include "pre_post.h"

#include <math.h>

void ym_pcm_to_float(const int16_t *pcm, float *out, int n) {
    for (int i = 0; i < n; i++) out[i] = (float)pcm[i] / 32768.0f;
}

void ym_sigmoid(float *x, int n) {
    for (int i = 0; i < n; i++) x[i] = 1.0f / (1.0f + expf(-x[i]));
}

int ym_topk(const float *scores, int k, ym_topk_t *top) {
    if (k > YM_NUM_CLASSES) k = YM_NUM_CLASSES;
    for (int j = 0; j < k; j++) {
        top[j].cls = -1;
        top[j].score = -1.0f;
    }
    for (int c = 0; c < YM_NUM_CLASSES; c++) {
        const float s = scores[c];
        /* Insert into the sorted top-K if it beats the current worst. */
        if (s <= top[k - 1].score) continue;
        int j = k - 1;
        while (j > 0 && scores[c] > top[j - 1].score) {
            top[j] = top[j - 1];
            j--;
        }
        top[j].cls = c;
        top[j].score = s;
    }
    return k;
}
