/* Copyright © 2026 Analog Devices, Inc. */
#include "pre_post.h"

#include <math.h>
#include <stdio.h>
#include <string.h>

#include "demo_frame.h"   /* one real 1024-sample frame baked from pitch_tone.wav */

/*
 * CREPE per-frame normalization, equivalent to python/model.py::normalize:
 *
 *     frame -= frame.mean()
 *     frame /= max(1e-10, frame.std(ddof=1))
 *
 * numpy's ddof=1 and torch.std() both use Bessel's correction (divide the
 * variance sum by N-1), so that is what is matched here, not the population
 * std. The 1e-10 floor keeps silent frames finite: they normalize to
 * all-zeros.
 */
void pitch_cnn_normalize_frame(float *frame, int n)
{
    if (n <= 0) {
        return;
    }

    /* Mean over the window. */
    double sum = 0.0;
    for (int i = 0; i < n; ++i) {
        sum += (double)frame[i];
    }
    const float mean = (float)(sum / (double)n);

    /* Mean-center and accumulate the variance sum in the same pass. */
    double var_sum = 0.0;
    for (int i = 0; i < n; ++i) {
        float c = frame[i] - mean;
        frame[i] = c;
        var_sum += (double)c * (double)c;
    }

    /* Unbiased (N-1) std. n==1 -> denom 0; guard by falling back to the
     * 1e-10 floor, which leaves the (already mean-centered, hence zero)
     * sample untouched. */
    float std = 0.0f;
    if (n > 1) {
        std = (float)sqrt(var_sum / (double)(n - 1));
    }
    const float scale = std > 1e-10f ? std : 1e-10f;

    const float inv = 1.0f / scale;
    for (int i = 0; i < n; ++i) {
        frame[i] *= inv;
    }
}

void preprocess_sample(float *input, int len)
{
    /* Seed the inference window with a real audio frame. On hardware this is
     * where the PDM mic capture lands (board_read_audio_window); offline we
     * use a frame baked from input/pitch_tone.wav so CI exercises the real
     * normalization path on real audio instead of memset-zeros. */
    int n = len < PITCH_CNN_DEMO_FRAME_LEN ? len : PITCH_CNN_DEMO_FRAME_LEN;
    memcpy(input, pitch_cnn_demo_frame, (size_t)n * sizeof(float));
    if (len > n) {
        memset(input + n, 0, (size_t)(len - n) * sizeof(float));
    }

    pitch_cnn_normalize_frame(input, len);
}

/* Lowest and highest bin the peak search is allowed to select, derived from
 * F_MIN / F_MAX by the same formula python/model.py uses:
 *
 *     bin = (1200 * log2(hz / 10) - CENTS_BIN0) / CENTS_PER_BIN
 *
 * with floor() on the low end and ceil() on the high end. */
static void decode_bin_range(int len, int *lo, int *hi)
{
    const float c_lo = 1200.0f * log2f(PITCH_CNN_F_MIN / 10.0f);
    const float c_hi = 1200.0f * log2f(PITCH_CNN_F_MAX / 10.0f);
    int b_lo = (int)floorf((c_lo - PITCH_CNN_CENTS_BIN0) / PITCH_CNN_CENTS_PER_BIN);
    int b_hi = (int)ceilf((c_hi - PITCH_CNN_CENTS_BIN0) / PITCH_CNN_CENTS_PER_BIN);
    *lo = b_lo < 0 ? 0 : b_lo;
    *hi = b_hi > len ? len : b_hi;
}

int pitch_cnn_decode(const float *activations, int len,
                     float *hz, float *confidence)
{
    *hz = 0.0f;
    *confidence = 0.0f;
    if (activations == NULL || len <= 0) {
        return 0;
    }

    int lo, hi;
    decode_bin_range(len, &lo, &hi);
    if (lo >= hi) {
        return 0;
    }

    /* The peak bin picks the octave. */
    int peak = lo;
    for (int i = lo + 1; i < hi; ++i) {
        if (activations[i] > activations[peak]) {
            peak = i;
        }
    }

    /* The bins around the peak place the frequency inside the 20-cent bin:
     * an activation-weighted average in cents, which is linear in log
     * frequency, so it interpolates the pitch rather than the Hz value. */
    int wl = peak - PITCH_CNN_DECODE_HALF_WIDTH;
    int wh = peak + PITCH_CNN_DECODE_HALF_WIDTH + 1;
    if (wl < 0) {
        wl = 0;
    }
    if (wh > len) {
        wh = len;
    }
    double num = 0.0, den = 0.0;
    for (int i = wl; i < wh; ++i) {
        double a = (double)activations[i];
        num += a * (double)(PITCH_CNN_CENTS_BIN0
                            + PITCH_CNN_CENTS_PER_BIN * (float)i);
        den += a;
    }
    const double cents = den > 0.0
        ? num / den
        : (double)(PITCH_CNN_CENTS_BIN0 + PITCH_CNN_CENTS_PER_BIN * (float)peak);

    *hz = (float)(10.0 * pow(2.0, cents / 1200.0));
    *confidence = activations[peak];
    return *confidence >= PITCH_CNN_VOICED_THRESHOLD;
}

void postprocess_result(const float *output, int len)
{
    float hz = 0.0f, confidence = 0.0f;
    const int voiced = pitch_cnn_decode(output, len, &hz, &confidence);

    printf("confidence = %.4f\n", (double)confidence);
    printf("voiced = %d\n", voiced);
    if (voiced) {
        printf("estimated_pitch_hz = %.2f\n", (double)hz);
    } else {
        /* No pitch in this window. The frequency is still printed so a caller
         * can see what the peak bin was, but the voiced flag is the answer. */
        printf("estimated_pitch_hz = %.2f (unvoiced)\n", (double)hz);
    }
}
