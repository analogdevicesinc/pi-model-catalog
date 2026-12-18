/*
 * YAMNet log-mel front end. See frontend.h for the definition it implements.
 */
#include "frontend.h"

#include <math.h>
#include <string.h>

#include "audio_mel.h"
#include "audio_stft.h"

static audio_stft_ctx_t g_stft;   /* 512-point FFT, rectangular: the Hann is applied here */

static double hz_to_mel(double f) { return 1127.0 * log1p(f / 700.0); }

int ym_frontend_init(ym_frontend_t *fe)
{
    memset(fe, 0, sizeof(*fe));
    if (audio_stft_init(&g_stft, YM_N_FFT, STFT_WIN_RECT) != 0) return -1;
    for (int k = 0; k < YM_WIN; ++k)
        fe->window[k] = (float)(0.5 - 0.5 * cos(2.0 * M_PI * (double)k / (double)YM_WIN));
    /* tf.signal.linear_to_mel_weight_matrix: bins 1..256 on HTK mel, DC weight zero */
    const double lo = hz_to_mel(125.0), hi = hz_to_mel(7500.0);
    const double step = (hi - lo) / (double)(YM_MEL_BINS + 1);
    for (int m = 0; m < YM_MEL_BINS; ++m) {
        const double el = lo + step * m, ec = lo + step * (m + 1), eu = lo + step * (m + 2);
        fe->mel[m * YM_N_FREQ] = 0.0f;
        for (int k = 1; k < YM_N_FREQ; ++k) {
            const double f = hz_to_mel((double)k * (YM_SR / 2.0) / (double)(YM_N_FREQ - 1));
            double w = fmin((f - el) / (ec - el), (eu - f) / (eu - ec));
            fe->mel[m * YM_N_FREQ + k] = (float)(w > 0.0 ? w : 0.0);
        }
    }
    return 0;
}

void ym_frontend_frame(const ym_frontend_t *fe, const float *samples, float *out)
{
    static float buf[YM_N_FFT], re[YM_N_FREQ], im[YM_N_FREQ], mag[YM_N_FREQ];
    for (int k = 0; k < YM_WIN; ++k) buf[k] = samples[k] * fe->window[k];
    for (int k = YM_WIN; k < YM_N_FFT; ++k) buf[k] = 0.0f;
    audio_stft_frame(&g_stft, buf, re, im);
    for (int k = 0; k < YM_N_FREQ; ++k) mag[k] = sqrtf(re[k] * re[k] + im[k] * im[k]);
    audio_mel_apply_power(mag, fe->mel, YM_N_FREQ, YM_MEL_BINS, out);
    audio_mel_log(out, YM_MEL_BINS, YM_LOG_OFFSET);
}

void ym_frontend_patch(ym_frontend_t *fe, const float *pcm)
{
    for (int t = 0; t < YM_MEL_FRAMES; ++t)
        ym_frontend_frame(fe, &pcm[t * YM_HOP], &fe->patch[t * YM_MEL_BINS]);
    fe->fill = YM_MEL_FRAMES;
}

int ym_frontend_push(ym_frontend_t *fe, const float *block)
{
    memmove(fe->tail, &fe->tail[YM_HOP], sizeof(float) * (YM_TAIL - YM_HOP));
    memcpy(&fe->tail[YM_TAIL - YM_HOP], block, sizeof(float) * YM_HOP);
    fe->blocks++;
    if (fe->blocks < 3) return 0;               /* tail[0..400) is frame blocks - 3 */
    if (fe->fill == YM_MEL_FRAMES) {            /* last call emitted: keep its newest 48 */
        memmove(fe->patch, &fe->patch[YM_PATCH_HOP_FRAMES * YM_MEL_BINS],
                sizeof(float) * (YM_MEL_FRAMES - YM_PATCH_HOP_FRAMES) * YM_MEL_BINS);
        fe->fill = YM_MEL_FRAMES - YM_PATCH_HOP_FRAMES;
    }
    ym_frontend_frame(fe, fe->tail, &fe->patch[fe->fill * YM_MEL_BINS]);
    fe->fill++;
    return fe->fill == YM_MEL_FRAMES;
}
