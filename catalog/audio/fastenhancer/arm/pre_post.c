#include "pre_post.h"

#include <math.h>
#include <string.h>

#define FE_COMPRESSION   0.3f
#define FE_EXPANSION     (1.0f / FE_COMPRESSION - 1.0f)
#define FE_MAG_FLOOR     1.0e-5f
#define FE_N_FREQ        (FASTENHANCER_N_FFT / 2 + 1)
#define FE_HALF          (FASTENHANCER_N_FFT - FASTENHANCER_HOP)

/* Windowed rFFT of one 512-sample frame, Nyquist bin dropped, compressed. */
static void analyse_frame(const audio_stft_ctx_t *stft, const float *frame, float *spec)
{
    static float re[FE_N_FREQ];
    static float im[FE_N_FREQ];
    audio_stft_frame(stft, frame, re, im);
    for (int k = 0; k < FASTENHANCER_N_BINS; ++k) {
        float mag = sqrtf(re[k] * re[k] + im[k] * im[k]);
        if (mag < FE_MAG_FLOOR) {
            mag = FE_MAG_FLOOR;
        }
        float g = powf(mag, FE_COMPRESSION - 1.0f);
        spec[2 * k] = re[k] * g;
        spec[2 * k + 1] = im[k] * g;
    }
}

int fastenhancer_ctx_init(fastenhancer_ctx_t *ctx)
{
    if (!ctx) {
        return -1;
    }
    memset(ctx, 0, sizeof(*ctx));
    if (audio_stft_init(&ctx->stft, FASTENHANCER_N_FFT, STFT_WIN_HANN_PERIODIC) != 0) {
        return -1;
    }
    /* w[n] over w[n]^2 + w[n +- 256]^2, which is what python/model.py builds by
     * accumulating three squared windows at the hop and reading the middle. */
    const float *w = ctx->stft.window;
    for (int n = 0; n < FASTENHANCER_N_FFT; ++n) {
        int m = (n + FASTENHANCER_HOP) % FASTENHANCER_N_FFT;
        ctx->synth_window[n] = w[n] / (w[n] * w[n] + w[m] * w[m]);
    }
    return 0;
}

void fastenhancer_pre_step(fastenhancer_ctx_t *ctx, const float *hop, float *spec_out)
{
    static float frame[FASTENHANCER_N_FFT];
    memcpy(frame, ctx->prev, sizeof(float) * FE_HALF);
    memcpy(frame + FE_HALF, hop, sizeof(float) * FASTENHANCER_HOP);
    memcpy(ctx->prev, frame + FASTENHANCER_HOP, sizeof(float) * FE_HALF);
    analyse_frame(&ctx->stft, frame, ctx->spec);
    if (spec_out && spec_out != ctx->spec) {
        memcpy(spec_out, ctx->spec, sizeof(float) * FASTENHANCER_SPEC_LEN);
    }
}

void fastenhancer_post_step(fastenhancer_ctx_t *ctx, const float *mask, float *out)
{
    static float re[FE_N_FREQ];
    static float im[FE_N_FREQ];
    static float frame[FASTENHANCER_N_FFT];
    for (int k = 0; k < FASTENHANCER_N_BINS; ++k) {
        float sr = ctx->spec[2 * k], si = ctx->spec[2 * k + 1];
        float mr = mask[2 * k], mi = mask[2 * k + 1];
        float yr = sr * mr - si * mi;
        float yi = sr * mi + si * mr;
        float g = powf(sqrtf(yr * yr + yi * yi), FE_EXPANSION);
        re[k] = yr * g;
        im[k] = yi * g;
    }
    re[FE_N_FREQ - 1] = 0.0f;
    im[FE_N_FREQ - 1] = 0.0f;
    audio_istft_frame(&ctx->stft, re, im, frame);
    for (int n = 0; n < FASTENHANCER_N_FFT; ++n) {
        frame[n] *= ctx->synth_window[n];
    }
    for (int n = 0; n < FASTENHANCER_HOP; ++n) {
        out[n] = frame[n] + ctx->tail[n];
    }
    memcpy(ctx->tail, frame + FASTENHANCER_HOP, sizeof(float) * FE_HALF);
}

int fastenhancer_compute_features(const float *audio, uint32_t n, float *out)
{
    static audio_stft_ctx_t stft;
    static float frame[FASTENHANCER_N_FFT];
    if (audio_stft_init(&stft, FASTENHANCER_N_FFT, STFT_WIN_HANN_PERIODIC) != 0) {
        return 0;
    }
    /* ceil((n + 256) / 256): the hops a streaming loop runs to emit every sample. */
    uint32_t frames = (n + FE_HALF + FASTENHANCER_HOP - 1) / FASTENHANCER_HOP;
    for (uint32_t t = 0; t < frames; ++t) {
        /* Frame t covers padded samples [t * 256, t * 256 + 512), where the clip
         * starts at padded index 256. */
        for (int j = 0; j < FASTENHANCER_N_FFT; ++j) {
            int64_t src = (int64_t)t * FASTENHANCER_HOP + j - FE_HALF;
            frame[j] = (src >= 0 && src < (int64_t)n) ? audio[src] : 0.0f;
        }
        analyse_frame(&stft, frame, out + (size_t)t * FASTENHANCER_SPEC_LEN);
    }
    return (int)frames;
}
