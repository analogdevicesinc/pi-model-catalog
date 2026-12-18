/*
 * NSNet2 DSP implementation.
 *
 *   nsnet2_stft_magnitude        -- STFT analysis: hops -> 512-sample frame ->
 *                                   257-bin magnitude; complex spectrum kept.
 *   (NN)                         -- executed in app.c via ExecuTorch.
 *   nsnet2_apply_mask_and_reconstruct -- mask * complex spectrum, iSTFT,
 *                                   windowed overlap-add (COLA-normalised),
 *                                   emit a hop.
 *
 * Every primitive (STFT, iSTFT, ring buffer) lives in
 * the shared audio DSP C code. The synthesis overlap-add mirrors
 * audio_pipelines.python.istft: each frame is multiplied by the periodic
 * Hann synthesis window and accumulated as sum(w*y); a parallel sum(w*w)
 * accumulator normalises so the result matches the golden iSTFT bit-close.
 */

#include "pre_post.h"

#include <math.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846f
#endif

/* Periodic Hann synthesis window, built once. Matches the analysis window in
 * audio_stft (STFT_WIN_HANN_PERIODIC) and torch.hann_window(periodic=True). */
static float g_syn_win[NSNET2_N_FFT];
static float g_syn_win_sq[NSNET2_N_FFT];
/* Running denominator (sum of w*w) aligned with out_rb's tail. */
static float g_den[NSNET2_N_FFT];
/* Steady-state COLA denominator, i.e. the value g_den reaches once every
 * overlapping frame has landed. Until then g_den is short and dividing by it
 * amplifies the first hops into a full-scale impulse, so it is floored here.
 * Mirrors the ramp handling in audio_pipelines.python.istft. */
static float g_den_floor;

static void build_syn_window(void)
{
    for (int32_t k = 0; k < NSNET2_N_FFT; ++k) {
        float w = 0.5f - 0.5f * cosf(2.0f * M_PI * (float)k / (float)NSNET2_N_FFT);
        g_syn_win[k] = w;
        g_syn_win_sq[k] = w * w;
    }
    g_den_floor = 0.0f;
    for (int32_t k = 0; k < NSNET2_HOP; ++k) {
        float s = 0.0f;
        for (int32_t j = k; j < NSNET2_N_FFT; j += NSNET2_HOP) {
            s += g_syn_win_sq[j];
        }
        if (k == 0 || s < g_den_floor) { g_den_floor = s; }
    }
}

void nsnet2_ctx_init(nsnet2_ctx_t *ctx)
{
    audio_stft_init(&ctx->stft, NSNET2_N_FFT, STFT_WIN_HANN_PERIODIC);
    audio_ringbuf_init(&ctx->in_rb);
    audio_ringbuf_init(&ctx->out_rb);
    build_syn_window();
    memset(g_den, 0, sizeof(g_den));
    memset(ctx->spec_real, 0, sizeof(ctx->spec_real));
    memset(ctx->spec_imag, 0, sizeof(ctx->spec_imag));
    memset(ctx->gru1_state, 0, sizeof(ctx->gru1_state));
    memset(ctx->gru2_state, 0, sizeof(ctx->gru2_state));
    ctx->primed = 0;
}

int nsnet2_stft_magnitude(nsnet2_ctx_t *ctx, const float *in_hop, float *mag_out)
{
    audio_ringbuf_push(&ctx->in_rb, in_hop, NSNET2_HOP);

    if (audio_ringbuf_available(&ctx->in_rb) < NSNET2_N_FFT) {
        /* Warm-up: not enough samples for the first frame yet. */
        memset(mag_out, 0, NSNET2_N_BINS * sizeof(float));
        memset(ctx->spec_real, 0, sizeof(ctx->spec_real));
        memset(ctx->spec_imag, 0, sizeof(ctx->spec_imag));
        return 0;
    }

    static float frame[NSNET2_N_FFT];
    audio_ringbuf_peek(&ctx->in_rb, frame, NSNET2_N_FFT);
    audio_ringbuf_advance(&ctx->in_rb, NSNET2_HOP);

    audio_stft_frame(&ctx->stft, frame, ctx->spec_real, ctx->spec_imag);
    for (int k = 0; k < NSNET2_N_BINS; ++k) {
        mag_out[k] = sqrtf(ctx->spec_real[k] * ctx->spec_real[k]
                          + ctx->spec_imag[k] * ctx->spec_imag[k]);
    }

    ctx->primed = 1;
    return 1;
}

int nsnet2_apply_mask_and_reconstruct(nsnet2_ctx_t *ctx, const float *mask,
                                      float *audio_out)
{
    if (!ctx->primed) {
        memset(audio_out, 0, NSNET2_HOP * sizeof(float));
        return 0;
    }

    /* Apply per-bin mask to the retained complex spectrum. */
    static float spec_real[NSNET2_N_BINS];
    static float spec_imag[NSNET2_N_BINS];
    for (int k = 0; k < NSNET2_N_BINS; ++k) {
        spec_real[k] = ctx->spec_real[k] * mask[k];
        spec_imag[k] = ctx->spec_imag[k] * mask[k];
    }

    /* Inverse STFT (pre-window time frame). */
    static float time_frame[NSNET2_N_FFT];
    audio_istft_frame(&ctx->stft, spec_real, spec_imag, time_frame);

    /* Windowed overlap-add: accumulate sum(w*y) into the output ring and the
     * matching sum(w*w) into the denominator buffer so the emitted hop is
     * COLA-normalised exactly like audio_pipelines.python.istft. */
    static float wy[NSNET2_N_FFT];
    for (int k = 0; k < NSNET2_N_FFT; ++k) {
        wy[k] = g_syn_win[k] * time_frame[k];
    }
    audio_ringbuf_ola_add(&ctx->out_rb, 0, wy, NSNET2_N_FFT);
    for (int k = 0; k < NSNET2_N_FFT; ++k) {
        g_den[k] += g_syn_win_sq[k];
    }

    /* Normalise + emit the oldest HOP samples. */
    static float num_hop[NSNET2_HOP];
    int32_t got = audio_ringbuf_pop(&ctx->out_rb, num_hop, NSNET2_HOP);
    for (int k = 0; k < NSNET2_HOP; ++k) {
        float d = g_den[k] < g_den_floor ? g_den_floor : g_den[k];
        audio_out[k] = (k < got && d > 1e-11f) ? num_hop[k] / d : 0.0f;
    }
    if (got < NSNET2_HOP) {
        memset(audio_out + got, 0, (NSNET2_HOP - got) * sizeof(float));
    }

    /* Slide the denominator buffer left by one hop to track out_rb's tail. */
    for (int k = 0; k + NSNET2_HOP < NSNET2_N_FFT; ++k) {
        g_den[k] = g_den[k + NSNET2_HOP];
    }
    for (int k = NSNET2_N_FFT - NSNET2_HOP; k < NSNET2_N_FFT; ++k) {
        g_den[k] = 0.0f;
    }

    return 1;
}
