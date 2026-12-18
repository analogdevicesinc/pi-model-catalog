/*
 * 512-point STFT / iSTFT with sqrt-Hann window and 50% overlap, backed by
 * CMSIS-DSP. Helium-accelerated on Cortex-M55 when ARM_MATH_MVEF=1.
 *
 * This is the DSP half of the hybrid DSP+ML pipeline. The model never sees
 * raw audio; it sees spectrograms produced here and emits masks consumed here.
 */

#include "stft.h"

#include <math.h>
#include <string.h>

#include "arm_math.h"

static arm_rfft_fast_instance_f32 fft;

void stft_init(stft_ctx_t *ctx) {
    for (int i = 0; i < GTCRN_N_FFT; i++) {
        /* periodic Hann (divisor N, not N-1) to match torch.hann_window's
         * default periodic=True, which is what the Python pipeline uses. */
        float h = 0.5f * (1.0f - cosf(2.0f * (float)M_PI * i / GTCRN_N_FFT));
        ctx->window[i] = sqrtf(h);   /* sqrt-Hann to match python (hann_window.pow(0.5)) */
    }
    memset(ctx->input_buffer, 0, sizeof(ctx->input_buffer));
    memset(ctx->overlap, 0, sizeof(ctx->overlap));
    arm_rfft_fast_init_f32(&fft, GTCRN_N_FFT);
}

void stft_forward(stft_ctx_t *ctx, const float *input_hop, float *real_out, float *imag_out) {
    memmove(ctx->input_buffer, ctx->input_buffer + GTCRN_HOP,
            sizeof(float) * (GTCRN_N_FFT - GTCRN_HOP));
    memcpy(ctx->input_buffer + (GTCRN_N_FFT - GTCRN_HOP), input_hop,
           sizeof(float) * GTCRN_HOP);

    float windowed[GTCRN_N_FFT];
    arm_mult_f32(ctx->input_buffer, ctx->window, windowed, GTCRN_N_FFT);

    float spec[GTCRN_N_FFT];
    arm_rfft_fast_f32(&fft, windowed, spec, 0);

    real_out[0]               = spec[0];
    imag_out[0]               = 0.0f;
    real_out[GTCRN_BINS - 1]  = spec[1];
    imag_out[GTCRN_BINS - 1]  = 0.0f;
    for (int k = 1; k < GTCRN_BINS - 1; k++) {
        real_out[k] = spec[2 * k];
        imag_out[k] = spec[2 * k + 1];
    }
}

void istft_inverse(stft_ctx_t *ctx, const float *real_in, const float *imag_in, float *out_hop) {
    float spec[GTCRN_N_FFT];
    spec[0] = real_in[0];
    spec[1] = real_in[GTCRN_BINS - 1];
    for (int k = 1; k < GTCRN_BINS - 1; k++) {
        spec[2 * k]     = real_in[k];
        spec[2 * k + 1] = imag_in[k];
    }

    float time_domain[GTCRN_N_FFT];
    arm_rfft_fast_f32(&fft, spec, time_domain, 1);
    arm_mult_f32(time_domain, ctx->window, time_domain, GTCRN_N_FFT);

    for (int i = 0; i < GTCRN_N_FFT - GTCRN_HOP; i++) {
        time_domain[i] += ctx->overlap[i];
    }
    memcpy(out_hop, time_domain, sizeof(float) * GTCRN_HOP);
    memcpy(ctx->overlap, time_domain + GTCRN_HOP, sizeof(float) * (GTCRN_N_FFT - GTCRN_HOP));
}
