#ifndef GTCRN_STFT_H
#define GTCRN_STFT_H

#include <stdint.h>

#define GTCRN_N_FFT 512
#define GTCRN_HOP   256
#define GTCRN_BINS  257

typedef struct {
    float window[GTCRN_N_FFT];     /* sqrt-Hann */
    float input_buffer[GTCRN_N_FFT];
    float overlap[GTCRN_N_FFT - GTCRN_HOP];
} stft_ctx_t;

void stft_init(stft_ctx_t *ctx);
void stft_forward(stft_ctx_t *ctx, const float *input_hop, float *real_out, float *imag_out);
void istft_inverse(stft_ctx_t *ctx, const float *real_in, const float *imag_in, float *out_hop);

#endif
