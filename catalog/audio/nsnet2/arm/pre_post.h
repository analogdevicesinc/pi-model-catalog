#ifndef NSNET2_PRE_POST_H
#define NSNET2_PRE_POST_H

#include <stdint.h>

#include "audio_stft.h"
#include "audio_ringbuf.h"

/*
 * NSNet2 -- STFT-domain noise suppression with GRU spectral masking.
 *
 * Real STFT analysis + synthesis wired to the shared, golden-tested DSP
 * primitives in the shared audio DSP C code. Each frame produces 257 STFT
 * magnitude bins; two GRU(400) layers predict a per-bin spectral mask in
 * [0, 1]. The mask multiplies the *complex* spectrum; an inverse STFT plus
 * overlap-add reconstructs the enhanced time signal. Both GRU hidden states
 * persist across frames.
 *
 * STFT params are standardized on audio_pipelines.python.stft / istft:
 *   n_fft = 512 (power of two -> radix-2 FFT links unchanged; replaces the
 *                native 320 which is not a power of two)
 *   hop   = 160 (10 ms @ 16 kHz; hop < n_fft/2 -> COLA-valid for Hann)
 *   window = hann_periodic
 * giving N_FFT/2 + 1 = 257 magnitude bins per frame.
 *
 * Streaming: the codec delivers a 160-sample hop each step. An analysis ring
 * buffer accumulates hops into 512-sample frames; a synthesis ring buffer
 * overlap-adds the reconstructed frames before the codec drains a hop.
 */

#define NSNET2_SR         16000
#define NSNET2_HOP        160      /* samples per hop = 10 ms           */
#define NSNET2_N_FFT      512      /* power-of-two analysis window       */
#define NSNET2_N_BINS     257      /* STFT magnitude bins (N_FFT/2 + 1)  */
#define NSNET2_GRU_HIDDEN 400      /* GRU hidden width (both layers)     */

typedef struct {
    audio_stft_ctx_t stft;
    audio_ringbuf_t in_rb;    /* analysis: hops -> frames               */
    audio_ringbuf_t out_rb;   /* synthesis: overlap-add accumulator     */

    /* Latest complex spectrum -- the mask multiplies this. */
    float spec_real[NSNET2_N_BINS];
    float spec_imag[NSNET2_N_BINS];

    /* Persistent GRU hidden states. */
    float gru1_state[NSNET2_GRU_HIDDEN];
    float gru2_state[NSNET2_GRU_HIDDEN];

    int32_t primed;
} nsnet2_ctx_t;

void nsnet2_ctx_init(nsnet2_ctx_t *ctx);

/*
 * Analysis. Push one HOP-sample input block; once a full N_FFT frame is
 * available compute the windowed STFT, write the 257-bin magnitude to
 * mag_out, and retain the complex spectrum for synthesis. Returns 1 when
 * mag_out was produced, 0 during warm-up (mag_out zeroed).
 */
int nsnet2_stft_magnitude(nsnet2_ctx_t *ctx, const float *in_hop,
                          float *mag_out);

/*
 * Synthesis. Apply the model's per-bin mask to the retained complex
 * spectrum, inverse-STFT, overlap-add (COLA-normalised), and emit one HOP of
 * enhanced samples. Returns 1 when a real hop was emitted, 0 during warm-up
 * (audio_out zeroed).
 */
int nsnet2_apply_mask_and_reconstruct(nsnet2_ctx_t *ctx, const float *mask,
                                      float *audio_out);

#endif
