#ifndef FASTENHANCER_PRE_POST_H
#define FASTENHANCER_PRE_POST_H

#include <stdint.h>

#include "audio_stft.h"

/*
 * FastEnhancer-S front end and back end, one call per 256-sample hop at 16 kHz.
 *
 * Analysis, per hop:
 *   frame      the previous hop and this one, 512 samples
 *   window     periodic Hann (torch.hann_window(512))
 *   rFFT       257 bins; the Nyquist bin is dropped, leaving 256
 *   compress   (re, im) scaled by |X|^(0.3 - 1), so the magnitude becomes |X|^0.3,
 *              with |X| floored at 1e-5 inside the gain
 *   model in   256 x 2 values, bin-major: re[0], im[0], re[1], im[1], ...
 *
 * Synthesis, per hop:
 *   mask       256 x 2 values from the network in the same layout
 *   product    Y = mask * compressed spectrum, as complex numbers
 *   expand     Y scaled by |Y|^(1/0.3 - 1)
 *   irFFT      Nyquist bin restored as zero, inverse transform with 1/512 scaling
 *   window     analysis window over the sum of squared overlapping windows
 *   overlap    first half added to the second half of the previous frame
 *
 * The output lags the input by one hop. Three GRU states of 36 x 48 values are
 * carried between calls through the program's own input and output.
 */

#define FASTENHANCER_SR              16000
#define FASTENHANCER_N_FFT           512
#define FASTENHANCER_HOP             256
#define FASTENHANCER_N_BINS          256
#define FASTENHANCER_WINDOW_SAMPLES  512
#define FASTENHANCER_WINDOW_HOP      256

/* Values per model input: 256 bins of (re, im). */
#define FASTENHANCER_SPEC_LEN        (FASTENHANCER_N_BINS * 2)
/* Recurrent state: three blocks of 36 frequency rows by 48 channels. */
#define FASTENHANCER_RF_BLOCKS       3
#define FASTENHANCER_RF_FREQ         36
#define FASTENHANCER_RF_CHANNELS     48
#define FASTENHANCER_STATE_LEN       (FASTENHANCER_RF_BLOCKS * FASTENHANCER_RF_FREQ * FASTENHANCER_RF_CHANNELS)

typedef struct {
    audio_stft_ctx_t stft;
    /* Analysis window over the steady-state sum of squared overlapping windows. */
    float synth_window[FASTENHANCER_N_FFT];
    /* The previous input hop, the first half of the next frame. */
    float prev[FASTENHANCER_N_FFT - FASTENHANCER_HOP];
    /* The second half of the previous synthesis frame. */
    float tail[FASTENHANCER_N_FFT - FASTENHANCER_HOP];
    /* Compressed spectrum of the current frame; the mask multiplies it. */
    float spec[FASTENHANCER_SPEC_LEN];
    /* GRU states, block 0 first, each 36 x 48 row-major. */
    float state[FASTENHANCER_STATE_LEN];
} fastenhancer_ctx_t;

/* Build the STFT context and the synthesis window, zero the history and the
 * states. Returns 0 on success. */
int fastenhancer_ctx_init(fastenhancer_ctx_t *ctx);

/* Analysis. Push one 256-sample hop; write the 512-value compressed spectrum
 * the network reads to spec_out and keep a copy in the context. */
void fastenhancer_pre_step(fastenhancer_ctx_t *ctx, const float *hop, float *spec_out);

/* Synthesis. Apply the network's 512-value mask to the retained spectrum,
 * resynthesise, overlap-add, and write 256 output samples. */
void fastenhancer_post_step(fastenhancer_ctx_t *ctx, const float *mask, float *out);

/* The network input for a whole clip, as python/model.py compute_features
 * returns it: frame t is the 512 samples ending at the end of hop t, with 256
 * zeros ahead of the first sample and zeros after the last, for
 * ceil((n + 256) / 256) frames. out receives frames x 256 x 2 values, row-major.
 * Returns the frame count. */
int fastenhancer_compute_features(const float *audio, uint32_t n, float *out);

#endif
