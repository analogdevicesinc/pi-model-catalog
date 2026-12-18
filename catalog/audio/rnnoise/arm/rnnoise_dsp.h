/* Copyright © 2026 Analog Devices, Inc. */
/*
 * RNNoise signal path in C99: 48 kHz audio to the 65-dim feature, and the 32
 * band gains back to audio.
 *
 * This is the same chain as python/rnnoise_dsp.py, in fixed-size buffers with
 * no allocation, no C library beyond <math.h> and <string.h>, and no
 * architecture-specific code. It is what the Cortex-M55 firmware runs around
 * the Ethos-U program (arm/pre_post.c).
 *
 * Derived from the reference implementation in xiph/rnnoise (Jean-Marc Valin,
 * Mozilla, Xiph.Org; BSD-3-Clause), which is where the band edges, the window,
 * the pitch estimator and the comb filter come from. The 960-point transform is
 * a two-factor decomposition written for this port: 960 = 64 * 15 is not a
 * power of two, so a radix-2 FFT cannot be used on its own.
 *
 * Working set: 42,416 bytes of state per stream, 14 KB of shared tables and
 * about 10 KB of stack, none of it allocated. Per 10 ms frame the chain costs
 * three 960-point transforms and one pitch search over 768 lags.
 */
#ifndef RNNOISE_DSP_H
#define RNNOISE_DSP_H

#include <stdint.h>

#define RNNOISE_SR            48000
#define RNNOISE_FRAME         480   /* samples per 10 ms hop                 */
#define RNNOISE_WINDOW        960   /* analysis size, two hops               */
#define RNNOISE_FREQ          481   /* bins of the 960-point real transform  */
#define RNNOISE_BANDS         32    /* band gains the network predicts       */
#define RNNOISE_FEAT_DIM      65    /* 32 cepstral + 32 pitch-corr + 1 lag   */

#define RNNOISE_PITCH_MIN     60
#define RNNOISE_PITCH_MAX     768
#define RNNOISE_PITCH_FRAME   960
#define RNNOISE_PITCH_BUF     (RNNOISE_PITCH_MAX + RNNOISE_PITCH_FRAME)

/* Total band energy below this and the frame is treated as silence: the
 * network is not run, no gain is applied, and the recurrent state is left
 * alone so a pause cannot drag it off. Calibrated for int16-range samples. */
#define RNNOISE_SILENCE_ENERGY 0.04f

typedef struct {
    float r, i;
} rnnoise_cpx;

typedef struct {
    float analysis_mem[RNNOISE_FRAME];
    float synthesis_mem[RNNOISE_FRAME];
    float pitch_buf[RNNOISE_PITCH_BUF];
    float hp_mem[2];
    float last_band_gain[RNNOISE_BANDS];
    int   last_period;
    float last_gain;
    /* The frame just analysed. */
    rnnoise_cpx cur_X[RNNOISE_FREQ];
    rnnoise_cpx cur_P[RNNOISE_FREQ];
    float cur_Ex[RNNOISE_BANDS];
    float cur_Ep[RNNOISE_BANDS];
    float cur_Exp[RNNOISE_BANDS];
    /* The frame before it, which is the one the gains act on. Holding the
     * output back one hop lets a frame's own spectrum inform its gain, and
     * costs the second 10 ms of the 20 ms algorithmic delay. */
    rnnoise_cpx held_X[RNNOISE_FREQ];
    rnnoise_cpx held_P[RNNOISE_FREQ];
    float held_Ex[RNNOISE_BANDS];
    float held_Ep[RNNOISE_BANDS];
    float held_Exp[RNNOISE_BANDS];
    /* Transform scratch, here rather than on the stack: a 960-point complex
     * buffer is 7.5 KB and MCU stacks are small. */
    rnnoise_cpx scratch[RNNOISE_WINDOW];
    rnnoise_cpx stage[RNNOISE_WINDOW];
} rnnoise_dsp_t;

/* Zero the stream state and build the shared tables on first use. */
void rnnoise_dsp_init(rnnoise_dsp_t *st);

/*
 * One 480-sample frame in (int16-range float PCM), one 65-dim feature out.
 * Applies the DC blocker, runs the analysis transform, estimates the pitch and
 * holds this frame's spectra for the synthesis side.
 *
 * Returns 1 when the frame is silence, in which case `features` is zeroed and
 * the caller must skip the network and skip rnnoise_dsp_apply_gains().
 */
int rnnoise_dsp_analyse(rnnoise_dsp_t *st, const float *frame,
                        float *features);

/* Apply one frame's 32 predicted band gains to the frame held back by
 * rnnoise_dsp_analyse(). Call between analyse() and synthesise(), and only
 * when analyse() returned 0. */
void rnnoise_dsp_apply_gains(rnnoise_dsp_t *st, const float *gains);

/* Emit the 480 output samples for the held frame, advance the overlap-add
 * memory, and promote the frame just analysed to be the held one. Always
 * called, silence or not, and always last in the hop. */
void rnnoise_dsp_synthesise(rnnoise_dsp_t *st, float *out);

#endif /* RNNOISE_DSP_H */
