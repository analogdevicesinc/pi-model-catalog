/*
 * YAMNet log-mel front end on the Cortex-M55.
 *
 * The same arithmetic as python/model.py::log_mel_patches: 25 ms periodic-Hann frames
 * every 10 ms, a 512-point FFT of each (the 400 windowed samples followed by zeros),
 * magnitude, 64 HTK-mel triangles over 125-7500 Hz, log(x + 0.001), and 96-frame patches
 * every 48 frames. One patch is 15,600 samples; consecutive patches are 7,680 samples
 * (0.48 s) apart and share 48 frames, so each new patch computes only its 48 new frames.
 */
#ifndef YAMNET_FRONTEND_H
#define YAMNET_FRONTEND_H

#include <stdint.h>

#define YM_SR             16000
#define YM_WIN              400   /* 25 ms */
#define YM_HOP              160   /* 10 ms */
#define YM_N_FFT            512
#define YM_N_FREQ           257
#define YM_MEL_BINS          64
#define YM_MEL_FRAMES        96   /* frames in one patch */
#define YM_PATCH_HOP_FRAMES  48
#define YM_PATCH_SAMP     15600   /* 0.96 s: samples that make 96 frames */
#define YM_HOP_SAMP        7680   /* 0.48 s between patches */
#define YM_LOG_OFFSET    0.001f

#define YM_TAIL           480   /* three 10 ms blocks: the newest frame plus its look-back */

typedef struct {
    float    window[YM_WIN];                      /* periodic Hann */
    float    mel[YM_MEL_BINS * YM_N_FREQ];        /* row-major (mel, freq) */
    float    tail[YM_TAIL];                       /* the last 30 ms of audio */
    float    patch[YM_MEL_FRAMES * YM_MEL_BINS];  /* log mel, frame-major: [96][64] */
    uint32_t blocks;                              /* 10 ms blocks pushed so far */
    int32_t  fill;                                /* frames in patch[] */
} ym_frontend_t;

/* Build the window and the mel matrix. Returns 0, or -1 if the FFT cannot be set up. */
int ym_frontend_init(ym_frontend_t *fe);

/* Log mel of one frame of YM_WIN samples into out[64]. */
void ym_frontend_frame(const ym_frontend_t *fe, const float *samples, float *out);

/* A whole patch from 15,600 samples: fe->patch = log mel of all 96 frames. */
void ym_frontend_patch(ym_frontend_t *fe, const float *pcm);

/*
 * Streaming: feed the next 10 ms (YM_HOP = 160 samples). Frame j covers samples
 * [160 j, 160 j + 400) and is computed once its last sample has arrived. Returns 1 when
 * fe->patch holds a new patch (frames 48 k .. 48 k + 95, i.e. samples 7680 k onwards),
 * else 0. The first patch is ready after 98 blocks, then one every 48 blocks (0.48 s).
 */
int ym_frontend_push(ym_frontend_t *fe, const float *block);

#endif
