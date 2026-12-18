#include "pre_post.h"

#include <math.h>
#include <string.h>

#include "arm_math.h"

#if defined(__ARM_FEATURE_MVE) && (__ARM_FEATURE_MVE & 2)
#include <arm_mve.h>
#define EFFICIENTAT_MVE 1
#endif

/* Constant tables from python/features.py (efficientat_mel.c): the symmetric Hann
 * window and the Kaldi mel triangles as first bin, length and packed weights. */
extern const float efficientat_hann800[EFFICIENTAT_WIN_LENGTH];
extern const uint16_t efficientat_mel_first[EFFICIENTAT_MEL_BANDS];
extern const uint16_t efficientat_mel_len[EFFICIENTAT_MEL_BANDS];
extern const uint16_t efficientat_mel_off[EFFICIENTAT_MEL_BANDS];
extern const float efficientat_mel_w[];

/* The window sits centred in the FFT frame, as torch.stft pads it. */
#define WIN_OFFSET ((EFFICIENTAT_N_FFT - EFFICIENTAT_WIN_LENGTH) / 2)   /* 112 */

/* Pre-emphasised sample j of a length-L signal (y[j] = x[j + 1] - 0.97 x[j]),
 * reflected about both ends as the centred STFT's padding does. */
static inline float preemph_at(const float *x, int32_t L, int32_t j) {
    if (j < 0) j = -j;
    else if (j > L - 1) j = 2 * (L - 1) - j;
    return x[j + 1] - EFFICIENTAT_PREEMPHASIS * x[j];
}

#ifdef EFFICIENTAT_MVE
/* Natural log of four positive normal floats: the Cephes logf polynomial
 * (relative error about 1e-7), with frexp done on the bits. */
static inline float32x4_t log_f32x4(float32x4_t x) {
    const uint32x4_t bits = vreinterpretq_u32_f32(x);
    int32x4_t e = vsubq_n_s32(vreinterpretq_s32_u32(vshrq_n_u32(bits, 23)), 126);
    float32x4_t m = vreinterpretq_f32_u32(vorrq_u32(vandq_u32(bits, vdupq_n_u32(0x807FFFFFu)),
                                                   vdupq_n_u32(0x3F000000u)));      /* [0.5, 1) */
    const mve_pred16_t small = vcmpltq_n_f32(m, 0.707106781186547524f);
    e = vsubq_m_n_s32(e, e, 1, small);
    m = vaddq_m_f32(m, m, m, small);                    /* m < sqrt(1/2): use 2m */
    m = vsubq_n_f32(m, 1.0f);
    const float32x4_t z = vmulq_f32(m, m);
    float32x4_t y = vdupq_n_f32(7.0376836292e-2f);
    y = vfmaq_f32(vdupq_n_f32(-1.1514610310e-1f), y, m);
    y = vfmaq_f32(vdupq_n_f32(1.1676998740e-1f), y, m);
    y = vfmaq_f32(vdupq_n_f32(-1.2420140846e-1f), y, m);
    y = vfmaq_f32(vdupq_n_f32(1.4249322787e-1f), y, m);
    y = vfmaq_f32(vdupq_n_f32(-1.6668057665e-1f), y, m);
    y = vfmaq_f32(vdupq_n_f32(2.0000714765e-1f), y, m);
    y = vfmaq_f32(vdupq_n_f32(-2.4999993993e-1f), y, m);
    y = vfmaq_f32(vdupq_n_f32(3.3333331174e-1f), y, m);
    y = vmulq_f32(vmulq_f32(y, m), z);
    const float32x4_t ef = vcvtq_f32_s32(e);
    y = vfmaq_f32(y, ef, vdupq_n_f32(-2.12194440e-4f));
    y = vfmaq_f32(y, z, vdupq_n_f32(-0.5f));
    return vfmaq_f32(vaddq_f32(m, y), ef, vdupq_n_f32(0.693359375f));
}
#endif

static arm_rfft_fast_instance_f32 fft;
static int fft_ready;

/* Frame t of the window's log-mel into column t of mel_out (band-major, 200
 * frames a band). Frame t is centred on pre-emphasised sample 320 t. */
static void mel_frame(const float *audio, int32_t L, int32_t t, float *mel_out) {
    static float frame[EFFICIENTAT_N_FFT] __attribute__((aligned(16)));
    static float spec[EFFICIENTAT_N_FFT] __attribute__((aligned(16)));
    static float power[EFFICIENTAT_N_FREQ] __attribute__((aligned(16)));
    static float mel_col[EFFICIENTAT_MEL_BANDS] __attribute__((aligned(16)));
    const float scale = 1.0f / EFFICIENTAT_MEL_SCALE;
    const float bias = EFFICIENTAT_MEL_OFFSET / EFFICIENTAT_MEL_SCALE;

    const int32_t base = t * EFFICIENTAT_HOP - EFFICIENTAT_WIN_LENGTH / 2;
    float *w = frame + WIN_OFFSET;
    if (base >= 0 && base + EFFICIENTAT_WIN_LENGTH <= L) {
        const float *xp = audio + base;
#ifdef EFFICIENTAT_MVE
        for (int32_t k = 0; k < EFFICIENTAT_WIN_LENGTH; k += 4) {
            const float32x4_t y = vfmsq_f32(vld1q_f32(xp + k + 1), vld1q_f32(xp + k),
                                            vdupq_n_f32(EFFICIENTAT_PREEMPHASIS));
            vst1q_f32(w + k, vmulq_f32(y, vld1q_f32(efficientat_hann800 + k)));
        }
#else
        for (int32_t k = 0; k < EFFICIENTAT_WIN_LENGTH; ++k)
            w[k] = (xp[k + 1] - EFFICIENTAT_PREEMPHASIS * xp[k]) * efficientat_hann800[k];
#endif
    } else {
        for (int32_t k = 0; k < EFFICIENTAT_WIN_LENGTH; ++k)
            w[k] = preemph_at(audio, L, base + k) * efficientat_hann800[k];
    }
    /* arm_rfft_fast_f32 uses its input as scratch: re-zero the padding every frame. */
    memset(frame, 0, WIN_OFFSET * sizeof(float));
    memset(frame + WIN_OFFSET + EFFICIENTAT_WIN_LENGTH, 0, WIN_OFFSET * sizeof(float));
    arm_rfft_fast_f32(&fft, frame, spec, 0);

    /* Packed output: spec[0] = Re X[0], spec[1] = Re X[512], then (Re, Im) of X[1..511]. */
    power[0] = spec[0] * spec[0];
    power[EFFICIENTAT_N_FFT / 2] = spec[1] * spec[1];
    arm_cmplx_mag_squared_f32(spec + 2, power + 1, EFFICIENTAT_N_FFT / 2 - 1);

    for (int32_t m = 0; m < EFFICIENTAT_MEL_BANDS; ++m) {
        const float *wm = efficientat_mel_w + efficientat_mel_off[m];
        const float *pm = power + efficientat_mel_first[m];
        float acc = 0.0f;
        for (int32_t k = 0; k < (int32_t)efficientat_mel_len[m]; ++k) acc += wm[k] * pm[k];
        mel_col[m] = acc + EFFICIENTAT_LOG_EPS;
    }
#ifdef EFFICIENTAT_MVE
    for (int32_t m = 0; m < EFFICIENTAT_MEL_BANDS; m += 4)
        vst1q_f32(mel_col + m, vfmaq_f32(vdupq_n_f32(bias), log_f32x4(vld1q_f32(mel_col + m)),
                                         vdupq_n_f32(scale)));
#else
    for (int32_t m = 0; m < EFFICIENTAT_MEL_BANDS; ++m) mel_col[m] = logf(mel_col[m]) * scale + bias;
#endif
    for (int32_t m = 0; m < EFFICIENTAT_MEL_BANDS; ++m) mel_out[m * EFFICIENTAT_MEL_FRAMES + t] = mel_col[m];
}

/*
 * Log-mel of one 2 s window, frame by frame: pre-emphasis and the Hann window into
 * a zero-padded 1024-sample frame, CMSIS-DSP real FFT, power spectrum, the sparse
 * Kaldi mel triangles, log and the upstream affine normalisation. 64,000 samples
 * give the program's 200 frames; a shorter window leaves the frames it does not
 * reach at the log floor.
 */
void efficientat_compute_mel(const float *audio, uint32_t n_samples, float *mel_out) {
    if (!fft_ready) {
        arm_rfft_fast_init_f32(&fft, EFFICIENTAT_N_FFT);
        fft_ready = 1;
    }
    const int32_t L = n_samples > 1u ? (int32_t)n_samples - 1 : 0;
    int32_t frames = 0;
    if (L > EFFICIENTAT_N_FFT / 2) {       /* reflect padding needs more than 512 samples */
        frames = 1 + L / EFFICIENTAT_HOP;
        if (frames > EFFICIENTAT_MEL_FRAMES) frames = EFFICIENTAT_MEL_FRAMES;
    }
    for (int32_t t = 0; t < frames; ++t) mel_frame(audio, L, t, mel_out);

    const float floor_val = (logf(EFFICIENTAT_LOG_EPS) + EFFICIENTAT_MEL_OFFSET) / EFFICIENTAT_MEL_SCALE;
    for (int32_t m = 0; m < EFFICIENTAT_MEL_BANDS; ++m)
        for (int32_t t = frames; t < EFFICIENTAT_MEL_FRAMES; ++t)
            mel_out[m * EFFICIENTAT_MEL_FRAMES + t] = floor_val;
}

/*
 * The same log-mel for a window that moved by `shift` frames (shift * 320 samples)
 * since mel_out was computed for the previous one. Frames 2 .. 198 - shift of the new
 * window read no padding in either window, so they equal frames 2 + shift .. 198 of
 * the old one and move; the rest (the two reflect-padded frames at each edge and the
 * new audio) are computed. The result equals efficientat_compute_mel's.
 */
void efficientat_compute_mel_shift(const float *audio, uint32_t shift, float *mel_out) {
    const int32_t L = EFFICIENTAT_WINDOW_SAMPLES - 1;
    const int32_t keep_hi = EFFICIENTAT_MEL_FRAMES - 2 - (int32_t)shift;   /* last moved frame */
    if (!fft_ready || shift == 0u || keep_hi < 2) {
        efficientat_compute_mel(audio, EFFICIENTAT_WINDOW_SAMPLES, mel_out);
        return;
    }
    for (int32_t m = 0; m < EFFICIENTAT_MEL_BANDS; ++m) {
        float *row = mel_out + m * EFFICIENTAT_MEL_FRAMES;
        memmove(row + 2, row + 2 + shift, (size_t)(keep_hi - 1) * sizeof(float));
    }
    mel_frame(audio, L, 0, mel_out);
    mel_frame(audio, L, 1, mel_out);
    for (int32_t t = keep_hi + 1; t < EFFICIENTAT_MEL_FRAMES; ++t) mel_frame(audio, L, t, mel_out);
}

static float _sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

void efficientat_postprocess(const float *logits, efficientat_tag_t *out, int top_k) {
    /* Apply sigmoid and find top-k by repeated argmax. */
    float scores[EFFICIENTAT_CLASSES];
    for (uint32_t i = 0; i < EFFICIENTAT_CLASSES; i++)
        scores[i] = _sigmoid(logits[i]);

    for (int k = 0; k < top_k; k++) {
        uint16_t best = 0;
        float best_s = scores[0];
        for (uint32_t i = 1; i < EFFICIENTAT_CLASSES; i++) {
            if (scores[i] > best_s) { best_s = scores[i]; best = (uint16_t)i; }
        }
        out[k].class_id = best;
        out[k].score = best_s;
        scores[best] = -1.0f;  /* exclude from next round */
    }
}
