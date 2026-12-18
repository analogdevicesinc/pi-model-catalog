#include "pre_post.h"

#include <math.h>
#include <stddef.h>
#include <string.h>

#include "audio_mel.h"
#include "audio_stft.h"

/* efficientsed_mel.bin as a C array (efficientsed_mel.c): float32, row-major (N_MELS, N_FREQ). */
extern const uint8_t efficientsed_mel_weights[];

static audio_stft_ctx_t stft_ctx;
static int stft_ready = 0;

static int ensure_stft(void) {
    if (!stft_ready) {
        if (audio_stft_init_ex(&stft_ctx, EFFICIENTSED_N_FFT, EFFICIENTSED_WIN_LENGTH,
                               STFT_WIN_HANN_SYMMETRIC) != 0) {
            return -1;
        }
        stft_ready = 1;
    }
    return 0;
}

/* One normalised log-mel column from the N_FFT + 1 samples x[0 .. N_FFT]. */
static void mel_column(const float *x, float *col) {
    static float frame[EFFICIENTSED_N_FFT];
    static float re[EFFICIENTSED_N_FREQ];
    static float im[EFFICIENTSED_N_FREQ];
    static float power[EFFICIENTSED_N_FREQ];
    const float *mel_w = (const float *)(const void *)efficientsed_mel_weights;

    for (int i = 0; i < EFFICIENTSED_N_FFT; ++i) {
        frame[i] = x[i + 1] - EFFICIENTSED_PREEMPHASIS * x[i];
    }
    audio_stft_frame(&stft_ctx, frame, re, im);
    for (int k = 0; k < EFFICIENTSED_N_FREQ; ++k) {
        power[k] = re[k] * re[k] + im[k] * im[k];
    }
    audio_mel_apply_power(power, mel_w, EFFICIENTSED_N_FREQ, EFFICIENTSED_N_MELS, col);
    for (int m = 0; m < EFFICIENTSED_N_MELS; ++m) {
        float v = col[m] < EFFICIENTSED_LOG_EPS ? EFFICIENTSED_LOG_EPS : col[m];
        col[m] = (logf(v) + EFFICIENTSED_NORM_OFFSET) / EFFICIENTSED_NORM_SCALE;
    }
}

int efficientsed_compute_features(const float *audio, uint32_t n, float *out) {
    if (audio == NULL || out == NULL || n < (uint32_t)EFFICIENTSED_N_FFT + 1u) {
        return -1;
    }
    if (ensure_stft() != 0) {
        return -1;
    }
    uint32_t frames = (n - 1u - (uint32_t)EFFICIENTSED_N_FFT) / (uint32_t)EFFICIENTSED_HOP + 1u;
    float col[EFFICIENTSED_N_MELS];
    for (uint32_t f = 0; f < frames; ++f) {
        mel_column(audio + f * (uint32_t)EFFICIENTSED_HOP, col);
        for (uint32_t m = 0; m < (uint32_t)EFFICIENTSED_N_MELS; ++m) {
            out[m * frames + f] = col[m];
        }
    }
    return 0;
}

void efficientsed_stream_init(efficientsed_stream_t *s) {
    memset(s, 0, sizeof(*s));
}

int efficientsed_push_hop(efficientsed_stream_t *s, const float *hop, float *ifm) {
    const size_t keep = (size_t)(EFFICIENTSED_STREAM_HIST - EFFICIENTSED_HOP);
    memmove(s->hist, s->hist + EFFICIENTSED_HOP, sizeof(float) * keep);
    memcpy(s->hist + keep, hop, sizeof(float) * (size_t)EFFICIENTSED_HOP);
    s->hops++;
    /* After hop h (0-based) the history ends at sample 160 (h + 1) - 1, which is the
     * first point at which frame g = h - 1 has all of samples 160 g - 256 .. 160 g + 256.
     * They start 2 * HOP + CONTEXT samples before the end of the history. */
    if (s->hops < 2u) {
        return 0;
    }
    if (ensure_stft() != 0) {
        return 0;
    }
    uint32_t g = s->hops - 2u;
    float col[EFFICIENTSED_N_MELS];
    mel_column(s->hist + EFFICIENTSED_STREAM_HIST - 2 * EFFICIENTSED_HOP - EFFICIENTSED_CONTEXT, col);
    uint32_t k = g % (uint32_t)EFFICIENTSED_N_FRAMES;
    for (uint32_t m = 0; m < (uint32_t)EFFICIENTSED_N_MELS; ++m) {
        ifm[m * (uint32_t)EFFICIENTSED_N_FRAMES + k] = col[m];
    }
    return k == (uint32_t)EFFICIENTSED_N_FRAMES - 1u ? 1 : 0;
}

static float median_of(float *v, int n) {
    for (int i = 1; i < n; ++i) {
        float x = v[i];
        int j = i - 1;
        while (j >= 0 && v[j] > x) {
            v[j + 1] = v[j];
            --j;
        }
        v[j + 1] = x;
    }
    return v[n / 2];
}

static float sigmoid(float x) {
    return (float)(1.0 / (1.0 + exp(-(double)x)));
}

uint32_t efficientsed_decode(const float *logits, float threshold,
                             efficientsed_event_t *events, uint32_t max_events) {
    const int T = EFFICIENTSED_OUT_FRAMES;
    const int C = EFFICIENTSED_N_CLASSES;
    const int H = EFFICIENTSED_MEDIAN_WIDTH / 2;
    /* The sigmoid is monotone: a median probability above threshold is a median logit above
     * the threshold's logit. */
    float cut;
    if (threshold <= 0.0f) {
        cut = -HUGE_VALF;
    } else if (threshold >= 1.0f) {
        cut = HUGE_VALF;
    } else {
        cut = (float)log((double)threshold / (1.0 - (double)threshold));
    }
    uint32_t n = 0;
    for (int c = 0; c < C && n < max_events; ++c) {
        int start = -1;
        for (int t = 0; t <= T && n < max_events; ++t) {
            int on = 0;
            if (t < T) {
                float w[EFFICIENTSED_MEDIAN_WIDTH];
                for (int d = -H; d <= H; ++d) {
                    int j = t + d;
                    if (j < 0) {
                        j = -j - 1;
                    } else if (j >= T) {
                        j = 2 * T - j - 1;
                    }
                    w[d + H] = logits[j * C + c];
                }
                on = median_of(w, EFFICIENTSED_MEDIAN_WIDTH) > cut;
            }
            if (on && start < 0) {
                start = t;
            } else if (!on && start >= 0) {
                float peak = logits[start * C + c];
                for (int j = start + 1; j < t; ++j) {
                    if (logits[j * C + c] > peak) {
                        peak = logits[j * C + c];
                    }
                }
                events[n].class_index = (uint16_t)c;
                events[n].start_frame = (uint16_t)start;
                events[n].end_frame = (uint16_t)t;
                events[n].peak = sigmoid(peak);
                ++n;
                start = -1;
            }
        }
    }
    for (uint32_t i = 1; i < n; ++i) {
        efficientsed_event_t e = events[i];
        uint32_t j = i;
        while (j > 0 && (events[j - 1].start_frame > e.start_frame ||
                         (events[j - 1].start_frame == e.start_frame && events[j - 1].peak < e.peak))) {
            events[j] = events[j - 1];
            --j;
        }
        events[j] = e;
    }
    return n;
}

void efficientsed_clip_top_k(const float *logits, uint32_t k, uint16_t *index, float *value) {
    for (uint32_t i = 0; i < k; ++i) {
        index[i] = 0;
        value[i] = -HUGE_VALF;
    }
    for (int c = 0; c < EFFICIENTSED_N_CLASSES; ++c) {
        float best = logits[c];
        for (int t = 1; t < EFFICIENTSED_OUT_FRAMES; ++t) {
            float v = logits[t * EFFICIENTSED_N_CLASSES + c];
            if (v > best) {
                best = v;
            }
        }
        for (uint32_t i = 0; i < k; ++i) {
            if (best > value[i]) {
                for (uint32_t j = k - 1; j > i; --j) {
                    index[j] = index[j - 1];
                    value[j] = value[j - 1];
                }
                index[i] = (uint16_t)c;
                value[i] = best;
                break;
            }
        }
    }
    for (uint32_t i = 0; i < k; ++i) {
        value[i] = sigmoid(value[i]);
    }
}
