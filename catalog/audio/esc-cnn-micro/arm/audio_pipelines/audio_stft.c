/* Copyright © 2026 Analog Devices, Inc. */
/* SPDX-License-Identifier: Apache-2.0
 * This file is licensed under the Apache License, Version 2.0
 * (https://www.apache.org/licenses/LICENSE-2.0), whatever licence covers
 * the directory it is copied into. */
/*
 * audio_stft.c -- radix-2 Cooley-Tukey FFT, mixed radix-2/radix-5 FFT,
 * and windowed framing.
 *
 * Plain C99, no CMSIS, no libm beyond cos/sin/pow and their float forms. If
 * you link against CMSIS-DSP on a Cortex-M55 board, swap audio_stft_frame()
 * for arm_rfft_fast_f32(); the surrounding pipeline stays the same.
 */
#include "audio_stft.h"

#include <math.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846f
#endif

/* Double-precision 2 pi for the tables the mixed-radix path and the hamming
 * and povey windows are built from. */
#define AP_TWO_PI_D 6.28318530717958647692528676655900577

static int is_power_of_two(int32_t n)
{
    return n > 0 && (n & (n - 1)) == 0;
}

static int32_t int_log2(int32_t n)
{
    int32_t k = 0;
    while ((1 << k) < n) { ++k; }
    return k;
}

/* n = 2^a * 5^b with a >= 1. Returns 0 and the two exponents, or -1. */
static int radix25_split(int32_t n, int32_t *a, int32_t *b)
{
    int32_t na = 0;
    int32_t nb = 0;
    if (n <= 0) { return -1; }
    while ((n & 1) == 0) { n >>= 1; ++na; }
    while (n % 5 == 0) { n /= 5; ++nb; }
    if (n != 1 || na < 1) { return -1; }
    *a = na;
    *b = nb;
    return 0;
}

static void build_window(float *w, int32_t n, stft_window_t type)
{
    for (int32_t k = 0; k < n; ++k) {
        switch (type) {
        case STFT_WIN_HANN_PERIODIC:
            w[k] = 0.5f - 0.5f * cosf(2.0f * M_PI * (float)k / (float)n);
            break;
        case STFT_WIN_HANN_SYMMETRIC:
            w[k] = 0.5f - 0.5f * cosf(2.0f * M_PI * (float)k / (float)(n - 1));
            break;
        case STFT_WIN_RECT:
        default:
            w[k] = 1.0f;
            break;
        }
    }
}

/* Hamming and povey, computed in double and stored as float. Povey follows
 * Kaldi's GetWindow(): a = 2 pi / (n - 1), pow(0.5 - 0.5 cos(a k), 0.85). */
static void build_window_d(float *w, int32_t n, stft_window_t type)
{
    if (type == STFT_WIN_HAMMING) {
        for (int32_t k = 0; k < n; ++k) {
            w[k] = (float)(0.54 - 0.46 * cos(AP_TWO_PI_D * (double)k / (double)n));
        }
    } else {
        double a = AP_TWO_PI_D / (double)(n - 1);
        for (int32_t k = 0; k < n; ++k) {
            w[k] = (float)pow(0.5 - 0.5 * cos(a * (double)k), 0.85);
        }
    }
}

int audio_stft_window(float *w, int32_t n, stft_window_t window)
{
    if (!w || n < 2) { return -1; }
    if (window == STFT_WIN_HAMMING || window == STFT_WIN_POVEY) {
        build_window_d(w, n, window);
    } else {
        build_window(w, n, window);
    }
    return 0;
}

int audio_stft_init(audio_stft_ctx_t *ctx, int32_t n_fft, stft_window_t window)
{
    return audio_stft_init_ex(ctx, n_fft, n_fft, window);
}

int audio_stft_init_ex(audio_stft_ctx_t *ctx, int32_t n_fft, int32_t win_length,
                       stft_window_t window)
{
    int32_t a = 0;
    int32_t b = 0;
    if (!ctx) { return -1; }
    if (n_fft < 4 || n_fft > STFT_MAX_N_FFT) { return -1; }
    if (win_length < 2 || win_length > n_fft) { return -1; }
    int radix2 = is_power_of_two(n_fft);
    if (!radix2) {
        if (radix25_split(n_fft, &a, &b) != 0) { return -1; }
        /* The mixed-radix path reads twiddle index n_fft/2. */
        if (n_fft / 2 >= STFT_MAX_N_FFT / 2) { return -1; }
    }

    ctx->n_fft = n_fft;
    ctx->window_type = window;
    if (win_length == n_fft) {
        audio_stft_window(ctx->window, n_fft, window);
    } else {
        int32_t left = (n_fft - win_length) / 2;
        memset(ctx->window, 0, sizeof(float) * (size_t)n_fft);
        audio_stft_window(&ctx->window[left], win_length, window);
    }

    if (radix2) {
        /* Twiddle tables: W_n^k = cos(2 pi k / n) - j sin(2 pi k / n).
         * Butterfly code indexes 0..n/2 - 1. */
        for (int32_t k = 0; k < n_fft / 2; ++k) {
            float angle = 2.0f * M_PI * (float)k / (float)n_fft;
            ctx->twiddle_cos[k] = cosf(angle);
            ctx->twiddle_sin[k] = sinf(angle);
        }

        /* Bit-reversal permutation, standard decimation-in-time layout. */
        int32_t log2n = int_log2(n_fft);
        for (int32_t k = 0; k < n_fft; ++k) {
            int32_t r = 0;
            int32_t x = k;
            for (int32_t bit = 0; bit < log2n; ++bit) {
                r = (r << 1) | (x & 1);
                x >>= 1;
            }
            ctx->bitrev[k] = r;
        }
        return 0;
    }

    for (int32_t k = 0; k <= n_fft / 2; ++k) {
        double angle = AP_TWO_PI_D * (double)k / (double)n_fft;
        ctx->twiddle_cos[k] = (float)cos(angle);
        ctx->twiddle_sin[k] = (float)sin(angle);
    }

    /* Mixed-radix leaf permutation. The transform tree has the a radix-2
     * levels on top and the b radix-5 levels below them, so output slot
     * k = hi * 5^b + lo reads input sample bitrev_a(hi) + 2^a * digitrev5_b(lo). */
    int32_t pow5 = n_fft >> a;
    for (int32_t k = 0; k < n_fft; ++k) {
        int32_t hi = k / pow5;
        int32_t lo = k % pow5;
        int32_t rhi = 0;
        for (int32_t bit = 0; bit < a; ++bit) {
            rhi = (rhi << 1) | (hi & 1);
            hi >>= 1;
        }
        int32_t rlo = 0;
        for (int32_t d = 0; d < b; ++d) {
            rlo = rlo * 5 + lo % 5;
            lo /= 5;
        }
        ctx->bitrev[k] = rhi + (rlo << a);
    }
    return 0;
}

/* In-place complex FFT on interleaved (real, imag) buffers of length n_fft.
 * inverse=1 flips the twiddle sign; scaling is done by the caller. */
static void fft_radix2(const audio_stft_ctx_t *ctx,
                       float *re, float *im, int inverse)
{
    int32_t n = ctx->n_fft;

    /* Bit-reversal shuffle. */
    for (int32_t k = 0; k < n; ++k) {
        int32_t j = ctx->bitrev[k];
        if (j > k) {
            float t = re[k]; re[k] = re[j]; re[j] = t;
            t = im[k]; im[k] = im[j]; im[j] = t;
        }
    }

    /* Cooley-Tukey butterflies. */
    for (int32_t size = 2; size <= n; size <<= 1) {
        int32_t half = size >> 1;
        int32_t step = n / size;
        for (int32_t base = 0; base < n; base += size) {
            for (int32_t k = 0; k < half; ++k) {
                int32_t tw = k * step;
                float wr = ctx->twiddle_cos[tw];
                float wi = inverse ? ctx->twiddle_sin[tw] : -ctx->twiddle_sin[tw];
                int32_t a = base + k;
                int32_t b = base + k + half;
                float tr = wr * re[b] - wi * im[b];
                float ti = wr * im[b] + wi * re[b];
                re[b] = re[a] - tr;
                im[b] = im[a] - ti;
                re[a] = re[a] + tr;
                im[a] = im[a] + ti;
            }
        }
    }
}

/* Twiddle exp(-j 2 pi k / n) for 0 <= k < n (conjugated when inverse=1),
 * read from the half table through cos(2 pi - x) = cos x, sin(2 pi - x) = -sin x. */
static void twiddle_at(const audio_stft_ctx_t *ctx, int32_t k, int inverse,
                       float *wr, float *wi)
{
    int32_t n = ctx->n_fft;
    float s;
    if (2 * k <= n) {
        *wr = ctx->twiddle_cos[k];
        s = ctx->twiddle_sin[k];
    } else {
        *wr = ctx->twiddle_cos[n - k];
        s = -ctx->twiddle_sin[n - k];
    }
    *wi = inverse ? s : -s;
}

/* Mixed-radix FFT for n = 2^a * 5^b. The buffers already hold the input in
 * leaf order (see bitrev). Blocks of m transforms are merged p at a time,
 * p = 5 for the first b passes and p = 2 for the last a:
 *
 *   X[q m + u] = sum_r  exp(-j 2 pi r (u + q m) / (p m)) * Y_r[u]
 *
 * where Y_r is the size-m transform held in sub-block r. */
static void fft_radix25(const audio_stft_ctx_t *ctx,
                        float *re, float *im, int inverse)
{
    int32_t n = ctx->n_fft;
    int32_t a = 0;
    int32_t b = 0;
    radix25_split(n, &a, &b);
    int32_t m = 1;

    for (int32_t pass = 0; pass < b; ++pass) {
        int32_t size = 5 * m;
        int32_t fstride = n / size;
        /* zeta^j = exp(-j 2 pi j / 5), j = 0..4. */
        float zr[5];
        float zi[5];
        for (int32_t j = 0; j < 5; ++j) {
            twiddle_at(ctx, j * (n / 5), inverse, &zr[j], &zi[j]);
        }
        for (int32_t base = 0; base < n; base += size) {
            for (int32_t u = 0; u < m; ++u) {
                float yr[5];
                float yi[5];
                yr[0] = re[base + u];
                yi[0] = im[base + u];
                for (int32_t r = 1; r < 5; ++r) {
                    int32_t idx = base + r * m + u;
                    float wr;
                    float wi;
                    twiddle_at(ctx, r * u * fstride, inverse, &wr, &wi);
                    yr[r] = wr * re[idx] - wi * im[idx];
                    yi[r] = wr * im[idx] + wi * re[idx];
                }
                for (int32_t q = 0; q < 5; ++q) {
                    float sr = yr[0];
                    float si = yi[0];
                    for (int32_t r = 1; r < 5; ++r) {
                        int32_t j = (r * q) % 5;
                        sr += zr[j] * yr[r] - zi[j] * yi[r];
                        si += zr[j] * yi[r] + zi[j] * yr[r];
                    }
                    re[base + q * m + u] = sr;
                    im[base + q * m + u] = si;
                }
            }
        }
        m = size;
    }

    for (int32_t pass = 0; pass < a; ++pass) {
        int32_t size = 2 * m;
        int32_t fstride = n / size;
        for (int32_t base = 0; base < n; base += size) {
            for (int32_t u = 0; u < m; ++u) {
                int32_t tw = u * fstride;
                float wr = ctx->twiddle_cos[tw];
                float wi = inverse ? ctx->twiddle_sin[tw] : -ctx->twiddle_sin[tw];
                int32_t i0 = base + u;
                int32_t i1 = base + u + m;
                float tr = wr * re[i1] - wi * im[i1];
                float ti = wr * im[i1] + wi * re[i1];
                re[i1] = re[i0] - tr;
                im[i1] = im[i0] - ti;
                re[i0] = re[i0] + tr;
                im[i0] = im[i0] + ti;
            }
        }
        m = size;
    }
}

int audio_stft_frame(const audio_stft_ctx_t *ctx,
                     const float *in, float *real, float *imag)
{
    if (!ctx || !in || !real || !imag) { return -1; }
    int32_t n = ctx->n_fft;

    /* Scratch buffers -- static so the function is reentrant-free but
     * self-contained. The ARM target runs audio on a single worker. */
    static float re[STFT_MAX_N_FFT];
    static float im[STFT_MAX_N_FFT];

    if (is_power_of_two(n)) {
        for (int32_t k = 0; k < n; ++k) {
            re[k] = in[k] * ctx->window[k];
            im[k] = 0.0f;
        }
        fft_radix2(ctx, re, im, 0);
    } else {
        /* Window and permute into leaf order in one pass. */
        for (int32_t k = 0; k < n; ++k) {
            int32_t j = ctx->bitrev[k];
            re[k] = in[j] * ctx->window[j];
            im[k] = 0.0f;
        }
        fft_radix25(ctx, re, im, 0);
    }

    /* Only n/2 + 1 bins are independent for a real input. */
    int32_t n_freq = n / 2 + 1;
    for (int32_t k = 0; k < n_freq; ++k) {
        real[k] = re[k];
        imag[k] = im[k];
    }
    return 0;
}

int audio_istft_frame(const audio_stft_ctx_t *ctx,
                      const float *real, const float *imag, float *out)
{
    if (!ctx || !real || !imag || !out) { return -1; }
    int32_t n = ctx->n_fft;
    int32_t n_freq = n / 2 + 1;

    static float re[STFT_MAX_N_FFT];
    static float im[STFT_MAX_N_FFT];

    if (is_power_of_two(n)) {
        /* Reconstruct the conjugate-symmetric upper half. */
        for (int32_t k = 0; k < n_freq; ++k) {
            re[k] = real[k];
            im[k] = imag[k];
        }
        for (int32_t k = n_freq; k < n; ++k) {
            re[k] = real[n - k];
            im[k] = -imag[n - k];
        }
        fft_radix2(ctx, re, im, 1);
    } else {
        /* Same spectrum, read straight into leaf order. */
        for (int32_t k = 0; k < n; ++k) {
            int32_t j = ctx->bitrev[k];
            if (j < n_freq) {
                re[k] = real[j];
                im[k] = imag[j];
            } else {
                re[k] = real[n - j];
                im[k] = -imag[n - j];
            }
        }
        fft_radix25(ctx, re, im, 1);
    }
    /* Normalise and emit the real part. */
    float inv = 1.0f / (float)n;
    for (int32_t k = 0; k < n; ++k) {
        out[k] = re[k] * inv;
    }
    return 0;
}
