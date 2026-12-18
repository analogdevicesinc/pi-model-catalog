/* Copyright © 2026 Analog Devices, Inc. */
/*
 * RNNoise signal path in C99. See rnnoise_dsp.h for the contract and for the
 * upstream attribution.
 */
#include "rnnoise_dsp.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#define NB      RNNOISE_BANDS
#define FRAME   RNNOISE_FRAME
#define WINDOW  RNNOISE_WINDOW
#define FREQ    RNNOISE_FREQ
#define NFEAT   RNNOISE_FEAT_DIM

/* FFT bin edges of the 32 bands, ERB-spaced downward from 20 kHz. */
static const int eband[NB + 2] = {
    0, 2, 4, 6, 8, 10, 12, 15, 18, 21, 24, 28, 32, 36, 41, 47, 53, 60, 68,
    77, 87, 98, 110, 124, 140, 157, 176, 198, 223, 251, 282, 317, 356, 400
};

/* Octave-error check points, indexed by the divisor k. */
static const int second_check[16] = {0, 0, 3, 2, 3, 2, 5, 2, 3, 2, 3, 2, 5, 2, 3, 2};

/* -------------------------------------------------------------------------
 * Shared tables. Built once; every stream reads them.
 * ------------------------------------------------------------------------- */
static int tables_ready = 0;
static float half_window[FRAME];
static float dct_table[NB * NB];
/* w960[m] = exp(-2*pi*i*m/960). Every twiddle any stage of the 960-point
 * transform needs is one entry of this table, because 64 and 15 both divide
 * 960. */
static rnnoise_cpx w960[WINDOW];
static int fft64_rev[64];

static void build_tables(void)
{
    int i, j, b, r;
    if (tables_ready) return;
    for (i = 0; i < FRAME; i++) {
        double s = sin(0.5 * M_PI * (i + 0.5) / FRAME);
        half_window[i] = (float)sin(0.5 * M_PI * s * s);
    }
    for (i = 0; i < NB; i++) {
        for (j = 0; j < NB; j++) {
            double v = cos((i + 0.5) * j * M_PI / NB);
            if (j == 0) v *= sqrt(0.5);
            dct_table[i * NB + j] = (float)v;
        }
    }
    for (i = 0; i < WINDOW; i++) {
        w960[i].r = (float)cos(-2.0 * M_PI * i / WINDOW);
        w960[i].i = (float)sin(-2.0 * M_PI * i / WINDOW);
    }
    for (i = 0; i < 64; i++) {
        r = 0;
        for (b = 0; b < 6; b++) r |= ((i >> b) & 1) << (5 - b);
        fft64_rev[i] = r;
    }
    tables_ready = 1;
}

/* -------------------------------------------------------------------------
 * 960-point complex DFT, decomposed as 960 = 64 * 15.
 *
 * With n = 15*n1 + n2 and k = k1 + 64*k2,
 *     X[k1 + 64*k2] = sum_n2 W960^(n2*k1) * W15^(n2*k2) * FFT64(x[15*n1+n2])[k1]
 * so the transform is fifteen radix-2 FFTs of length 64 followed by sixty-four
 * direct DFTs of length 15. Both twiddle sets are entries of w960.
 * ------------------------------------------------------------------------- */
static void fft64(rnnoise_cpx *a)
{
    int len, i, j, half, step;
    rnnoise_cpx tmp[64];
    for (i = 0; i < 64; i++) tmp[i] = a[fft64_rev[i]];
    memcpy(a, tmp, sizeof(tmp));
    for (len = 2; len <= 64; len <<= 1) {
        half = len >> 1;
        step = WINDOW / len;            /* W_len^j == w960[j*step] */
        for (i = 0; i < 64; i += len) {
            for (j = 0; j < half; j++) {
                rnnoise_cpx w = w960[j * step];
                rnnoise_cpx u = a[i + j];
                rnnoise_cpx v = a[i + j + half];
                float vr = v.r * w.r - v.i * w.i;
                float vi = v.r * w.i + v.i * w.r;
                a[i + j].r = u.r + vr;
                a[i + j].i = u.i + vi;
                a[i + j + half].r = u.r - vr;
                a[i + j + half].i = u.i - vi;
            }
        }
    }
}

/* out[0..959] = DFT(in[0..959]). `stage` is caller-owned scratch and must not
 * alias `in`; `out` may, because the second pass reads only `stage`. */
static void dft960(const rnnoise_cpx *in, rnnoise_cpx *out, rnnoise_cpx *stage)
{
    int n1, n2, k1, k2;
    rnnoise_cpx col[64];
    for (n2 = 0; n2 < 15; n2++) {
        for (n1 = 0; n1 < 64; n1++) col[n1] = in[15 * n1 + n2];
        fft64(col);
        for (k1 = 0; k1 < 64; k1++) stage[n2 * 64 + k1] = col[k1];
    }
    for (k1 = 0; k1 < 64; k1++) {
        rnnoise_cpx t[15];
        for (n2 = 0; n2 < 15; n2++) {
            rnnoise_cpx a = stage[n2 * 64 + k1];
            rnnoise_cpx w = w960[(n2 * k1) % WINDOW];
            t[n2].r = a.r * w.r - a.i * w.i;
            t[n2].i = a.r * w.i + a.i * w.r;
        }
        for (k2 = 0; k2 < 15; k2++) {
            float sr = 0.0f, si = 0.0f;
            for (n2 = 0; n2 < 15; n2++) {
                rnnoise_cpx w = w960[(64 * n2 * k2) % WINDOW];
                sr += t[n2].r * w.r - t[n2].i * w.i;
                si += t[n2].r * w.i + t[n2].i * w.r;
            }
            out[k1 + 64 * k2].r = sr;
            out[k1 + 64 * k2].i = si;
        }
    }
}

/* 960 windowed real samples to 481 bins, scaled by 1/960. */
static void forward_transform(rnnoise_dsp_t *st, rnnoise_cpx *X, const float *x)
{
    const float scale = 1.0f / WINDOW;
    int i;
    for (i = 0; i < WINDOW; i++) {
        st->scratch[i].r = x[i];
        st->scratch[i].i = 0.0f;
    }
    dft960(st->scratch, st->scratch, st->stage);
    for (i = 0; i < FREQ; i++) {
        X[i].r = st->scratch[i].r * scale;
        X[i].i = st->scratch[i].i * scale;
    }
}

/* 481 bins back to 960 real samples, undoing the 1/960.
 *
 * Re(IDFT(a)[n]) = Re(DFT(conj(a))[n]) / N, so the same forward routine does
 * the inverse: conjugate the half spectrum, mirror it, transform, take the
 * real part. The 1/N of the inverse cancels the 1/N the forward applied. */
static void inverse_transform(rnnoise_dsp_t *st, float *out, const rnnoise_cpx *X)
{
    int i;
    for (i = 0; i < FREQ; i++) {
        st->scratch[i].r = X[i].r;
        st->scratch[i].i = -X[i].i;
    }
    for (i = FREQ; i < WINDOW; i++) {
        st->scratch[i].r = X[WINDOW - i].r;
        st->scratch[i].i = X[WINDOW - i].i;
    }
    dft960(st->scratch, st->scratch, st->stage);
    for (i = 0; i < WINDOW; i++) out[i] = st->scratch[i].r;
}

static void apply_window(float *x)
{
    int i;
    for (i = 0; i < FRAME; i++) {
        x[i] *= half_window[i];
        x[WINDOW - 1 - i] *= half_window[i];
    }
}

/* -------------------------------------------------------------------------
 * Bands
 * ------------------------------------------------------------------------- */
static void bands_from_bins(float *bandE, const float *bin)
{
    float sum[NB + 2];
    int i, j;
    memset(sum, 0, sizeof(sum));
    for (i = 0; i < NB + 1; i++) {
        int lo = eband[i];
        int size = eband[i + 1] - lo;
        for (j = 0; j < size; j++) {
            float frac = (float)j / size;
            float v = bin[lo + j];
            sum[i] += (1.0f - frac) * v;
            sum[i + 1] += frac * v;
        }
    }
    sum[1] = (sum[0] + sum[1]) * 2.0f / 3.0f;
    sum[NB] = (sum[NB] + sum[NB + 1]) * 2.0f / 3.0f;
    for (i = 0; i < NB; i++) bandE[i] = sum[i + 1];
}

static void band_energy(float *bandE, const rnnoise_cpx *X)
{
    float bin[FREQ];
    int i;
    for (i = 0; i < FREQ; i++) bin[i] = X[i].r * X[i].r + X[i].i * X[i].i;
    bands_from_bins(bandE, bin);
}

static void band_corr(float *bandE, const rnnoise_cpx *X, const rnnoise_cpx *P)
{
    float bin[FREQ];
    int i;
    for (i = 0; i < FREQ; i++) bin[i] = X[i].r * P[i].r + X[i].i * P[i].i;
    bands_from_bins(bandE, bin);
}

/* Spread 32 band gains over 481 bins. Bins above 20 kHz stay at zero. */
static void interp_band_gain(float *g, const float *bandE)
{
    int i, j;
    memset(g, 0, FREQ * sizeof(float));
    for (i = 1; i < NB; i++) {
        int lo = eband[i];
        int size = eband[i + 1] - lo;
        for (j = 0; j < size; j++) {
            float frac = (float)j / size;
            g[lo + j] = (1.0f - frac) * bandE[i - 1] + frac * bandE[i];
        }
    }
    for (j = 0; j < eband[1]; j++) g[j] = bandE[0];
    for (j = eband[NB]; j < eband[NB + 1]; j++) g[j] = bandE[NB - 1];
}

static void dct32(float *out, const float *in)
{
    int i, j;
    for (i = 0; i < NB; i++) {
        float sum = 0.0f;
        for (j = 0; j < NB; j++) sum += in[j] * dct_table[j * NB + i];
        out[i] = sum * (float)sqrt(2.0 / 22.0);
    }
}

/* -------------------------------------------------------------------------
 * Pitch
 * ------------------------------------------------------------------------- */
static float inner_prod(const float *x, const float *y, int n)
{
    float s = 0.0f;
    int i;
    for (i = 0; i < n; i++) s += x[i] * y[i];
    return s;
}

/* Order-`order` LPC from autocorrelation, stopping once 30 dB of prediction
 * gain is reached. */
static void levinson(float *lpc, const float *ac, int order)
{
    float error = ac[0];
    int i, j;
    memset(lpc, 0, order * sizeof(float));
    if (ac[0] == 0.0f) return;
    for (i = 0; i < order; i++) {
        float rr = 0.0f, r;
        for (j = 0; j < i; j++) rr += lpc[j] * ac[i - j];
        rr += ac[i + 1];
        r = -rr / error;
        lpc[i] = r;
        for (j = 0; j < (i + 1) >> 1; j++) {
            float a = lpc[j], b = lpc[i - 1 - j];
            lpc[j] = a + r * b;
            lpc[i - 1 - j] = b + r * a;
        }
        error -= r * r * error;
        if (error < 0.001f * ac[0]) break;
    }
}

/* Decimate the pitch buffer by 2 and whiten it with a short LPC filter, which
 * is what makes the correlation search pick the period rather than the
 * strongest formant. */
static void pitch_downsample(const float *x, float *lp, int len)
{
    int half = len >> 1;
    float ac[5], lpc[4], num[5], y[RNNOISE_PITCH_BUF / 2];
    float tmp = 1.0f;
    int i, k;

    lp[0] = 0.5f * (0.5f * x[1] + x[0]);
    for (i = 1; i < half; i++)
        lp[i] = 0.5f * (0.5f * (x[2 * i - 1] + x[2 * i + 1]) + x[2 * i]);

    for (k = 0; k <= 4; k++) ac[k] = inner_prod(lp + k, lp, half - k);
    ac[0] *= 1.0001f;                                  /* noise floor, -40 dB */
    for (i = 1; i <= 4; i++) ac[i] -= ac[i] * (0.008f * i) * (0.008f * i);
    levinson(lpc, ac, 4);
    for (i = 0; i < 4; i++) {
        tmp *= 0.9f;                                   /* bandwidth expansion */
        lpc[i] *= tmp;
    }
    num[0] = lpc[0] + 0.8f;
    num[1] = lpc[1] + 0.8f * lpc[0];
    num[2] = lpc[2] + 0.8f * lpc[1];
    num[3] = lpc[3] + 0.8f * lpc[2];
    num[4] = 0.8f * lpc[3];

    memcpy(y, lp, half * sizeof(float));
    for (i = 0; i < half; i++) {
        float s = y[i];
        for (k = 0; k < 5; k++)
            if (i - 1 - k >= 0) s += num[k] * y[i - 1 - k];
        lp[i] = s;
    }
}

/* The two lags with the highest normalised correlation, best first. */
static void best_two(const float *xcorr, const float *y, int len, int max_pitch,
                     int *best)
{
    float syy = 1.0f;
    float best_num[2], best_den[2];
    int i;
    for (i = 0; i < len; i++) syy += y[i] * y[i];
    best_num[0] = best_num[1] = -1.0f;
    best_den[0] = best_den[1] = 0.0f;
    best[0] = 0;
    best[1] = 1;
    for (i = 0; i < max_pitch; i++) {
        if (xcorr[i] > 0.0f) {
            /* Scaled before squaring so a long correlation cannot overflow. */
            float c = xcorr[i] * 1e-12f;
            float num = c * c;
            if (num * best_den[1] > best_num[1] * syy) {
                if (num * best_den[0] > best_num[0] * syy) {
                    best_num[1] = best_num[0];
                    best_den[1] = best_den[0];
                    best[1] = best[0];
                    best_num[0] = num;
                    best_den[0] = syy;
                    best[0] = i;
                } else {
                    best_num[1] = num;
                    best_den[1] = syy;
                    best[1] = i;
                }
            }
        }
        syy += y[i + len] * y[i + len] - y[i] * y[i];
        if (syy < 1.0f) syy = 1.0f;
    }
}

static int interp_offset(float a, float b, float c)
{
    if ((c - a) > 0.7f * (b - a)) return 1;
    if ((a - c) > 0.7f * (b - c)) return -1;
    return 0;
}

/* Coarse search at 4x decimation, refined at 2x near the two coarse peaks,
 * then interpolated to one sample. */
static int pitch_search(const float *x_lp, const float *y, int len, int max_pitch)
{
    float x4[RNNOISE_PITCH_FRAME / 4];
    float y4[(RNNOISE_PITCH_FRAME + RNNOISE_PITCH_MAX) / 4];
    float xcorr[RNNOISE_PITCH_MAX / 2];
    int best[2];
    int lag = len + max_pitch;
    int i, j, off;

    for (j = 0; j < len >> 2; j++) x4[j] = x_lp[2 * j];
    for (j = 0; j < lag >> 2; j++) y4[j] = y[2 * j];
    for (i = 0; i < max_pitch >> 2; i++)
        xcorr[i] = inner_prod(x4, y4 + i, len >> 2);
    best_two(xcorr, y4, len >> 2, max_pitch >> 2, best);

    for (i = 0; i < max_pitch >> 1; i++) {
        float sum;
        xcorr[i] = 0.0f;
        if (abs(i - 2 * best[0]) > 2 && abs(i - 2 * best[1]) > 2) continue;
        sum = inner_prod(x_lp, y + i, len >> 1);
        xcorr[i] = sum > -1.0f ? sum : -1.0f;
    }
    best_two(xcorr, y, len >> 1, max_pitch >> 1, best);

    if (best[0] > 0 && best[0] < (max_pitch >> 1) - 1)
        off = interp_offset(xcorr[best[0] - 1], xcorr[best[0]], xcorr[best[0] + 1]);
    else
        off = 0;
    return 2 * best[0] - off;
}

static float pitch_gain(float xy, float xx, float yy)
{
    return xy / (float)sqrt(1.0f + xx * yy);
}

/* Reject octave errors: if the correlation at T/k is nearly as strong, the
 * true period is the shorter one. */
static float remove_doubling(const float *buf, int *T0_, int prev_period,
                             float prev_gain)
{
    const int maxperiod = RNNOISE_PITCH_MAX / 2;
    const int minperiod = RNNOISE_PITCH_MIN / 2;
    const int N = RNNOISE_PITCH_FRAME / 2;
    float yy_lookup[RNNOISE_PITCH_MAX / 2 + 1];
    const float *x = buf + maxperiod;
    float xx, xy, yy, best_xy, best_yy, g, g0, pg, xcorr[3];
    int T, T0, k, i, offset;

    T0 = *T0_ / 2;
    prev_period /= 2;
    if (T0 >= maxperiod) T0 = maxperiod - 1;
    T = T0;

    xx = inner_prod(x, x, N);
    xy = inner_prod(x, x - T0, N);
    yy_lookup[0] = xx;
    yy = xx;
    for (i = 1; i <= maxperiod; i++) {
        yy = yy + x[-i] * x[-i] - x[N - i] * x[N - i];
        yy_lookup[i] = yy > 0.0f ? yy : 0.0f;
    }
    yy = yy_lookup[T0];
    best_xy = xy;
    best_yy = yy;
    g = g0 = pitch_gain(xy, xx, yy);

    for (k = 2; k <= 15; k++) {
        int T1, T1b;
        float g1, cont, thresh, xy2;
        T1 = (2 * T0 + k) / (2 * k);
        if (T1 < minperiod) break;
        if (k == 2)
            T1b = (T1 + T0 > maxperiod) ? T0 : T0 + T1;
        else
            T1b = (2 * second_check[k] * T0 + k) / (2 * k);
        xy = inner_prod(x, x - T1, N);
        xy2 = inner_prod(x, x - T1b, N);
        xy = 0.5f * (xy + xy2);
        yy = 0.5f * (yy_lookup[T1] + yy_lookup[T1b]);
        g1 = pitch_gain(xy, xx, yy);
        if (abs(T1 - prev_period) <= 1) cont = prev_gain;
        else if (abs(T1 - prev_period) <= 2 && 5 * k * k < T0) cont = 0.5f * prev_gain;
        else cont = 0.0f;
        /* Short periods are biased against: short-term correlation alone can
         * clear a low threshold and it is not pitch. */
        if (T1 < 3 * minperiod) thresh = 0.4f > (0.85f * g0 - cont) ? 0.4f : 0.85f * g0 - cont;
        else if (T1 < 2 * minperiod) thresh = 0.5f > (0.9f * g0 - cont) ? 0.5f : 0.9f * g0 - cont;
        else thresh = 0.3f > (0.7f * g0 - cont) ? 0.3f : 0.7f * g0 - cont;
        if (g1 > thresh) {
            best_xy = xy;
            best_yy = yy;
            T = T1;
            g = g1;
        }
    }
    if (best_xy < 0.0f) best_xy = 0.0f;
    pg = (best_yy <= best_xy) ? 1.0f : best_xy / (best_yy + 1.0f);
    for (k = 0; k < 3; k++) xcorr[k] = inner_prod(x, x - (T + k - 1), N);
    offset = interp_offset(xcorr[0], xcorr[1], xcorr[2]);
    if (pg > g) pg = g;
    *T0_ = 2 * T + offset;
    if (*T0_ < RNNOISE_PITCH_MIN) *T0_ = RNNOISE_PITCH_MIN;
    return pg;
}

/* -------------------------------------------------------------------------
 * Public entry points
 * ------------------------------------------------------------------------- */
void rnnoise_dsp_init(rnnoise_dsp_t *st)
{
    build_tables();
    memset(st, 0, sizeof(*st));
}

/* Second-order high-pass at about 48 Hz, transposed direct form II. */
static void highpass(float *y, float mem[2], const float *x, int n)
{
    static const float a[2] = {-1.99599f, 0.99600f};
    static const float b[2] = {-2.0f, 1.0f};
    int i;
    for (i = 0; i < n; i++) {
        float xi = x[i];
        float yi = xi + mem[0];
        mem[0] = mem[1] + (b[0] * (double)xi - a[0] * (double)yi);
        mem[1] = (b[1] * (double)xi - a[1] * (double)yi);
        y[i] = yi;
    }
}

int rnnoise_dsp_analyse(rnnoise_dsp_t *st, const float *frame, float *features)
{
    float hp[FRAME];
    float x[WINDOW];
    float lp[RNNOISE_PITCH_BUF / 2];
    float Ly[NB];
    float log_max = -2.0f, follow = -2.0f, energy = 0.0f;
    int period, i;

    highpass(hp, st->hp_mem, frame, FRAME);

    memcpy(x, st->analysis_mem, FRAME * sizeof(float));
    memcpy(x + FRAME, hp, FRAME * sizeof(float));
    memcpy(st->analysis_mem, hp, FRAME * sizeof(float));
    apply_window(x);
    forward_transform(st, st->cur_X, x);
    band_energy(st->cur_Ex, st->cur_X);

    memmove(st->pitch_buf, st->pitch_buf + FRAME,
            (RNNOISE_PITCH_BUF - FRAME) * sizeof(float));
    memcpy(st->pitch_buf + RNNOISE_PITCH_BUF - FRAME, hp, FRAME * sizeof(float));
    pitch_downsample(st->pitch_buf, lp, RNNOISE_PITCH_BUF);
    period = pitch_search(lp + (RNNOISE_PITCH_MAX >> 1), lp, RNNOISE_PITCH_FRAME,
                          RNNOISE_PITCH_MAX - 3 * RNNOISE_PITCH_MIN);
    period = RNNOISE_PITCH_MAX - period;
    st->last_gain = remove_doubling(lp, &period, st->last_period, st->last_gain);
    st->last_period = period;

    memcpy(x, st->pitch_buf + RNNOISE_PITCH_BUF - WINDOW - period,
           WINDOW * sizeof(float));
    apply_window(x);
    forward_transform(st, st->cur_P, x);
    band_energy(st->cur_Ep, st->cur_P);
    band_corr(st->cur_Exp, st->cur_X, st->cur_P);
    for (i = 0; i < NB; i++)
        st->cur_Exp[i] /= (float)sqrt(0.001f + st->cur_Ex[i] * st->cur_Ep[i]);

    dct32(features + NB, st->cur_Exp);
    features[2 * NB] = 0.01f * (period - 300);

    for (i = 0; i < NB; i++) {
        float v = (float)log10(1e-2f + st->cur_Ex[i]);
        /* Floor each band so it sits at most 70 dB under the loudest one and
         * falls at most 15 dB from its neighbour. */
        if (v < follow - 1.5f) v = follow - 1.5f;
        if (v < log_max - 7.0f) v = log_max - 7.0f;
        if (v > log_max) log_max = v;
        follow = (follow - 1.5f > v) ? follow - 1.5f : v;
        Ly[i] = v;
        energy += st->cur_Ex[i];
    }

    if (energy < RNNOISE_SILENCE_ENERGY) {
        memset(features, 0, NFEAT * sizeof(float));
        return 1;
    }
    dct32(features, Ly);
    features[0] -= 12.0f;
    features[1] -= 4.0f;
    return 0;
}

void rnnoise_dsp_apply_gains(rnnoise_dsp_t *st, const float *gains)
{
    float g[NB], r[NB], norm[NB], newE[NB];
    float rf[FREQ], normf[FREQ], gf[FREQ];
    int i;

    /* Comb filter: mix the pitch-delayed spectrum back in wherever the band
     * correlation says the content is periodic, then renormalise so this
     * changes the spectral shape and not the level. */
    for (i = 0; i < NB; i++) {
        float e = st->held_Exp[i];
        float gi = gains[i];
        float v;
        if (e > gi) {
            v = 1.0f;
        } else {
            v = e * e * (1.0f - gi * gi) / (0.001f + gi * gi * (1.0f - e * e));
            if (v < 0.0f) v = 0.0f;
            if (v > 1.0f) v = 1.0f;
        }
        r[i] = (float)sqrt(v) * (float)sqrt(st->held_Ex[i] / (1e-8f + st->held_Ep[i]));
    }
    interp_band_gain(rf, r);
    for (i = 0; i < FREQ; i++) {
        st->held_X[i].r += rf[i] * st->held_P[i].r;
        st->held_X[i].i += rf[i] * st->held_P[i].i;
    }
    band_energy(newE, st->held_X);
    for (i = 0; i < NB; i++)
        norm[i] = (float)sqrt(st->held_Ex[i] / (1e-8f + newE[i]));
    interp_band_gain(normf, norm);
    for (i = 0; i < FREQ; i++) {
        st->held_X[i].r *= normf[i];
        st->held_X[i].i *= normf[i];
    }

    /* Floor each gain at 0.6 of the previous frame's, an RT60 of about 135 ms,
     * so suppression cannot chatter. What is stored for next time is
     * compensated for the energy change across the frame, or a rising
     * transient leaks noise through the floor. */
    for (i = 0; i < NB; i++) {
        float floor_g = 0.6f * st->last_band_gain[i];
        float v;
        g[i] = gains[i] > floor_g ? gains[i] : floor_g;
        v = g[i] * (st->held_Ex[i] + 1e-3f) / (st->cur_Ex[i] + 1e-3f);
        st->last_band_gain[i] = v < 1.0f ? v : 1.0f;
    }
    interp_band_gain(gf, g);
    for (i = 0; i < FREQ; i++) {
        st->held_X[i].r *= gf[i];
        st->held_X[i].i *= gf[i];
    }
}

void rnnoise_dsp_synthesise(rnnoise_dsp_t *st, float *out)
{
    float x[WINDOW];
    int i;
    inverse_transform(st, x, st->held_X);
    apply_window(x);
    for (i = 0; i < FRAME; i++) out[i] = x[i] + st->synthesis_mem[i];
    memcpy(st->synthesis_mem, x + FRAME, FRAME * sizeof(float));
    /* The frame just analysed becomes the one the next hop's gains act on. */
    memcpy(st->held_X, st->cur_X, sizeof(st->cur_X));
    memcpy(st->held_P, st->cur_P, sizeof(st->cur_P));
    memcpy(st->held_Ex, st->cur_Ex, sizeof(st->cur_Ex));
    memcpy(st->held_Ep, st->cur_Ep, sizeof(st->cur_Ep));
    memcpy(st->held_Exp, st->cur_Exp, sizeof(st->cur_Exp));
}
