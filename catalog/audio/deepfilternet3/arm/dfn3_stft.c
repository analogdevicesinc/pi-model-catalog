/*
 * DeepFilterNet3 STFT: libdf's 960-point analysis and synthesis frame.
 *
 * 960 = 4 * 4 * 4 * 3 * 5 is not a power of two, so the transform is a
 * mixed-radix decimation-in-time FFT: the frame is split recursively by the
 * radices in dfn3_fft_factors and each level is joined by a radix-p butterfly
 * that reads its twiddles from the generated cos / sin tables. The cost is
 * n_fft * (4 + 4 + 4 + 3 + 5) complex multiply-adds per transform, two
 * transforms per hop.
 *
 * A real frame goes in as a complex one with zero imaginary parts; the
 * inverse builds the Hermitian spectrum from the DFN3_BINS bins it is given.
 * Single precision throughout, like libdf's realfft.
 */

#include "pre_post.h"

/* (radix, remaining length) pairs, outermost first, in the order the
 * recursion consumes them. Their radices multiply to DFN3_N_FFT. */
static const int dfn3_fft_factors[] = {
    4, 240,
    4, 60,
    4, 15,
    3, 5,
    5, 1,
};
#define DFN3_FFT_RADIX_MAX 5

/* Join p sub-transforms of length m into one of length p * m. `sign` is -1
 * for the forward transform (twiddle e^{-i theta}) and +1 for the inverse. */
static void dfn3_fft_butterfly(dfn3_cpx_t *out, int fstride, int m, int p, float sign)
{
    dfn3_cpx_t scratch[DFN3_FFT_RADIX_MAX];

    for (int u = 0; u < m; u++) {
        for (int q = 0, k = u; q < p; q++, k += m) {
            scratch[q] = out[k];
        }
        for (int q1 = 0, k = u; q1 < p; q1++, k += m) {
            int tw = 0;
            dfn3_cpx_t acc = scratch[0];
            for (int q = 1; q < p; q++) {
                tw += fstride * k;
                if (tw >= DFN3_N_FFT) {
                    tw -= DFN3_N_FFT;
                }
                const float c = dfn3_twiddle_cos[tw];
                const float s = sign * dfn3_twiddle_sin[tw];
                acc.re += scratch[q].re * c - scratch[q].im * s;
                acc.im += scratch[q].re * s + scratch[q].im * c;
            }
            out[k] = acc;
        }
    }
}

/* Out of place: out[0 .. p * m) is the DFT of in[0], in[fstride],
 * in[2 * fstride], ... */
static void dfn3_fft_work(dfn3_cpx_t *out, const dfn3_cpx_t *in, int fstride,
                          const int *factors, float sign)
{
    const int p = factors[0];
    const int m = factors[1];
    dfn3_cpx_t *const begin = out;
    dfn3_cpx_t *const end = out + p * m;

    if (m == 1) {
        do {
            *out = *in;
            in += fstride;
        } while (++out != end);
    } else {
        do {
            dfn3_fft_work(out, in, fstride * p, factors + 2, sign);
            in += fstride;
        } while ((out += m) != end);
    }
    dfn3_fft_butterfly(begin, fstride, m, p, sign);
}

void dfn3_stft_analysis(dfn3_ctx_t *ctx, const float *frame,
                        float *real, float *imag)
{
    for (int n = 0; n < DFN3_N_FFT; n++) {
        ctx->fft_in[n].re = frame[n] * dfn3_window[n];
        ctx->fft_in[n].im = 0.0f;
    }
    dfn3_fft_work(ctx->fft_out, ctx->fft_in, 1, dfn3_fft_factors, -1.0f);
    for (int k = 0; k < DFN3_BINS; k++) {
        real[k] = ctx->fft_out[k].re * DFN3_STFT_NORM;
        imag[k] = ctx->fft_out[k].im * DFN3_STFT_NORM;
    }
}

void dfn3_stft_synthesis(dfn3_ctx_t *ctx, const float *real,
                         const float *imag, float *frame)
{
    const int nyquist = DFN3_N_FFT / 2;

    ctx->fft_in[0].re = real[0];
    ctx->fft_in[0].im = 0.0f;
    ctx->fft_in[nyquist].re = real[nyquist];
    ctx->fft_in[nyquist].im = 0.0f;
    for (int k = 1; k < nyquist; k++) {
        ctx->fft_in[k].re = real[k];
        ctx->fft_in[k].im = imag[k];
        ctx->fft_in[DFN3_N_FFT - k].re = real[k];
        ctx->fft_in[DFN3_N_FFT - k].im = -imag[k];
    }
    dfn3_fft_work(ctx->fft_out, ctx->fft_in, 1, dfn3_fft_factors, 1.0f);
    for (int n = 0; n < DFN3_N_FFT; n++) {
        frame[n] = ctx->fft_out[n].re * dfn3_window[n];
    }
}
