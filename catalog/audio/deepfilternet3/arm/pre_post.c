/*
 * DeepFilterNet3 DSP implementation.
 *
 * Maps 1:1 onto the three DSP stages:
 *
 *   pre_step  -- STFT analysis  + ERB feature bank + unit-norm
 *   (NN)      -- executed in app.c via ExecuTorch
 *   post_step -- ERB mask apply + deep-filter conv + iSTFT + OLA
 *
 * The STFT and iSTFT are libdf's (dfn3_stft.c), the ERB matmul is the shared
 * audio DSP C code, and the feature normalisation is libdf's erb_norm and
 * unit_norm, so for the same input this file computes the features and the
 * output the Python path computes, to float rounding.
 */

#include "pre_post.h"

#include <math.h>
#include <string.h>

#include "audio_erb.h"

/* Matches df.utils.get_norm_alpha(False) for sr=48000, frame=10 ms. */
#define DFN3_NORM_ALPHA 0.99f

/* Smallest divisor unit-norm will use. See dfn3_feat_normalise. */
#define DFN3_UNIT_NORM_FLOOR 1e-12f

/* Where the two normalisation EMAs start, from libdf's MEAN_NORM_INIT and
 * UNIT_NORM_INIT. Each is the two ends of a ramp across the bands or bins;
 * dfn3_init fills the ramp. */
#define DFN3_MEAN_NORM_INIT_LO (-60.0f)
#define DFN3_MEAN_NORM_INIT_HI (-90.0f)
#define DFN3_UNIT_NORM_INIT_LO 0.001f
#define DFN3_UNIT_NORM_INIT_HI 0.0001f

/* The decibel span the ERB feature is expressed in. libdf divides the
 * mean-removed log-power by 40 so a band sitting 40 dB above its own running
 * mean arrives at the encoder as 1.0. The network was trained on that scale,
 * so a feature handed over 40 times too large saturates the first convolution. */
#define DFN3_ERB_NORM_DIV 40.0f

/* Feature normalisation mirrors libdf::erb_norm / unit_norm. Each band
 * maintains an EMA of its log-power; the feature value is log-power
 * minus EMA, in units of DFN3_ERB_NORM_DIV decibels. Unit-norm on the
 * complex DF bins divides by an EMA of the per-bin magnitude so quiet bins
 * don't get saturated. */
static void dfn3_feat_normalise(dfn3_ctx_t *ctx,
                                const float *erb_power,
                                const float *spec_real_pruned,
                                const float *spec_imag_pruned)
{
    const float alpha = DFN3_NORM_ALPHA;

    for (int b = 0; b < DFN3_NB_ERB; b++) {
        float log_p = 10.0f * log10f(erb_power[b] + 1e-10f);
        ctx->erb_ema[b] = alpha * ctx->erb_ema[b] + (1.0f - alpha) * log_p;
        ctx->feat_erb[b] = (log_p - ctx->erb_ema[b]) / DFN3_ERB_NORM_DIV;
    }

    for (int k = 0; k < DFN3_NB_DF; k++) {
        float re = spec_real_pruned[k];
        float im = spec_imag_pruned[k];
        float mag = sqrtf(re * re + im * im);
        ctx->spec_ema[k] = alpha * ctx->spec_ema[k] + (1.0f - alpha) * mag;
        /* libdf divides by the square root of the magnitude EMA, not by the
         * EMA. The two agree only where the EMA happens to sit at 1.0; a bin
         * running at 0.01 comes out ten times too small without the root, and
         * one running at 100 ten times too large. */
        float denom = sqrtf(ctx->spec_ema[k]);
        if (denom < DFN3_UNIT_NORM_FLOOR) {
            /* Not a tuning constant: the EMA has to fall below 1e-24 to reach
             * here, which needs an unbroken silent stream long enough to decay
             * the initial state into the denormals. libdf divides regardless
             * and yields an inf; on device an inf reaches the GRU state and
             * never leaves it. */
            denom = DFN3_UNIT_NORM_FLOOR;
        }
        ctx->feat_spec_real[k] = re / denom;
        ctx->feat_spec_imag[k] = im / denom;
    }
}

void dfn3_init(dfn3_ctx_t *ctx)
{
    memset(ctx->analysis_mem, 0, sizeof(ctx->analysis_mem));
    memset(ctx->synthesis_mem, 0, sizeof(ctx->synthesis_mem));
    memset(ctx->df_history_real, 0, sizeof(ctx->df_history_real));
    memset(ctx->df_history_imag, 0, sizeof(ctx->df_history_imag));
    memset(ctx->spec_real, 0, sizeof(ctx->spec_real));
    memset(ctx->spec_imag, 0, sizeof(ctx->spec_imag));
    memset(ctx->m_erb, 0, sizeof(ctx->m_erb));
    memset(ctx->df_out_real, 0, sizeof(ctx->df_out_real));
    memset(ctx->df_out_imag, 0, sizeof(ctx->df_out_imag));
    memset(ctx->feat_erb, 0, sizeof(ctx->feat_erb));
    memset(ctx->feat_spec_real, 0, sizeof(ctx->feat_spec_real));
    memset(ctx->feat_spec_imag, 0, sizeof(ctx->feat_spec_imag));

    /* Both normalisation EMAs start on a ramp, not at zero. libdf's
     * DFState::init_norm_states seeds the mean-norm state with
     * linspace(MEAN_NORM_INIT) over the ERB bands and the unit-norm state with
     * linspace(UNIT_NORM_INIT) over the DF bins, which is a plausible quiet
     * room: -60 dB at the bottom band falling to -90 dB at the top, and a
     * magnitude floor tapering the same way. Seeding them at zero instead
     * makes the first feature of every stream the raw log-power, tens of dB
     * off scale, and with alpha 0.99 that error takes hundreds of hops to
     * decay -- several seconds, which is longer than these clips. */
    for (int b = 0; b < DFN3_NB_ERB; b++) {
        ctx->erb_ema[b] = DFN3_MEAN_NORM_INIT_LO
            + (float)b * ((DFN3_MEAN_NORM_INIT_HI - DFN3_MEAN_NORM_INIT_LO)
                          / (float)(DFN3_NB_ERB - 1));
    }
    for (int k = 0; k < DFN3_NB_DF; k++) {
        ctx->spec_ema[k] = DFN3_UNIT_NORM_INIT_LO
            + (float)k * ((DFN3_UNIT_NORM_INIT_HI - DFN3_UNIT_NORM_INIT_LO)
                          / (float)(DFN3_NB_DF - 1));
    }
}

/* Age both delay lines by one frame and leave their newest slot free.
 *
 * The full-spectrum line feeds the ERB mask, which lands on the frame the
 * network's output describes; the DF line feeds the five taps, which straddle
 * that frame. Both are shifted here, once per analysed frame, so the two can
 * never drift apart. Five and three rows deep, so a shift beats a modulo
 * index. */
static void dfn3_history_advance(dfn3_ctx_t *ctx)
{
    for (int t = DFN3_SPEC_DELAY - 1; t > 0; t--) {
        memcpy(&ctx->spec_real[t * DFN3_BINS],
               &ctx->spec_real[(t - 1) * DFN3_BINS],
               sizeof(float) * DFN3_BINS);
        memcpy(&ctx->spec_imag[t * DFN3_BINS],
               &ctx->spec_imag[(t - 1) * DFN3_BINS],
               sizeof(float) * DFN3_BINS);
    }
    for (int t = DFN3_DF_ORDER - 1; t > 0; t--) {
        memcpy(&ctx->df_history_real[t * DFN3_NB_DF],
               &ctx->df_history_real[(t - 1) * DFN3_NB_DF],
               sizeof(float) * DFN3_NB_DF);
        memcpy(&ctx->df_history_imag[t * DFN3_NB_DF],
               &ctx->df_history_imag[(t - 1) * DFN3_NB_DF],
               sizeof(float) * DFN3_NB_DF);
    }
}

void dfn3_pre_step(dfn3_ctx_t *ctx, const float *audio_in_hop)
{
    dfn3_history_advance(ctx);

    /* The frame is the previous hop followed by this one, libdf's
     * analysis_mem and input; the first frame's first half is zeros. */
    static float frame[DFN3_N_FFT];
    memcpy(frame, ctx->analysis_mem, sizeof(ctx->analysis_mem));
    memcpy(&frame[DFN3_N_FFT - DFN3_HOP], audio_in_hop, sizeof(float) * DFN3_HOP);
    memcpy(ctx->analysis_mem, &frame[DFN3_HOP], sizeof(ctx->analysis_mem));

    /* Row 0 of both lines is this frame. */
    dfn3_stft_analysis(ctx, frame, ctx->spec_real, ctx->spec_imag);
    memcpy(ctx->df_history_real, ctx->spec_real, sizeof(float) * DFN3_NB_DF);
    memcpy(ctx->df_history_imag, ctx->spec_imag, sizeof(float) * DFN3_NB_DF);

    /* ERB power: matmul the ERB matrix into the per-bin power spectrum. */
    static float power[DFN3_BINS];
    for (int k = 0; k < DFN3_BINS; k++) {
        power[k] = ctx->spec_real[k] * ctx->spec_real[k]
                 + ctx->spec_imag[k] * ctx->spec_imag[k];
    }
    float erb_power[DFN3_NB_ERB];
    audio_erb_apply_power(power, dfn3_erb_weights,
                          DFN3_BINS, DFN3_NB_ERB, erb_power);

    dfn3_feat_normalise(ctx, erb_power, ctx->spec_real, ctx->spec_imag);
}

/* Spread the ERB gain back across the FFT bins: each bin takes the gain of
 * the band it belongs to, the band whose row of the bank holds its one
 * non-zero weight. That is the model's ErbMask, whose inverse bank is the
 * 0 / 1 transpose of the same partition. */
static void dfn3_apply_erb_mask(const dfn3_ctx_t *ctx, float *spec_real, float *spec_imag)
{
    for (int k = 0; k < DFN3_BINS; k++) {
        /* Find the ERB band whose weights contribute most to bin k. */
        float best_w = 0.0f;
        int best_b = 0;
        for (int b = 0; b < DFN3_NB_ERB; b++) {
            float w = dfn3_erb_weights[b * DFN3_BINS + k];
            if (w > best_w) {
                best_w = w;
                best_b = b;
            }
        }
        float g = ctx->m_erb[best_b];
        spec_real[k] *= g;
        spec_imag[k] *= g;
    }
}

/* The 5-tap complex FIR across time, over the first nb_df bins.
 *
 * Coefficient i multiplies frame n - 4 + i, so coefficient 0 takes the oldest
 * of the five frames and coefficient 4 the newest. The history is stored
 * newest first, hence the reversed index. Getting this backwards runs the
 * filter time-reversed and off by four hops, which passes every shape check
 * and every byte-exactness check and only shows up in the audio.
 *
 * The taps read the analysed spectrum, not the ERB-masked one. libdf filters
 * `rolling_spec_buf_x`, which the mask never touches, and overwrites the first
 * nb_df bins of the masked frame with the result; the mask's contribution to
 * this band is the ERB decoder's, delivered through the network to the DF
 * decoder, not a gain applied twice. */
static void dfn3_deep_filter(const dfn3_ctx_t *ctx, float *spec_real, float *spec_imag)
{
    for (int k = 0; k < DFN3_NB_DF; k++) {
        float acc_r = 0.0f;
        float acc_i = 0.0f;
        for (int i = 0; i < DFN3_DF_ORDER; i++) {
            int t = DFN3_DF_ORDER - 1 - i;   /* frame n - 4 + i */
            float hr = ctx->df_out_real[i * DFN3_NB_DF + k];
            float hi = ctx->df_out_imag[i * DFN3_NB_DF + k];
            float xr = ctx->df_history_real[t * DFN3_NB_DF + k];
            float xi = ctx->df_history_imag[t * DFN3_NB_DF + k];
            acc_r += hr * xr - hi * xi;
            acc_i += hr * xi + hi * xr;
        }
        spec_real[k] = acc_r;
        spec_imag[k] = acc_i;
    }
}

void dfn3_post_step(dfn3_ctx_t *ctx, float *audio_out_hop)
{
    /* The frame the network's current output was computed for, DFN3_LOOKAHEAD
     * hops behind the newest one analysed. */
    const float *src_real = &ctx->spec_real[DFN3_LOOKAHEAD * DFN3_BINS];
    const float *src_imag = &ctx->spec_imag[DFN3_LOOKAHEAD * DFN3_BINS];

    float spec_real[DFN3_BINS];
    float spec_imag[DFN3_BINS];
    memcpy(spec_real, src_real, sizeof(spec_real));
    memcpy(spec_imag, src_imag, sizeof(spec_imag));

    dfn3_apply_erb_mask(ctx, spec_real, spec_imag);
    dfn3_deep_filter(ctx, spec_real, spec_imag);

    static float time_frame[DFN3_N_FFT];
    dfn3_stft_synthesis(ctx, spec_real, spec_imag, time_frame);

    /* Overlap-add: this hop is the frame's first half plus the previous
     * frame's second half, which the next hop then replaces. */
    for (int n = 0; n < DFN3_HOP; n++) {
        audio_out_hop[n] = time_frame[n] + ctx->synthesis_mem[n];
    }
    memcpy(ctx->synthesis_mem, &time_frame[DFN3_HOP], sizeof(ctx->synthesis_mem));
}
