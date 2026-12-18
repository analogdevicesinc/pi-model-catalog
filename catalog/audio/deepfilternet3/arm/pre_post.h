/*
 * DeepFilterNet3 DSP glue: streaming STFT analysis, ERB feature prep,
 * ERB mask application, 5-tap complex deep-filter convolution, iSTFT
 * synthesis with overlap-add, on the grid DeepFilterNet3 was trained on.
 *
 * Shape contract with the network running in ExecuTorch. The program takes ONE
 * flat input tensor and returns ONE flat output tensor, each a concatenation of
 * named slices; the offsets and lengths are the DFN3_IFM_* and DFN3_OFM_*
 * constants below.
 *
 *   IFM  feat_erb[32] | feat_spec[192] | h_enc[256] | h_erb[512] | h_df[512]
 *        | c_erb[64] | c_spec[1152]                              = 2720 floats
 *   OFM  m_erb[32] | df_coefs[960] | lsnr[1] | h_enc[256] | h_erb[512]
 *        | h_df[512] | c_erb[64] | c_spec[1152]                  = 3489 floats
 *
 *   feat_erb   ERB log-power of this hop, unit-normalised
 *   feat_spec  first 96 FFT bins of this hop, the 96 real parts then the 96
 *              imaginary parts, unit-normalised
 *   m_erb      ERB-band gain in [0, 1]
 *   df_coefs   deep-filter coefficients, bin-major: for bin k and tap o the
 *              real part sits at k * 10 + 2 o and the imaginary part at
 *              k * 10 + 2 o + 1; tap 0 multiplies the oldest of the five frames
 *   lsnr       local SNR as the network's sigmoid output; dB = 50 * lsnr - 15
 *   h_*, c_*   the network's memory of the previous hops: three GRU hidden
 *              states and the feature history of the convolutions whose kernel
 *              spans more than one hop. Every state slice of the OFM is the
 *              next hop's value of the IFM slice of the same name, and the five
 *              sit contiguously and in the same order on both sides, so the
 *              loop copies DFN3_STATE_LEN floats from the OFM into the IFM
 *              between hops. A loop that leaves them zero runs the network with
 *              no memory of the previous hop, which is a much worse denoiser.
 *
 * Packing gains. The int8 program carries one quantisation scale per tensor, so
 * the bounded slices travel multiplied by a fixed gain that the program removes
 * on the way in and applies on the way out (DFN3_GAIN_*). The host multiplies
 * the features by their gain before packing and divides the outputs by theirs
 * after unpacking; the state slices are copied as they are. In the fp32
 * program the gains are exact and change nothing.
 *
 * The analysis is libdf's: a 960-point Vorbis-windowed frame every 480
 * samples, transformed by a mixed-radix FFT (dfn3_stft.c) and scaled by
 * 2 * hop / n_fft^2; the synthesis is the unscaled inverse transform, the same
 * window and a 50 % overlap-add. Window, twiddles and the ERB bank are
 * generated tables (dfn3_stft_tables.c, dfn3_erb_weights.c).
 */
#ifndef DFN3_PRE_POST_H
#define DFN3_PRE_POST_H

#include <stddef.h>
#include <stdint.h>

/* Compile-time config: the model's own (weights/dfn3/DeepFilterNet3/config.ini).
 * n_fft = 960 (20 ms at 48 kHz), hop = 480 samples (10 ms). */
#define DFN3_SR        48000
#define DFN3_N_FFT     960
#define DFN3_HOP       480
#define DFN3_BINS      (DFN3_N_FFT / 2 + 1)   /* 481 */
/* libdf's analysis scale, 2 * hop / n_fft^2 = 1 / 960. With the window's
 * w[n]^2 + w[n + hop]^2 = 1, an unscaled inverse transform and the same window
 * on synthesis reconstruct the input exactly. */
#define DFN3_STFT_NORM (2.0f * (float)DFN3_HOP / ((float)DFN3_N_FFT * (float)DFN3_N_FFT))
#define DFN3_NB_ERB    32
#define DFN3_NB_DF     96
#define DFN3_DF_ORDER  5

/* THE NETWORK LOOKS AHEAD, AND THE PIPELINE HAS TO LET IT.
 *
 * DFN3 was trained with conv_lookahead = 2 and df_lookahead = 2 (both in the
 * shipped weights/dfn3/DeepFilterNet3/config.ini). In the whole-utterance
 * model that is a negative time pad in front of the encoder: the features it
 * reads at output step t are the features of frame t + 2. The exported core
 * carries no pad, because it takes one frame at a time, so the shift has to
 * live out here.
 *
 * What that means for this file: the mask and the filter coefficients that
 * come back from a network call fed frame n belong to frame n - 2. The
 * spectrum is held that long and the network's output is applied to the frame
 * it was computed for. Applying it to frame n instead is not a small error --
 * a mask is only as good as the frame it lands on, and two hops is 20 ms,
 * longer than a plosive.
 *
 * The five deep-filter taps span [t - 2 .. t + 2] around that same output
 * frame t = n - 2, so they read frames n - 4 .. n: coefficient 0 multiplies
 * the oldest, coefficient 4 the newest. That is libdf's
 * MultiFrameModule.pad = (df_order - 1 - lookahead, lookahead) followed by an
 * unfold, and it is why the taps are not simply "the last five frames".
 */
#define DFN3_CONV_LOOKAHEAD 2
#define DFN3_DF_LOOKAHEAD   2
/* The pipeline holds the spectrum for the larger of the two. */
#define DFN3_LOOKAHEAD      DFN3_CONV_LOOKAHEAD
/* Frames of full spectrum the delay line has to keep: the newest plus the
 * lookahead the output frame sits behind it. */
#define DFN3_SPEC_DELAY     (DFN3_LOOKAHEAD + 1)

/* The delay this pipeline imposes on the audio, in samples at DFN3_SR, and
 * the only delay that is the model's rather than the implementation's.
 *
 *   n_fft - hop      the analysis frame ends at the newest sample in, and the
 *                    hop out starts at that frame's oldest sample.
 *   lookahead * hop  the network's output describes a frame two hops back, so
 *                    the pipeline emits that frame and not the newest one.
 *
 * 480 + 960 = 1440 samples, 30 ms at 48 kHz. Output sample n + 1440 is the
 * enhanced input sample n. Anything that aligns the output with the input has
 * to read it from here, because a value that says 480 slides the two signals
 * two hops apart. */
#define DFN3_ALGO_DELAY  (DFN3_N_FFT - DFN3_HOP + DFN3_LOOKAHEAD * DFN3_HOP)

/* The packed program boundary. Element offsets into the flat input and output
 * tensors, in the order the program's forward takes and returns its slices. */
#define DFN3_HIDDEN         256
#define DFN3_ERB_HISTORY    2    /* hops of feat_erb the network carries  */
#define DFN3_SPEC_HISTORY   6    /* hops of feat_spec the network carries */

#define DFN3_IFM_FEAT_ERB   0
#define DFN3_IFM_FEAT_SPEC  (DFN3_IFM_FEAT_ERB + DFN3_NB_ERB)
#define DFN3_IFM_H_ENC      (DFN3_IFM_FEAT_SPEC + 2 * DFN3_NB_DF)
#define DFN3_IFM_H_ERB      (DFN3_IFM_H_ENC + DFN3_HIDDEN)
#define DFN3_IFM_H_DF       (DFN3_IFM_H_ERB + 2 * DFN3_HIDDEN)
#define DFN3_IFM_C_ERB      (DFN3_IFM_H_DF + 2 * DFN3_HIDDEN)
#define DFN3_IFM_C_SPEC     (DFN3_IFM_C_ERB + DFN3_ERB_HISTORY * DFN3_NB_ERB)
#define DFN3_IFM_LEN        (DFN3_IFM_C_SPEC + 2 * DFN3_SPEC_HISTORY * DFN3_NB_DF)

#define DFN3_OFM_M_ERB      0
#define DFN3_OFM_DF_COEFS   (DFN3_OFM_M_ERB + DFN3_NB_ERB)
#define DFN3_OFM_LSNR       (DFN3_OFM_DF_COEFS + DFN3_NB_DF * 2 * DFN3_DF_ORDER)
#define DFN3_OFM_H_ENC      (DFN3_OFM_LSNR + 1)
#define DFN3_OFM_H_ERB      (DFN3_OFM_H_ENC + DFN3_HIDDEN)
#define DFN3_OFM_H_DF       (DFN3_OFM_H_ERB + 2 * DFN3_HIDDEN)
#define DFN3_OFM_C_ERB      (DFN3_OFM_H_DF + 2 * DFN3_HIDDEN)
#define DFN3_OFM_C_SPEC     (DFN3_OFM_C_ERB + DFN3_ERB_HISTORY * DFN3_NB_ERB)
#define DFN3_OFM_LEN        (DFN3_OFM_C_SPEC + 2 * DFN3_SPEC_HISTORY * DFN3_NB_DF)

/* The five state slices, contiguous and in the same order on both sides: IFM
 * [DFN3_IFM_H_ENC, DFN3_IFM_LEN) is OFM [DFN3_OFM_H_ENC, DFN3_OFM_LEN). */
#define DFN3_STATE_LEN      (DFN3_IFM_LEN - DFN3_IFM_H_ENC)

/* Packing gains, applied by the host to the slices it writes and reads. */
#define DFN3_GAIN_FEAT_ERB  1.0f
#define DFN3_GAIN_FEAT_SPEC 1.0f
#define DFN3_GAIN_M_ERB     2.0f
#define DFN3_GAIN_DF_COEFS  2.0f
#define DFN3_GAIN_LSNR      2.0f
/* Local SNR in dB from the program's sigmoid output. */
#define DFN3_LSNR_SCALE     50.0f
#define DFN3_LSNR_OFFSET    (-15.0f)

/* One complex value of the FFT's working buffers. */
typedef struct {
    float re;
    float im;
} dfn3_cpx_t;

typedef struct {
    /* The previous hop of input, the first half of the next analysis frame,
     * and the second half of the previous synthesis frame, still to be added
     * to the next one. Both start at zero, as libdf's do. */
    float analysis_mem[DFN3_N_FFT - DFN3_HOP];
    float synthesis_mem[DFN3_N_FFT - DFN3_HOP];

    /* FFT working buffers, one frame each. */
    dfn3_cpx_t fft_in[DFN3_N_FFT];
    dfn3_cpx_t fft_out[DFN3_N_FFT];

    /* The deep filter's five taps, first DFN3_NB_DF bins, unmasked. Index 0 is
     * the newest analysed frame and index DFN3_DF_ORDER - 1 the oldest, so
     * frame n - 4 + i, which coefficient i multiplies, sits at index
     * DFN3_DF_ORDER - 1 - i. */
    float df_history_real[DFN3_DF_ORDER * DFN3_NB_DF];
    float df_history_imag[DFN3_DF_ORDER * DFN3_NB_DF];

    /* Full complex spectra of the last DFN3_SPEC_DELAY frames, unmasked, row
     * major and index 0 the newest. Row DFN3_LOOKAHEAD is the frame the
     * network's current output describes and the one the synthesis emits. */
    float spec_real[DFN3_SPEC_DELAY * DFN3_BINS];
    float spec_imag[DFN3_SPEC_DELAY * DFN3_BINS];

    /* Output of the NN -- populated by the ExecuTorch step in app.c. */
    float m_erb[DFN3_NB_ERB];
    float df_out_real[DFN3_DF_ORDER * DFN3_NB_DF];
    float df_out_imag[DFN3_DF_ORDER * DFN3_NB_DF];

    /* Normalised features consumed by the NN. */
    float feat_erb[DFN3_NB_ERB];
    float feat_spec_real[DFN3_NB_DF];
    float feat_spec_imag[DFN3_NB_DF];

    /* Feature-normalisation EMA state (per ERB band and per DF bin). */
    float erb_ema[DFN3_NB_ERB];
    float spec_ema[DFN3_NB_DF];
} dfn3_ctx_t;

/* The ERB filter bank, shape (32, 481), row-major, one row per band: band b
 * holds 1 / width_b on its own bins, so it reads the mean power of the band,
 * and every bin belongs to exactly one band. Generated C in dfn3_erb_weights.c,
 * from the band widths libdf derives from the model's configuration. */
extern const float dfn3_erb_weights[DFN3_NB_ERB * DFN3_BINS];

/* The Vorbis analysis and synthesis window and the FFT twiddles,
 * cos / sin(2 pi k / n_fft). Generated C in dfn3_stft_tables.c. */
extern const float dfn3_window[DFN3_N_FFT];
extern const float dfn3_twiddle_cos[DFN3_N_FFT];
extern const float dfn3_twiddle_sin[DFN3_N_FFT];

/* One frame of libdf's STFT (dfn3_stft.c). Analysis: window the n_fft samples
 * of `frame`, transform, scale by DFN3_STFT_NORM and write the DFN3_BINS bins.
 * Synthesis: inverse-transform the DFN3_BINS bins (unscaled; the imaginary
 * parts of the DC and Nyquist bins are ignored) and window the n_fft samples
 * into `frame`. Both use ctx's FFT buffers. */
void dfn3_stft_analysis(dfn3_ctx_t *ctx, const float *frame,
                        float *real, float *imag);
void dfn3_stft_synthesis(dfn3_ctx_t *ctx, const float *real,
                         const float *imag, float *frame);

void dfn3_init(dfn3_ctx_t *ctx);

/* Called every 10 ms when the codec delivers a fresh hop. Analyses the frame
 * made of the previous hop and this one, extracts ERB + first-96-bin
 * features, and writes them into feat_erb / feat_spec_* ready for the NN
 * invocation. Every hop produces a frame; there is no priming. */
void dfn3_pre_step(dfn3_ctx_t *ctx, const float *audio_in_hop);

/* Called after the NN finishes. Applies the ERB gain to the full
 * spectrum, runs the 5-tap deep-filter across the first 96 bins, iSTFTs,
 * overlap-adds with the previous frame, and emits a hop of enhanced
 * samples. */
void dfn3_post_step(dfn3_ctx_t *ctx, float *audio_out_hop);

#endif
