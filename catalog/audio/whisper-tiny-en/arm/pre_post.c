/* wh_stage_frontend(), the front-end stage. A strong definition, so the linker drops the weak
 * WH_STAGE_UNIMPL stub in wh_stages.c. app.c calls it unchanged.
 *
 * It replays the staged WH_T_AUDIO_PCM tensor through the PCM ring the way
 * torch.stft(center=True) sees it, pumps one mel frame per 160 samples, finalizes the window (the
 * global-max clamp, app/wh_mel.h section 1) and, if the image carries WH_T_GOLDEN_MEL, compares
 * the result byte for byte against it.
 *
 * Replay rather than the microphone. The DK-E8 does have a PDM mic populated
 * (BOARD_PDM_PDM_MIC_PRESENT 1, and its pins are clear of every OSPI0 pin), and live mode uses it.
 * It is the wrong source for validation, because a front end cannot be checked against a
 * reference with a live microphone. Replay out of PSRAM is bit-exactly reproducible, costs
 * 32 KB/s against a MEASURED 130 MB/s DMA ceiling, and lets the on-silicon numbers be compared
 * against a float64 host reference. Live mic is the demonstration; replay is the measurement,
 * and the ring makes them interchangeable.
 *
 * Reproducing center=True exactly.
 * torch.stft(..., center=True, pad_mode='reflect') reflect-pads by n_fft//2 = 200 on both sides,
 * and whisper then drops the last frame with stft[..., :-1]. So for N staged samples there are
 * exactly N/160 real frames, and the ring must see
 *
 *      pcm[200], pcm[199], ... pcm[1],   pcm[0..N-1],   pcm[N-2], pcm[N-3], ... pcm[N-201]
 *
 * Reflect does not repeat the edge sample, which is the detail that silently costs a few frames
 * at each window edge when it is got wrong. Both edges go through wh_mel_prime_reflect(), so there
 * is one implementation of the reversal and a host build drives the same one.
 *
 * An error-code note. app.c classifies a stage return through wh_engine_stage_status(), which
 * has no arm for the WH_AUDIO_E_* set this stage returns. WH_FAIL_AUDIO (0xBAD00009) and
 * WH_FAIL_MEL (0xBAD0000A) exist, but a short PCM tensor reports as WH_FAIL_UNIMPL with
 * R_ERROR = -4 (WH_AUDIO_E_UNDERRUN) rather than as WH_FAIL_AUDIO.
 */
#include <string.h>

#include "app/wh_stages.h"
#include "pre_post.h"
#include "app/wh_audio.h"
#include "app/wh_mel.h"
#include "app/wh_model.h"
#include "platform/wh_time.h"

#define WH_FE_REFLECT (WH_N_FFT / 2u)      /* 200 */

/* The one scratch buffer below is sized WH_FE_REFLECT and is also used to prime the first
 * (WH_N_FFT - WH_FE_REFLECT) real samples for the twin. With n_fft=400 those are the same 200,
 * but the equality is arithmetic, not a law, so it is asserted rather than assumed. */
_Static_assert(WH_N_FFT - WH_FE_REFLECT <= WH_FE_REFLECT,
               "pcm scratch buf[WH_FE_REFLECT] is too small to prime one frame");

/* Golden-mel acceptance. app/wh_audio.h section 5 is explicit that a front-end error below half an
 * int8 LSB bounds the change to <= 1 LSB rather than eliminating it: at the MEASURED-host 2.7e-5
 * normalized error and an LSB of 2/255, roughly 1 byte in 10^4 is expected to straddle a rounding
 * boundary and flip by exactly 1. So the gate is "no byte differs by more than 1 LSB, and fewer
 * than 1% of bytes differ at all" -- not bit-exactness, which would fail on correct code, and not
 * a free pass, which would miss a wrong one. */
#define WH_FE_GOLDEN_MAX_LSB   1
#define WH_FE_GOLDEN_MAX_FRAC  100u        /* denominator: 1/100 = 1% */

/* Stage-local failure codes. app.c publishes these as WH_FAIL_UNIMPL and copies
 * the value into R_ERROR, so the code is what names the failure at bring-up. They are outside the
 * WH_AUDIO_E_* range (-1..-6) on purpose: "the Helium kernel disagreed with its twin" and "bad
 * argument" are not the same finding and must not share a number. -110/-111 also stay clear of
 * wh_stages.h's WH_STAGE_UNIMPL (-100) and of wh_engine.h's -2xx engine range. */
#define WH_FE_E_TWIN    (-110)
#define WH_FE_E_GOLDEN  (-111)

/* The on-device MVE-vs-scalar gate, and where its number comes from.
 *
 * wh_mel_twin_compare() runs the Helium Bluestein kernel and a double-precision direct 400-point
 * DFT over the same 400 PCM samples and reports the worst log10-domain disagreement. The two share
 * no line of code, so a wrong chirp sign, a wrong kernel symmetry or an off-by-one in the bin
 * range cannot agree with itself.
 *
 * Threshold 5.0e-2, set from a MEASURED-QEMU envelope, not a guess: over 3 speech files x 60
 * frames of the identical Helium build under qemu-system-arm mps3-an547 the worst disagreement was
 * 3.824e-04, and a host build's worst log10-domain error over
 * 17 files and up to 30 s each was 3.624e-03, all of it in bins more than 3 decades below
 * whisper's gmax-8 clamp, which discards them. 5.0e-2 is over 13x the largest number either check
 * has produced and is still only 1.6 int8 LSB of the encoder's input quantizer, while a
 * structurally wrong transform misses by order 1 to 10 in log10. Do not loosen it without
 * saying why.
 *
 * Without this call the twin does not exist in the image: --gc-sections drops
 * wh_mel_twin_compare(), wh_mel_frame_scalar() and mel_kernel_scalar() when nothing references
 * them, leaving 33 KB of self-test source that could never run on the board. */
#define WH_FE_TWIN_MAX_LOG  5.0e-2f

/* The speech floor for wh_stage_ctx.speech_frames, in INT8 LSB of the mel ring's 1/127 grid
 * (-76/127 = -0.5984 in normalized log-mel). It is one rule with wh_mel.h's
 * WH_MEL_SPEECH_SUM_MIN; see the comment at the loop that uses it. */
#define WH_FE_SPEECH_MEAN_MIN (-76)

static uint32_t s_golden_diff;             /* bytes that differed at all                */
static uint32_t s_golden_worst;            /* worst |difference| in LSBs                */
static float    s_gmax;
static uint32_t s_saturated;
static float    s_twin_diff;               /* worst |dlog10| MVE vs the twin            */
static uint64_t s_twin_cyc_mve;            /* DWT cycles, Helium kernel, one frame      */
static uint64_t s_twin_cyc_scalar;         /* DWT cycles, double-precision DFT twin     */

uint32_t wh_frontend_golden_diff(void)  { return s_golden_diff; }
uint32_t wh_frontend_golden_worst(void) { return s_golden_worst; }
float    wh_frontend_gmax(void)         { return s_gmax; }
uint32_t wh_frontend_saturated(void)    { return s_saturated; }
float    wh_frontend_twin_diff(void)    { return s_twin_diff; }
uint64_t wh_frontend_twin_cyc_mve(void) { return s_twin_cyc_mve; }
uint64_t wh_frontend_twin_cyc_scalar(void) { return s_twin_cyc_scalar; }

/* The staged blob is only guaranteed 64-byte aligned as a whole and lives in PSRAM; a sample index
 * is not an aligned address. memcpy, not a cast -- an int16_t* load off an odd address faults when
 * the region is mapped Device, and this image does not own the MPU table. */
static void pcm_read(const uint8_t *blob, uint32_t first, int16_t *dst, uint32_t n)
{
    memcpy(dst, blob + (size_t)first * 2u, (size_t)n * 2u);
}

int wh_stage_frontend(wh_stage_ctx *ctx)
{
    if (!ctx) return WH_AUDIO_E_ARG;

    const wh_tensor_desc *t = wh_model_find(WH_T_AUDIO_PCM, 0);
    if (!t) return WH_AUDIO_E_TABLES;
    const uint8_t *blob = wh_model_blob(t);
    if (!blob) return WH_AUDIO_E_TABLES;

    uint32_t nsamp  = t->bytes / 2u;
    uint32_t frames = ctx->window_frames ? ctx->window_frames : WH_FRAMES_30S;

    /* Fail rather than zero-pad. whisper pads short audio to 30 s and the packer is where that
     * belongs; padding here would silently produce a full window out of half an utterance and
     * every number downstream would look fine. */
    if (nsamp < 2u * WH_N_FFT + 2u) return WH_AUDIO_E_UNDERRUN;
    if (nsamp / WH_HOP < frames)    return WH_AUDIO_E_UNDERRUN;

    int16_t buf[WH_FE_REFLECT];

    /* left edge: pcm[1..200], reversed by wh_mel_prime_reflect into pcm[200..1] */
    pcm_read(blob, 1, buf, WH_FE_REFLECT);
    if (wh_mel_prime_reflect(buf, WH_FE_REFLECT) != WH_FE_REFLECT) return WH_AUDIO_E_OVERRUN;

    /* ---- the MVE-vs-scalar twin, once, on frame 0's samples ------------------------------
     * Pushed here rather than inside the loop for two reasons. It must run on a ring tail that
     * holds a complete 400-sample frame, and frame 0 is the first moment that is true. And it
     * must be outside the t0..t1 span: the twin's double-precision DFT costs ~10 ms [PROJ], and
     * folding a diagnostic into ctx->mel_cycles would make the front end's published cost a
     * number that describes neither the kernel nor the pipeline.
     *
     * wh_mel_twin_compare() does not advance the ring, so the loop below still starts at frame 0.
     */
    {
        uint32_t primed = WH_N_FFT - WH_FE_REFLECT;      /* 200 real samples after 200 reflect  */
        pcm_read(blob, 0, buf, primed);
        if (wh_audio_push(buf, primed) != primed) return WH_AUDIO_E_OVERRUN;

        int trc = wh_mel_twin_compare(&s_twin_diff, &s_twin_cyc_mve, &s_twin_cyc_scalar);
        if (trc != WH_AUDIO_OK) return trc;
        if (!(s_twin_diff <= WH_FE_TWIN_MAX_LOG)) return WH_FE_E_TWIN;   /* NaN fails too */
    }

    uint64_t t0 = wh_time_now();

    uint32_t fed = WH_N_FFT - WH_FE_REFLECT;   /* the twin block already pushed these  */
    int      right_done = 0;
    for (uint32_t f = 0; f < frames; f++) {
        /* Virtual position of the last sample this frame needs, measured in real samples past the
         * 200 reflect ones already in the ring. */
        uint32_t need = f * WH_HOP + WH_N_FFT - WH_FE_REFLECT;
        while (fed < need) {
            if (fed < nsamp) {
                uint32_t chunk = nsamp - fed;
                if (chunk > WH_HOP) chunk = WH_HOP;
                if (chunk > need - fed) chunk = need - fed;
                pcm_read(blob, fed, buf, chunk);
                if (wh_audio_push(buf, chunk) != chunk) return WH_AUDIO_E_OVERRUN;
                fed += chunk;
            } else if (!right_done) {
                /* right edge: pcm[N-201..N-2], reversed into pcm[N-2..N-201] */
                pcm_read(blob, nsamp - 1u - WH_FE_REFLECT, buf, WH_FE_REFLECT);
                if (wh_mel_prime_reflect(buf, WH_FE_REFLECT) != WH_FE_REFLECT)
                    return WH_AUDIO_E_OVERRUN;
                right_done = 1;
                fed += WH_FE_REFLECT;
            } else {
                return WH_AUDIO_E_UNDERRUN;
            }
        }
        int rc = wh_mel_frame(0, 0);
        if (rc != WH_AUDIO_OK) return rc;
    }

    uint32_t sat = 0;
    int rc = wh_mel_finalize_window(0, frames, &s_gmax, &sat);
    if (rc != WH_AUDIO_OK) return rc;
    s_saturated = sat;

    const int8_t *win = wh_mel_window(0, frames);
    if (!win) return WH_AUDIO_E_ARG;

    ctx->mel_frames  = frames;
    ctx->mel_cycles += wh_time_now() - t0;
    ctx->enc_windows = 0;                /* the encoder owns this counter, not the front end */

    /* ---- wh_stage_ctx.speech_frames, for the decoder's D3 step cap -------------------------
     * 1 + the index of the last mel frame whose mean over the 80 bins is above the speech floor,
     * or 0 when no frame is (which wh_decoder.c reads as "not reported" and skips the cap -- a 0
     * would cap every utterance at 12 steps). Computed over the window the encoder consumes,
     * which on this replay path is exactly frames 0..frames-1, the same bytes `win` points at.
     *
     * The test is exact integer arithmetic, and has to be: the host reference decides the same
     * cap, and a frame that lands on the boundary must fall the same way on both. The ring
     * holds int8 at 1/127 (wh_audio.h 4), so the floor of -76 is -76 int8 LSB = -0.5984 in
     * normalized log-mel units, and
     *     mean(80 bins) > -76   <=>   sum(80 bins) > -76 * 80 = -6080
     * exactly, because sum is an integer: dividing both sides by the positive integer 80 is an
     * order-isomorphism, so no float ever enters and there is no boundary to round. |sum| <= 80 *
     * 128 = 10,240 fits int32 with room to spare.
     *
     * One pass over frames x 80 bytes (80,000 at a 10 s window), integer adds only. Deliberately
     * Outside the t0..t1 span above, for the reason the twin block gives: ctx->mel_cycles is
     * documented as the mel kernel's cost and this is pipeline metadata, not mel arithmetic. */
    {
        uint32_t last = 0;
        int      any  = 0;
        for (uint32_t f = 0; f < frames; f++) {
            const int8_t *row = win + (size_t)f * WH_N_MELS;
            int32_t sum = 0;
            for (uint32_t b = 0; b < WH_N_MELS; b++) sum += row[b];
            if (sum > WH_FE_SPEECH_MEAN_MIN * (int32_t)WH_N_MELS) { last = f; any = 1; }
        }
        ctx->speech_frames = any ? last + 1u : 0u;
    }

    /* ---- optional on-device fidelity gate ------------------------------------------------- */
    const wh_tensor_desc *g = wh_model_find(WH_T_GOLDEN_MEL, 0);
    if (g && g->dtype == WH_DT_INT8 && g->bytes == frames * WH_N_MELS) {
        const uint8_t *gb = wh_model_blob(g);
        if (!gb) return WH_AUDIO_E_TABLES;
        uint32_t n = frames * WH_N_MELS;
        for (uint32_t i = 0; i < n; i++) {
            int d = (int)win[i] - (int)(int8_t)gb[i];
            if (d < 0) d = -d;
            if (d) {
                s_golden_diff++;
                if ((uint32_t)d > s_golden_worst) s_golden_worst = (uint32_t)d;
            }
        }
        if (s_golden_worst > WH_FE_GOLDEN_MAX_LSB) return WH_FE_E_GOLDEN;
        if (s_golden_diff * WH_FE_GOLDEN_MAX_FRAC > n) return WH_FE_E_GOLDEN;
    }

    return WH_STAGE_OK;
}
