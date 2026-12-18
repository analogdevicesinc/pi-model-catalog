/* The log-mel front end's own API, on top of the frozen app/wh_audio.h.
 *
 * This header is not frozen; wh_audio.h is, and nothing here changes it. wh_mel_frame(),
 * wh_mel_frame_scalar(), wh_mel_window(), wh_mel_frames_ready(), wh_mel_frames() and
 * wh_mel_cycles() keep their frozen signatures and are defined in wh_mel.c. What is here is the
 * part of the front end wh_audio.h could not have known it needed, and there is one such thing:
 * whisper's clamp is not causal, so producing a column and normalizing a column are two different
 * events and the second one needs an entry point.
 *
 * 1. The global-max clamp, and how it is resolved here
 *
 * whisper/audio.py:
 *      log_spec = clamp(mel, 1e-10).log10()
 *      log_spec = maximum(log_spec, log_spec.max() - 8.0)     <-- max over the whole window
 *      log_spec = (log_spec + 4.0) / 4.0
 *
 * `log_spec.max()` is a reduction over all 80 x N values in the window, so frame 0's final value
 * is not knowable until frame N-1 has been computed. That is a two-pass dependency rather than an
 * implementation detail that can be optimized away, and pretending otherwise silently changes the
 * model's input.
 *
 * So the front end keeps two rings:
 *
 *   the log shadow ring   float32 log10(mel), [frames][80], written once per frame and never
 *                         re-read by the kernel. The pass-1 output, and the only thing that
 *                         survives long enough for pass 2 to exist.
 *   the mel ring          int8 (the frozen wh_mel_ring), [frames][80], which is what the encoder
 *                         eats. Pass 2 writes it.
 *
 * wh_mel_frame() runs pass 1 and then writes a provisional int8 column from the running max, so
 * the int8 ring is never uninitialised garbage and WH_MEL_CLAMP_RUNNING needs no second pass at
 * all. wh_mel_finalize_window() runs pass 2 over a completed window: true max, clamp, affine,
 * saturating int8, in one MVE sweep.
 *
 * Under WH_MEL_CLAMP_WINDOW, wh_mel_window() returns NULL until the run has been finalized. That
 * is why the provisional column is not declared good enough: a provisional window is a plausible
 * tensor that produces plausible tokens, with no way to tell from the outside which policy
 * produced a published number. Failing closed costs one call and removes the class of mistake.
 * Under WH_MEL_CLAMP_RUNNING every column is final when it is written and wh_mel_window()
 * withholds nothing.
 *
 * Cost of pass 2, and why it is not on any critical path: it is 240,000 float32 reads, one
 * max-reduce and one fused clamp/affine/convert/narrow, [PROJ] ~1.2 ms per 30 s window against
 * the encoder's 426.6 ms. Overlapping windows re-run only pass 2, which is what makes a sliding
 * window with a short stride free on the M55.
 *
 * 2. The shadow ring costs 960 KB and is float32 on purpose
 *
 * frames * 80 * 4 B; 3,001 frames = 960,320 B, on top of the int8 ring's 240,080 B. Both live in
 * the bank wh_audio_init() was given (SRAM0 in app.c, arena 6,283,264 B; wh_mem.h 1).
 *
 * A float16 ring would take 480 KB, and wh_audio.h 3 explains why this one is not float16:
 * half a float16 ULP at the MEASURED log10 floor of -7.38 is 4.9e-4 in the log domain, 1.2e-4
 * normalized, which is 34x the MEASURED 3.6e-6 error of the whole rest of the kernel. Spending
 * 480 KB of the 2 MB SRAM1 bank (wh_mem.h 1) to make the front end 34x less accurate than it
 * already is, to save memory nothing else is asking for, is a bad trade. To give the bank
 * back, shrink `frames`: a 10 s window needs 1,001 of them and 320 KB, and app.c
 * passes the window length.
 *
 * 3. Where the frame boundaries come from (whisper uses center=True)
 *
 * torch.stft(..., center=True, pad_mode='reflect') by default, so whisper's frame f covers
 * samples [f*160 - 200, f*160 + 200) of the original signal, with reflect padding at both ends,
 * and stft[..., :-1] then drops the final frame. wh_mel_frame() knows none of this: it consumes
 * 400 samples from wherever the PCM tail is. Reproducing whisper exactly is therefore a property
 * of what gets pushed, and wh_mel_prime_reflect() is how: push the 200 left-edge reflect samples
 * before sample 0, and the 200 right-edge reflect samples after the last one. pre_post.c does
 * that, and a host reference has to drive the identical sequence to match it.
 *
 * 4. The sliding ring and its mirror
 *
 * wh_mel_window() hands the encoder a contiguous [frames][80] block and returns NULL for a run
 * that straddles the ring wrap (wh_audio.h: a stitched window would be a different tensor with no
 * way to tell from the outside). At a ring of window+1 frames that refusal costs nothing on the
 * replay path, because the only window a replay run asks for starts at frame 0. A live run asks
 * for a new window every hop, forever, and all but the first few straddle the wrap.
 *
 * So the int8 ring carries a mirror: R frames of ring followed by M frames that repeat frames
 * 0 .. M-1 of it. Pass 1 writes column p at index p % R and, when that index is below M, at
 * index + R as well; pass 2 does the same for every column it rewrites. A run of at most M+1
 * frames is then contiguous from p % R whichever side of the wrap it starts on, and the refusal
 * rule is unchanged in kind: it measures the run against R + M instead of against R.
 *
 * The fp32 shadow is not mirrored, and that is a memory decision rather than an oversight. The
 * shadow is 4x the int8 ring and it lives in DTCM (section 2), which the linker script gives
 * 786,432 B. At the MEASURED DTCM high-water of 352,928 B the shadow is 320,320 of them, so
 * everything else the front end keeps there is 32,608 B. A mirrored shadow at R = 2,000 and
 * M = 1,000 would be 960,000 B and would not fit; an unmirrored one is 640,000 B and does. So
 * pass 2 reduces and quantizes a wrapped run as its two segments in the shadow, and writes the
 * mirror afterwards from the int8 rows it has just produced.
 */
#ifndef WH_MEL_H
#define WH_MEL_H

#include <stdint.h>

#include "wh_audio.h"

/* whisper/audio.py's three constants, named rather than sprinkled. */
#define WH_MEL_POWER_FLOOR   1e-10f    /* clamp(mel_spec, min=1e-10) before log10             */
#define WH_MEL_CLAMP_DECADES 8.0f      /* maximum(log, log.max() - 8.0)                        */
#define WH_MEL_AFFINE_OFFSET 4.0f      /* (log + 4.0) / 4.0                                    */
#define WH_MEL_AFFINE_DIV    4.0f

/* The live-mode ring geometry: R = 2,000 frames of ring and M = 1,000 frames of mirror, so 3,000
 * rows of 80 int8 = 240,000 B of the bank wh_audio_init_ring() is given.
 *
 * It fits because app.c banks the front end in SRAM1, which is 2,097,152 B, and the MEASURED
 * high-water of the shipped replay run is 1,853,740 B of it, 80,096 of those being the 1,001
 * frame ring. Swapping that ring for this one puts the high-water at 2,013,644 B and leaves
 * 83,508 B. SRAM0 could not have taken it instead: its MEASURED high-water of 6,121,984 of
 * 6,283,264 B leaves 161,280 B, and live mode already spends 16,384 of those on the record ring
 * (wh_live.h).
 *
 * In DTCM it costs this: the fp32 shadow is R frames and is not mirrored (section 4), so it is
 * 2,000 * 80 * 4 = 640,000 B against the 1,001 frame ring's 320,320 B. With the per-frame gate
 * values (R * 4 = 8,000 B) and the 32,608 B of FFT and filterbank tables that is 680,608 B of the
 * linker's 786,432 B DTCM arena, leaving 105,824 B.
 *
 * R is two windows and not one because a run stays fetchable until R frames have been produced
 * past its start. At the MEASURED 2,376.9 ms one-window pipeline the capture side produces 238
 * mel frames while the pipeline runs, so a window just handed to the encoder keeps
 * 2,000 - 1,000 - 238 = 762 frames (7.6 s) of margin before capture laps its first column. One
 * window of ring would leave none at all.
 *
 * M is the window length because a run of L frames starting at index R-1 reaches index R+L-2, so
 * M = L-1 is the least mirror that makes every start contiguous and M = L is that plus the one
 * frame of slack the ring sizes everywhere else carry. */
#define WH_MEL_LIVE_RING_FRAMES    2000u
#define WH_MEL_LIVE_MIRROR_FRAMES  WH_FRAMES_10S

_Static_assert(WH_MEL_LIVE_MIRROR_FRAMES <= WH_MEL_LIVE_RING_FRAMES,
               "the mel mirror cannot be longer than the ring it repeats");
_Static_assert(WH_MEL_LIVE_MIRROR_FRAMES >= WH_FRAMES_10S,
               "the mel mirror is shorter than the 10 s window, so some window starts would wrap");

/* Bring the mel side up. Called by wh_audio_init(); not normally called directly.
 * `frames` == 0 means WH_MEL_RING_FRAMES. Allocates the int8 ring and the float32 log shadow
 * ring from `bank`, and the FFT/chirp working set from WH_BANK_DTCM unconditionally.
 *
 * Equivalent to wh_mel_init_ring(bank, frames, 0, clamp_policy): no mirror, so wh_mel_window()
 * refuses every run that straddles the wrap. */
int wh_mel_init(int bank, uint32_t frames, uint8_t clamp_policy);

/* The same, with a mirror. `ring_frames` == 0 means WH_MEL_RING_FRAMES. `mirror_frames` may not
 * exceed `ring_frames`, and a run longer than mirror_frames + 1 is refused by wh_mel_window()
 * once it straddles the wrap, which is the whole of the constraint the caller has to respect.
 *
 * The int8 ring is ring_frames + mirror_frames rows; the fp32 shadow and the per-frame gate
 * values are ring_frames rows. Returns WH_AUDIO_OK or a negative WH_AUDIO_E_*. */
int wh_mel_init_ring(int bank, uint32_t ring_frames, uint32_t mirror_frames, uint8_t clamp_policy);

/* The mutable ring, for wh_audio.c's wh_audio_mel() to hand out as const. */
struct wh_mel_ring_s;
const wh_mel_ring *wh_mel_ring_get(void);

/* Pass 2: normalize a completed window.
 *
 * Reduces log10(mel) over [first, first+frames) to its true max, then writes those `frames`
 * columns of the int8 ring as saturate_int8(round(((max(log, gmax-8) + 4) / 4) * 127)) and marks
 * the run final, which is what unblocks wh_mel_window() under WH_MEL_CLAMP_WINDOW.
 *
 * `gmax_out` (optional) receives the window max in the log10 domain; publish it, because it is
 * the one number that says which normalization a given tensor got. `sat_out` (optional) receives
 * the number of samples that hit the int8 rail, and reads 0 on a well-scaled window;
 * wh_mel_saturated() says why a nonzero value is a finding rather than a rounding detail.
 *
 * A run that straddles the ring wrap is reduced and quantized as its two segments in the fp32
 * shadow, which has no mirror, and the mirror rows of the int8 ring are written from the primary
 * rows afterwards, so the run comes back out of wh_mel_window() as one block (section 4). With
 * no mirror there is no second segment and this is a single one-segment sweep.
 *
 * Returns WH_AUDIO_OK, WH_AUDIO_E_UNDERRUN if the run has not been produced yet, or
 * WH_AUDIO_E_ARG if it has already been overwritten or runs past the end of the mirror. */
int wh_mel_finalize_window(uint64_t first, uint32_t frames, float *gmax_out, uint32_t *sat_out);

/* A run of `frames` real columns followed by `total - frames` columns of silence, written to `out`
 * as [total][80] int8: the arrangement whisper was trained on, speech first and the padding after
 * it. The run is finalized first, normalised over its own columns alone, which is what whisper
 * does with a short clip; the padding is the clamp floor of that normalisation, byte for byte what
 * a silent column quantises to. The ring's own copy of the run is left finalized the same way.
 *
 * The other arrangement, silence first, decodes worse: MEASURED on the TOSA reference
 * over a spoken count, 1.3 to 2.0 s of real audio decoded as "Why?", "One, one", "One." and
 * "1. One" with the silence in front, and "1." every time with it behind. Same returns as
 * wh_mel_finalize_window(), plus WH_AUDIO_E_ARG for a NULL `out` or frames outside 1..total. */
int wh_mel_window_padded(uint64_t first, uint32_t frames, uint32_t total, int8_t *out);

/* The float32 log10(mel) shadow for a produced run, or NULL under the same conditions
 * wh_mel_window() returns NULL for (minus the finalization requirement -- the shadow is final the
 * moment it is written). This is what the on-device fidelity gate compares against the staged
 * WH_T_GOLDEN_MEL, in the log domain, before quantization can hide anything.
 *
 * The shadow has no mirror, so this refuses a run the int8 side accepts: a run that straddles the
 * wrap is two segments here and there is no contiguous pointer to hand back. It fails closed for
 * the same reason wh_mel_window() does. The replay path's window starts at frame 0 and never
 * meets it. */
const float *wh_mel_log_window(uint64_t first, uint32_t frames);

/* The per-frame gate value: the sum of one frame's 80 int8 mel bins as they stand in the ring,
 * recorded every time a column is written, by pass 1 when it writes the provisional column and
 * again by pass 2 for every column it rewrites. A frame is speech if and only if that sum is above
 * WH_MEL_SPEECH_SUM_MIN. A voice-activity gate reads this instead of walking the window itself,
 * and it is recorded rather than recomputed because pass 2 has the bytes in hand.
 *
 * The test is exact integer arithmetic, as pre_post.c's speech_frames loop is and for the same
 * reason: that loop and any host reference of it have to decide the same speech length, and
 * a frame on the boundary has to fall the same way in all of them. The ring
 * holds int8 on the 1/127 grid (wh_audio.h 4), so pre_post.c's floor of -76 LSB on the mean is
 *     mean(80 bins) > -76   <=>   sum(80 bins) > -76 * 80 = -6,080
 * exactly, because dividing an integer sum by the positive integer 80 is an order isomorphism.
 * |sum| <= 80 * 128 = 10,240, so int32 is not close to tight. WH_MEL_SPEECH_SUM_MIN and
 * pre_post.c's WH_FE_SPEECH_MEAN_MIN are one rule written twice; moving either alone gives a
 * gate that disagrees with itself.
 *
 * Returns WH_AUDIO_OK, WH_AUDIO_E_UNDERRUN if `frame` has not been produced, or WH_AUDIO_E_ARG
 * if it has been overwritten.
 *
 * WH_MEL_SPEECH_SUM_MIN is the replay path's rule. pre_post.c decides one speech length with
 * it over LibriSpeech, whose silence is digital zero, and every published board number came
 * through it. Live mode off a
 * microphone is the case it does not fit, because the sum is an absolute log-power meter and the
 * microphone sits 45 to 50 dB under that corpus (wh_gate.h 1); the live scheduler builds its
 * threshold from the window's own floor instead, out of the same sums. */
#define WH_MEL_SPEECH_SUM_MIN  (-6080)
int wh_mel_frame_energy(uint64_t frame, int32_t *sum_out);

/* The same values for a whole run, in one call. `out` receives the `n` frame sums of
 * [first, first + n), oldest first, as one bounds check and a two-segment memcpy out of the ring.
 *
 * The live gate reads every frame of a 1,000-frame window, and wh_mel_frame_energy() costs a
 * uint64 modulo per call, which on this core is a call to __aeabi_uldivmod. A thousand of those
 * to fetch four kilobytes of int32 that are already contiguous apart from the wrap is a cost that
 * ends up in a per-window budget with no name on it.
 *
 * Returns WH_AUDIO_OK, WH_AUDIO_E_UNDERRUN if the run has not been produced yet, or
 * WH_AUDIO_E_ARG for a null pointer, n == 0, a run longer than the ring, or a run the ring has
 * already overwritten. The bounds are the run's, so a partial answer is never returned. */
int wh_mel_frame_energies(uint64_t first, uint32_t n, int32_t *out);

/* Reflect padding, so a streamed ring reproduces torch.stft(center=True) exactly.
 *
 * `src` points at n samples; the ring receives src[n-1], src[n-2], ..., src[0], reversed. For the
 * left edge call it with src = &pcm[1], n = 200: numpy and torch reflect padding of width 200
 * emits pcm[200], pcm[199], ..., pcm[1] and not pcm[0], because reflect does not repeat the edge
 * sample. For the right edge call it with src = &pcm[len-201], n = 200, which emits
 * pcm[len-2] ... pcm[len-201] in that order. Getting either of these backwards is a silent
 * few-frame error at the window edge, which is why a host reference should call this exact
 * function rather than reimplement the padding.
 *
 * Returns samples accepted (== n unless the ring lapped). */
uint32_t wh_mel_prime_reflect(const int16_t *src, uint32_t n);

/* Seed the ring with digital silence, so a window can end before the ring has filled.
 *
 * The encoder graph takes a fixed WH_MEL_WINDOW_FRAMES columns, so without a seed live mode
 * publishes nothing for the first ten seconds of a session: there is no window to hand it.
 * Whisper is trained on padded windows, so the ring starts already holding `n` columns of silence
 * and real audio arrives behind them.
 *
 * Silence is not zero here. mel_project() floors mel power at WH_MEL_POWER_FLOOR, so a silent
 * frame's log10 is exactly -10 in every bin, and that is what this writes; zeros would be 1.0 in
 * power, sixty dB of white noise. Writing the int8 zero point would be erased anyway, because
 * pass 2 re-quantises the whole window from the shadow on every wh_mel_finalize_window(), so the
 * shadow is what has to carry the value.
 *
 * Only valid before the ring has produced anything, so a session cannot seed itself mid-run. `n`
 * is clamped to the ring. Returns the columns seeded, which is what wh_mel_frames_ready() reports
 * before any real audio arrives, and which the caller subtracts from the frame indices it
 * publishes: everything outside this file counts real audio only.
 *
 * It does not touch the PCM ring, so wh_audio_samples() and anything derived from it still
 * measure real capture. */
uint32_t wh_mel_seed_silence(uint32_t n);

/* The MVE-against-scalar twin, run over one frame of the same PCM bytes.
 *
 * Runs both kernels on the frame at the current PCM tail without advancing it, and reports the
 * disagreement. The comparison is in the log10 domain rather than the int8 domain, because int8
 * hides everything below half an LSB and the point of the twin is to catch a fast kernel that is
 * subtly wrong, not to confirm that quantization is lossy.
 *
 * `cyc_mve` and `cyc_scalar` (optional) get the DWT cycles each path cost, which prices the
 * Helium win on silicon rather than from an emulator.
 *
 * Returns WH_AUDIO_OK or WH_AUDIO_E_UNDERRUN. */
int wh_mel_twin_compare(float *max_log_diff, uint64_t *cyc_mve, uint64_t *cyc_scalar);

/* Counters for the result block and for the phase report. */
float    wh_mel_last_gmax(void);      /* log10-domain max of the most recent finalized window   */
uint32_t wh_mel_saturated(void);      /* int8 rail hits, cumulative. See below.                  */
uint32_t wh_mel_windows(void);        /* wh_mel_finalize_window() calls that succeeded           */
uint64_t wh_mel_norm_cycles(void);    /* cycles inside pass 2                                    */

/* Saturation is counted, not clipped silently. wh_audio.h fixes the encoder's input quantizer at
 * scale 1/127, zero-point 0, on the argument that whisper's normalized log-mel is exactly
 * [-1, +1]. The span is exactly 2.0, which the clamp guarantees by pinning the log to
 * [gmax-8, gmax] before the affine divides by 4, but the location is (gmax-4)/4 .. (gmax+4)/4 and
 * moves with gmax. [-1, +1] holds only when gmax == 0.
 *
 * MEASURED, which settles which rail: gmax is above zero on real speech, so the top rail is the
 * one that clips. Over 126.3 s and 15 files of real speech
 * (VCTK, LibriSpeech, LibriVox and usgov, host build):
 *
 *     gmax range              0.852 .. 1.901,   > 0 on 15/15 files
 *     +127 rail hits          16,512 of 1,010,320 int8 elements = 1.634 %
 *     -127 rail hits          0
 *
 * The bottom rail cannot be reached while gmax > -4: the clamp floors the log at gmax-8, so the
 * smallest normalized value is (gmax-4)/4, which is >= -1 for every gmax >= 0.
 *
 * So this counter is nonzero on real audio by construction, with 1.6 % of the encoder's input
 * flattened against +127. WH_MEL_SCALE_NUM and WH_MEL_ZERO_POINT can only change together with
 * the encoder's calibration, and the front end must not rescale on its own: the encoder was
 * calibrated against that exact quantizer, so the two move together or
 * not at all. The front end's job is to report it, through wh_mel_saturated(). */

#endif /* WH_MEL_H */
