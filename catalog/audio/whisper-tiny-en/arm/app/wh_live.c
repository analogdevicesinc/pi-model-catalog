/* wh_live: the live-microphone scheduler, the device side of WH_BOOT_LIVE.
 *
 * The protocol is app/wh_live.h and it is not restated here. This file is the loop that obeys it:
 * pump mel frames out of the PCM ring the PDM interrupt fills, decide when a window is due,
 * finalize it, gate it on voice activity, run the encoder and the decoder over it, publish one
 * record, repeat until the host sets WH_LIVE_C_STOP.
 *
 * Compiled into the app image only. app/wh_stages.c carries weak stubs for both entry points, so
 * an image built without the PDM driver still links and still fails loudly
 * if it is ever asked for live mode. Nothing in here runs unless WH_BOOT_LIVE is set: app.c
 * chooses between wh_audio_init() and wh_live_capture_init() at the audio phase and between the
 * three stages and wh_live_run() at the pipeline; wh_stage_ctx.window_end stays 0 on a replay run,
 * which is the value wh_encoder.c's mel_window() reads as "the latest frames"; and the engine's
 * idle hook is a NULL function pointer no replay path ever writes. A replay run executes none of
 * the live path.
 *
 * The window schedule, and why the hop is a floor and not a period. A window ends at a mel frame
 * index and covers the `window_frames` columns below it. The end is always the freshest frame the
 * ring has produced, so the transcript is never further behind the microphone than one pipeline.
 * WH_LIVE_HOP_FRAMES is the minimum advance between two window ends, not the period: the MEASURED
 * pipeline is 2,376.9 ms per 10 s window and the nominal hop is 1,000 ms, so on a busy device the
 * realized hop is whatever the pipeline allowed (238 frames at the MEASURED figure) and on a
 * silent one it is the floor. L_HOP publishes the realized advance once there has been one. The
 * floor itself is the tune block's T_HOP; WH_LIVE_HOP_FRAMES is its default.
 *
 * A window that is due is pinned into wh_stage_ctx.window_end before anything reads a column.
 * Capture keeps producing frames through the whole pipeline, so a window defined by the moment a
 * stage happened to ask would be a different tensor at the gate, at the encoder and at the frame
 * range the record publishes. One field, read by all three.
 *
 * The ring cannot lap the window in flight: the live mel ring is 2,000 frames (wh_mel.h 4) and the
 * window is 1,000, so the oldest column of a window stays valid for 1,000 frames = 10.0 s after
 * the window closed, against a pipeline MEASURED at 2,376.9 ms. If that ever stops being true the
 * failure is loud rather than silent, because wh_mel_window() returns NULL for an overwritten run
 * and the window reports WH_ENG_E_AUDIO instead of encoding whatever the columns now hold.
 *
 * Interrupts. main() masks them at entry and this is the only place in the image that unmasks and
 * stays unmasked. Capture needs it for an arithmetic reason: the PDM FIFO is 8 sets deep and a set
 * arrives every 62.5 us at 16 kHz, so the warning handler has between 190 and 310 us to drain it
 * (wh_pdm.h 1). Under PRIMASK it has none, and wh_pdm_start() refuses rather than capturing
 * nothing.
 *
 * No interrupt handler may call wh_time_now(). wh_time.h documents the wrap extension as not
 * reentrant: it mutates one static wh_time_state, and every timed region in the pipeline
 * differences values that come out of it. A handler that sampled it between a stage's t0 and t1
 * could advance `high` twice for one wrap and turn a 400 us bucket into 1.5 billion years. The two
 * PDM handlers obey this already, reading DWT->CYCCNT raw and storing the low 32 bits (wh_pdm.h
 * 4). Anything added to this image later has to as well.
 *
 * What is enabled at the NVIC, audited rather than assumed, because the pack's vectors.c points
 * every unclaimed vector at a Default_Handler whose body is `for (;;) {}`: an enabled line with no
 * strong handler does not fail, it spins forever with the result block never published.
 *   PDM_WARN_IRQ_IRQn, PDM_ERROR_IRQ_IRQn   enabled by wh_pdm_start(); PDM_WARN_IRQHandler and
 *                                           PDM_ERROR_IRQHandler are strong in wh_pdm.c.
 *   DMA0_IRQ<n>                             enabled by the pack's Driver_DMA.c inside DMA_Start(),
 *                                           which the weight streamer calls; its handlers are in
 *                                           the same file and that file is a component of the
 *                                           cproject.
 *   PDM_AUDIO_DET_IRQ_IRQn                  never enabled, but wh_pdm.c defines the handler anyway
 *                                           so a stale enable left by a previous image reaches a
 *                                           counter instead of the spin loop.
 *   the Ethos-U line                        not enabled. platform/wh_npu.c polls STATUS instead.
 * Nothing else in this image calls NVIC_EnableIRQ.
 *
 * Stability, for a run that lasts hours. Every window allocates and releases the same buffers: the
 * encoder takes a mark before its arena and the decoder takes one before its resident weights, and
 * the cross-attention K/V blobs are allocated once and reused (wh_encoder.c::alloc_cross). So from
 * the second decoded window onward wh_mem_used() has to come back to exactly where the previous
 * one left it, and this file asserts that per window and stops with WH_LIVE_E_DRIFT if it does
 * not. The baseline is taken after the first window, which is the one that legitimately allocates
 * the permanent buffers. A leak of one arena per window would otherwise present as WH_ENG_E_MEM
 * hours later, naming the window that ran out rather than the window that started it.
 *
 * Counter widths, every one this loop depends on:
 *   wh_mel_ring.produced     uint64  the window clock. 2^64 frames is not a number of hours.
 *   wh_pcm_ring.head/tail    uint64  wraps after 2^64 samples; the 32-bit carry is wh_pdm.h 4.
 *   L_SEQ                    uint32  one per record, decoded or dropped. In a silent room that is
 *                                    one per hop floor, so 2^32 * 1 s = 136 years.
 *   L_WINDOWS / L_DROPPED    uint32  the two halves of L_SEQ; one per window either way.
 *   L_AUDIO_MS               uint32  2^32 ms = 49.7 days of capture.
 *   L_HEARTBEAT              uint32  bumped per pump that saw new PCM, so ~100/s: 1.4 years. It
 *                                    is a liveness signal and wrapping does not break it, because
 *                                    the host compares it against its own previous read.
 *   wh_pdm_stats.samples     uint32  wraps after 74.6 h (wh_pdm.h). The capture watchdog below
 *                                    only ever asks whether it changed, which a wrap satisfies.
 *   wh_mel frame energies    int32   |sum| <= 80 * 128 (wh_mel.h).
 *   LR_MS                    uint32  per-window latency in ms, not a session total.
 *
 * The gate lives in app/wh_gate.h, a pure header with no state, no peripheral and no clock, so
 * the identical text compiles on a host machine and can be checked there against a
 * reference. Its threshold is built from the window's own 10th percentile plus a margin rather
 * than the absolute -6,080 the replay path uses, because that floor was calibrated on a corpus 45
 * to 50 dB louder than this microphone and rejects every window that in fact transcribes
 * (wh_gate.h 1). The cost per window is one memcpy of F int32 out of the mel ring
 * (wh_mel_frame_energies, rather than 1,000 per-frame calls that each do a uint64 modulo), one
 * histogram pass, one 160-bucket scan and one counting pass; LR_G_CYC publishes the DWT delta on
 * every record, so the claim that this is free is checked rather than quoted.
 *
 * Every window publishes a record, decoded or dropped, with twelve statistics words: the frame-sum
 * five, the count above the threshold, the threshold itself, the window's pre-quantisation gmax,
 * the int8 rail hits, the two microphone peaks since the last record, the tuning in force and the
 * gate's own cycles. A window the gate rejected is the one whose numbers say whether the threshold
 * is in the right place.
 *
 * The tune block is read at the housekeeping tick: the gate margin, the absolute floor, the frames
 * of speech a window needs, both microphone gains, which microphone feeds the ring, the hop floor
 * and the host timeout, none of which costs a flash and a six-minute restage to try. The
 * host-liveness watchdog is read at the same tick. A live run has no end of its own, so a host
 * that dies would leave the board decoding forever with OSPI traffic blocking the debug port,
 * recoverable only by a SETOOLS reflash. So the device leaves live mode by itself when the host
 * stops refreshing T_ALIVE, publishes WH_LIVE_STATE_TIMEOUT and returns WH_STAGE_OK so app.c
 * publishes the result block exactly as it does for a stop.
 *
 * Time. wh_time.h needs wh_time_now() called at least once per 2^31 cycles = 5.37 s or a wrap is
 * missed and the clock jumps backwards by 10.74 s. Every state of this loop samples it far inside
 * that: live_pump() calls it unconditionally on entry and runs on every pass of the outer loop,
 * including a silent room where it produces no frame at all; the stages sample it around every
 * sub-step; and the longest single thing between two samples is one NPU invocation, which
 * wh_time.h already prices at ~13x under the bound. The one call that could have broken it is
 * wh_pdm_probe(), whose timeout argument is clamped at 10 s by the driver, so this file passes an
 * explicit 50 ms.
 */
#include <string.h>

#include <RTE_Components.h>
#include CMSIS_device_header

#include "wh_live.h"
#include "wh_stages.h"
#include "wh_engine.h"
#include "wh_audio.h"
#include "wh_audio_int.h"   /* wh_audio_init_ring(): wh_audio.h is frozen and cannot grow */
#include "wh_mel.h"
#include "wh_model.h"      /* WH_T_AUDIO_PCM's size, for the blob source (WH_BOOT_LIVE_BLOB) */
#include "../platform/wh_mem.h"
#include "../platform/wh_time.h"
#include "../platform/wh_cache.h"
#include "../platform/wh_pdm.h"

/* Tunables. Each one is sized from a MEASURED number, stated at the constant. */

/* PCM ring depth. It has to hold whatever arrives between two live_pump() calls, and the longest
 * gap between two is one NPU invocation plus the M55 work either side of it. 500 ms is 8,192
 * samples after the power-of-two round-up (16,384 B of SRAM1) against a MEASURED 1,368.4 ms
 * encoder spread over hundreds of invocations. The replay path keeps its 200 ms, the literal in
 * app.c's wh_audio_init() call. */
#define WH_LIVE_PCM_MS      500u

/* The floor on the advance between window ends, in mel frames. 25 = 0.25 s, and the default only:
 * the tune block's T_HOP moves it at run time.
 *
 * It binds only while the room is quiet. With speech the realised hop is the pipeline, about
 * 1.2 s, and a window the gate rejects runs no pipeline at all. So what it sets is how soon after
 * somebody starts talking a window can end on their first word, half of it on average added to
 * every first word. A quiet window costs about 2 ms of finalize and gate, and the 32-record ring
 * still holds 8 s of them, 32 host polls. */
#define WH_LIVE_HOP_FRAMES  25u

/* One window per utterance, from the microphone. A window of the latest ten seconds puts the
 * speech of a short phrase at the end of a window that is mostly silence in front of it, an
 * arrangement whisper was never trained on: MEASURED on the TOSA reference, a spoken "one" with
 * the silence in front decoded as "Why?", "One, one" and "1. One", and with the silence after it
 * as "1." every time. Such a window also decodes the same finished phrase for ten seconds after
 * the room goes quiet, because the gate asks whether the window holds speech rather than whether
 * any of it is new: five of a counting session's 17 windows were that, 1.3 s of pipeline each, in
 * front of whatever was said next.
 *
 * So, when a window's fresh frames (those no decoded window covered) hold speech and no utterance
 * is open, the utterance is anchored WH_LIVE_ANCHOR_MARGIN frames before its first loud frame, and
 * every window of it runs from the anchor, speech first and the silence after
 * (wh_mel_window_padded()), until it is longer than the encoder's window and slides after that. A
 * window whose fresh frames hold no speech gets one more decode, which catches a last word the
 * previous window cut, and after that the next such window is dropped with WH_LIVE_R_CLOSED and
 * the utterance is over. The first loud frame is looked for up to WH_LIVE_ONSET_LOOKBACK frames
 * before the fresh ones, so an onset too quiet to count on its own is not cut off. */
#define WH_LIVE_ANCHOR_MARGIN   30u
#define WH_LIVE_ONSET_LOOKBACK  50u

/* And no window is ever full. An utterance longer than WH_LIVE_SPAN_MAX frames starts its windows
 * again at its quietest point between WH_LIVE_SPAN_MIN and WH_LIVE_SPAN_MAX frames back, so every
 * window keeps silence behind its speech. MEASURED on silicon over a counting session: the
 * anchored windows grew from 0.4 to 8.6 s and every one decoded cleanly and stopped on end of
 * text, while the first window with no silence behind it, the full 10 s, said "1, 2, 3, 4, 7.86,
 * 7,8, 9, 3. 8, 9. 4.7. 8, 9." and ran to the repetition rule. The re-anchor lands in a pause when
 * there is one, which is a word boundary, so the next window starts on a whole word and the host's
 * join matches the words both windows heard. WH_LIVE_QUIET_SPAN frames of energy are summed to
 * find it. */
/* And not every loud frame is speech. A clap, a door or a burst of noise clears the level gate as
 * easily as a word, and whisper decodes it into words: MEASURED on silicon, a 0.25 s noise burst
 * and a hand clap through this machine's speaker came out as "The" and "The first year." Speech
 * carries its energy in the low mel bins and broadband noise spreads it into the top ones, so a
 * fresh frame counts towards a decode only when its low 40 bins are, on average, more than T_TILT
 * int8 steps louder than its top 30. [PROJ] from clean audio on the host's front end: loud speech
 * frames sit at 11 to 121 steps (10th to 90th percentile of two clips) and the noise bursts at
 * -10 to 1. Tunable at run time, and WH_LIVE_TILT_MIN turns it off. */
#define WH_LIVE_TILT_DEFAULT    4

#define WH_LIVE_SPAN_MAX        960u
#define WH_LIVE_SPAN_MIN        400u

/* The encoder's window is longer than the audio any window carries. whisper-tiny.en, its own
 * decoder unchanged, transcribes a window well only while part of it is silence: MEASURED on the
 * laptop over LibriSpeech test-clean (consecutive utterances joined), a 15 s window holding at most
 * 10 s of speech scored 6.37% against 6.01% for whisper's own 30 s padding, and the same window
 * holding up to 15 s scored 10.16%. So the live loop works on at
 * most WH_LIVE_AUDIO_FRAMES of audio, and every window handed to the encoder is that audio with
 * the clamp floor's silence behind it, up to the encoder's frames (s_enc_F). */
#define WH_LIVE_AUDIO_FRAMES    1000u
static uint32_t s_enc_F;
#define WH_LIVE_QUIET_SPAN      12u

/* wh_pdm_probe() timeout. The driver expects "a few tens of microseconds" for the first FIFO set
 * and clamps anything above 10 s; 50 ms is three orders of margin over the expectation and two
 * under wh_time.h's 5.37 s sampling bound, which the probe spends entirely inside its own 32-bit
 * DWT arithmetic. */
#define WH_LIVE_PROBE_US    50000u

/* Capture watchdog. wh_pdm_samples() has to move; at 16 kHz it moves every 62.5 us. Two seconds
 * of a still counter is the PDM having stopped, which is silence that no amount of decoding turns
 * back into audio. Distinct from a quiet room, where the counter runs and the voice-activity gate
 * is what drops the windows. */
#define WH_LIVE_SILENT_MS   2000u

/* Housekeeping period. The pump runs on every pass; the live block, the control word and the
 * watchdog are touched at this rate instead, because the host is reading that block over SWD and
 * a core spinning at full rate on a debug-visible cache line is contention nobody asked for. It
 * bounds how late a WH_LIVE_C_STOP is served, at 2 ms against a 2,376.9 ms window. */
#define WH_LIVE_TICK_MS     2u

#define WH_LIVE_CYC_PER_MS  (WH_CORE_HZ / 1000u)

/* The widest window this build's gate scratch covers. wh_live_run() refuses a window wider than
 * the mel mirror before any of it is touched, so these two arrays bound every window there can
 * be. 4,000 B of frame sums and 320 B of histogram, in .bss, which the linker puts in DTCM. */
#define WH_LIVE_GATE_FRAMES  WH_MEL_LIVE_MIRROR_FRAMES
_Static_assert(WH_LIVE_GATE_FRAMES <= WH_GATE_MAX_FRAMES,
               "a window is wider than the gate's uint16 histogram counts can hold");
_Static_assert(WH_LIVE_SRC_CH4 == WH_PDM_SRC_CH4 && WH_LIVE_SRC_CH5 == WH_PDM_SRC_CH5 &&
               WH_LIVE_SRC_MEAN == WH_PDM_SRC_MEAN,
               "the tune block and the PDM driver disagree about which microphone is which");

/* State. */
static volatile uint32_t *const LIVE = (volatile uint32_t *)WH_LIVE_BLOCK_ADDR;

static uint32_t *s_ring;          /* WH_LIVE_RING_RECS records of WH_LIVE_REC_WORDS words       */
static uint32_t  s_seq;           /* records ever published; L_SEQ mirrors it                   */
static uint32_t  s_windows;       /* windows decoded; L_WINDOWS mirrors it. Below s_seq as soon
                                   * as one window has been dropped.                           */
static uint32_t  s_dropped;       /* windows the gate rejected                                  */
static int32_t   s_rc;            /* L_RC, sticky on the first failure, never overwritten       */
static uint64_t  s_rec_end;       /* window_end of the last published record, for WH_LIVE_R_GAP */
static uint32_t  s_seed;          /* mel columns of seeded silence below the first real frame.
                                   * Every frame index this file publishes has it subtracted, so
                                   * nothing outside the device sees a padded index.           */
static uint64_t  s_head_seen;     /* wh_pcm_ring.head at the previous pump, for L_HEARTBEAT     */
static uint64_t  s_samples0;      /* wh_audio_samples() when live mode started, for L_AUDIO_MS  */
static uint32_t  s_mem_base[3];   /* wh_mem_used() per bank at the per-window baseline          */
/* WH_BOOT_LIVE_BLOB: the sliding window is fed from the staged WH_T_AUDIO_PCM tensor instead of
 * the microphones, so a whole recording decodes in one run. Nothing else about the loop changes,
 * which is the point: the schedule, the gate, the records and the stitching are the microphone
 * path's, already measured. */
static int       s_blob;          /* the source is the tensor, not the PDM microphones          */
static uint32_t  s_blob_pos;      /* samples handed to the PCM ring so far                      */
static uint32_t  s_blob_total;    /* samples the tensor holds                                   */
static int       s_blob_done;     /* the tensor is exhausted; the run ends when the ring drains  */
static uint64_t  s_blob_limit;    /* mel frames the producer may run to: the next window end     */
static int       s_blob_tail;     /* the final, short window has been decoded                    */
static int       s_mem_have;      /* the baseline exists (i.e. one window has completed)        */

/* The utterance schedule (WH_LIVE_ANCHOR_MARGIN). */
static int8_t   *s_pad_mel;       /* [window][80] DTCM: the padded window, NULL = sliding only   */
static uint64_t  s_anchor;        /* ring frame the open utterance's windows start at, 0 = none  */
static int       s_close;         /* the last window held new speech, so one more decode is owed */

/* The gate's scratch. Static rather than on the stack: 4,320 B is most of the pack's 8 KiB stack,
 * and this path runs under the same stack the encoder's own frames sit on. */
static int32_t   s_sums[WH_LIVE_GATE_FRAMES];
static uint16_t  s_hist[WH_GATE_HIST_BUCKETS];

/* The tuning in force: the compile-time values until the host writes a generation into the tune
 * block, and a debug-port write away after that. */
static struct {
    int32_t  gate_abs;
    uint32_t gate_margin;
    uint32_t min_frames;
    uint32_t hop;
    uint32_t alive_ms;
    int32_t  tilt;
} s_tune = {
    WH_LIVE_GATE_ABS_DEFAULT, WH_LIVE_GATE_MARGIN_DEFAULT, WH_LIVE_GATE_MIN_FRAMES_DEFAULT,
    WH_LIVE_HOP_FRAMES, WH_LIVE_HOST_TIMEOUT_MS, WH_LIVE_TILT_DEFAULT,
};
static uint32_t  s_tune_gen;      /* the generation applied; 0 = the defaults are still in force */
static uint32_t  s_alive_word;    /* the last T_ALIVE seen                                       */
static uint64_t  s_alive_at;      /* wh_time_now() when T_ALIVE last changed                     */

static volatile const uint32_t *const TUNE = (volatile const uint32_t *)WH_LIVE_TUNE_ADDR;

/* The block. */
static void live_flush(void)
{
    __DSB();
    wh_cache_publish(LIVE, WH_LIVE_BLOCK_WORDS);
}

/* Sticky, and the first code wins. A cascade that ended in WH_ENG_E_MEM because the PDM died
 * forty minutes earlier must not publish the memory failure as the finding. */
static void note_rc(int rc)
{
    if (s_rc == 0 && rc != 0) {
        s_rc = (int32_t)rc;
        LIVE[L_RC] = (uint32_t)(int32_t)rc;
    }
}

static int live_fault(int rc)
{
    note_rc(rc);
    LIVE[L_STATE] = WH_LIVE_STATE_FAULT;
    live_flush();
    return rc;
}

/* The one word the host writes into the live block, and the shape every host-written word in this
 * file reads with.
 *
 * clean_invalidate, never a bare invalidate. A J-Link write over SWD does not reach SRAM on this
 * part: it allocates a dirty line in this core's D-cache. A bare invalidate ahead of the read
 * throws the host's bytes away and the core then reads whatever SRAM still held, which is the
 * value before the write, for as long as the host keeps writing. clean_invalidate writes the
 * host's line back first and re-reads it. Measured on this silicon by a neighbouring project and
 * not reproduced in this tree; the debug port does not bypass L1 on this part. A second reason is
 * local: the line carrying L_CTRL also carries L_WINDOWS..L_HOP, which this core owns, so a bare
 * invalidate would discard those too. */
static uint32_t live_ctrl(void)
{
    wh_cache_clean_invalidate((const void *)&LIVE[L_CTRL], 4u);
    return LIVE[L_CTRL] | WH_LIVE_CTRL_DEFAULT;
}

/* The tune block, host -> device. wh_live.h states the protocol; this is the code it describes. */

/* Clamp into range, and say so. Every parameter word goes through one of these two, so an
 * out-of-range value is applied as the nearest legal one and its bit reaches L_TUNE. Nothing is
 * ever ignored: a setting that vanished without trace is how an operator ends up tuning a board
 * that is not listening. */
static uint32_t tune_u32(uint32_t v, uint32_t lo, uint32_t hi, uint32_t bit, uint32_t *reject)
{
    if (v < lo) { *reject |= bit; return lo; }
    if (v > hi) { *reject |= bit; return hi; }
    return v;
}

static int32_t tune_i32(int32_t v, int32_t lo, int32_t hi, uint32_t bit, uint32_t *reject)
{
    if (v < lo) { *reject |= bit; return lo; }
    if (v > hi) { *reject |= bit; return hi; }
    return v;
}

static void tune_echo(uint32_t gen, uint32_t reject)
{
    LIVE[L_TUNE] = (gen & WH_LIVE_TUNE_GEN_MASK) | (reject << WH_LIVE_TUNE_REJECT_SHIFT);
    live_flush();
}

/* The warm-up, read once when the session opens, because the ring is seeded once and a window
 * that has been decoded cannot be un-decoded. It sits outside the generation protocol above
 * deliberately: that protocol exists so a parameter can change while the board runs, and this one
 * cannot. A host that writes it takes effect on the next session.
 *
 * 0 means the default, so a host that leaves this word at its reserved zero gets the
 * compile-time value rather than a clamp and a reject bit. */
static uint32_t live_warmup(uint32_t frames, uint32_t *reject)
{
    /* The default is clamped too, and not out of caution. An encoder window shorter than the
     * default is a supported geometry: the caller computes window_frames - warmup, which
     * underflows, and wh_mel_seed_silence() clamps the vast unsigned result to the whole 2,000
     * frame ring, so the session opens as though twenty seconds of silence had been captured and
     * never publishes anything. Every path out of here goes through the clamp. */
    uint32_t v = WH_LIVE_WARMUP_DEFAULT;
    wh_cache_clean_invalidate((const void *)TUNE, (uint32_t)T_WORDS * 4u);
    if (TUNE[T_MAGIC] == WH_LIVE_TUNE_MAGIC && TUNE[T_SCHEMA] == WH_LIVE_TUNE_SCHEMA
        && TUNE[T_WARMUP])
        return tune_u32(TUNE[T_WARMUP],
                        WH_LIVE_WARMUP_MIN < frames ? WH_LIVE_WARMUP_MIN : frames,
                        frames, WH_LIVE_TJ_WARMUP, reject);
    /* Lo first, then hi, so a window shorter than WH_LIVE_WARMUP_MIN yields the window and not
     * the minimum. The other order returns a warm-up larger than the window, and the caller's
     * window_frames - warmup then underflows. */
    if (v < WH_LIVE_WARMUP_MIN) v = WH_LIVE_WARMUP_MIN;
    if (v > frames) v = frames;
    return v;
}

/* Apply one generation, if there is a new one. `frames` is the window length, which is what
 * bounds T_MIN_FRAMES.
 *
 * The generation is read, the parameters are copied, and the generation is read again: a host
 * caught between its parameter write and its generation write is seen as the old generation and
 * skipped, and a host that got both out is seen whole. Four attempts, then leave it until the next
 * tick, because a generation that keeps moving under the read is a host writing faster than this
 * loop looks, not a failure. */
static void tune_apply(uint32_t frames)
{
    /* The eight parameter words, copied out in one go. Indexed by the T_* name minus T_ABS so a
     * word that moves in the header moves here with it. */
#define TW(name)  w[(name) - T_ABS]
    uint32_t w[8];
    uint32_t tilt = 0;
    uint32_t gen = 0;
    int have = 0;

    for (int attempt = 0; attempt < 4 && !have; attempt++) {
        wh_cache_clean_invalidate((const void *)TUNE, WH_LIVE_TUNE_WORDS * 4u);
        gen = TUNE[T_GEN] & WH_LIVE_TUNE_GEN_MASK;
        if (gen == 0u || gen == s_tune_gen) return;    /* nothing new to apply */

        if (TUNE[T_MAGIC] != WH_LIVE_TUNE_MAGIC || TUNE[T_SCHEMA] != WH_LIVE_TUNE_SCHEMA) {
            /* Nothing is applied, and the generation is marked as seen so this is decided once
             * per generation rather than on every tick. */
            s_tune_gen = gen;
            tune_echo(gen, WH_LIVE_TJ_BLOCK);
            return;
        }
        for (uint32_t i = 0; i < 8u; i++) w[i] = TUNE[T_ABS + i];
        tilt = TUNE[T_TILT];

        wh_cache_clean_invalidate((const void *)&TUNE[T_GEN], 4u);
        have = ((TUNE[T_GEN] & WH_LIVE_TUNE_GEN_MASK) == gen);
    }
    if (!have) return;

    uint32_t reject = 0;
    s_tune.gate_abs    = tune_i32((int32_t)TW(T_ABS), WH_GATE_SUM_MIN, WH_GATE_SUM_MAX,
                                  WH_LIVE_TJ_ABS, &reject);
    s_tune.gate_margin = tune_u32(TW(T_MARGIN), 0u, WH_GATE_MARGIN_MAX,
                                  WH_LIVE_TJ_MARGIN, &reject);
    s_tune.min_frames  = tune_u32(TW(T_MIN_FRAMES), 1u, frames,
                                  WH_LIVE_TJ_MIN_FRAMES, &reject);
    s_tune.hop         = tune_u32(TW(T_HOP), WH_LIVE_HOP_MIN_FRAMES, WH_LIVE_HOP_MAX_FRAMES,
                                  WH_LIVE_TJ_HOP, &reject);
    s_tune.tilt        = tune_i32((int32_t)tilt, WH_LIVE_TILT_MIN, 127, WH_LIVE_TJ_TILT, &reject);
    s_tune.alive_ms    = tune_u32(TW(T_ALIVE_MS), WH_LIVE_HOST_TIMEOUT_MIN_MS,
                                  WH_LIVE_HOST_TIMEOUT_MAX_MS, WH_LIVE_TJ_ALIVE_MS, &reject);

    /* The microphone, through the driver's own validation as well as this one. A gain write is a
     * single register store and a source write is a single word, both safe while capture runs
     * (wh_pdm.h 5), so a level can be found while somebody talks rather than one flash at a
     * time. */
    const uint32_t g4 = tune_u32(TW(T_GAIN4), WH_LIVE_GAIN_MIN, WH_LIVE_GAIN_MAX,
                                 WH_LIVE_TJ_GAIN4, &reject);
    const uint32_t g5 = tune_u32(TW(T_GAIN5), WH_LIVE_GAIN_MIN, WH_LIVE_GAIN_MAX,
                                 WH_LIVE_TJ_GAIN5, &reject);
    const uint32_t src = tune_u32(TW(T_SRC), WH_LIVE_SRC_CH4, WH_LIVE_SRC_MEAN,
                                  WH_LIVE_TJ_SRC, &reject);
    if (wh_pdm_set_gain(WH_PDM_CH4, g4) != WH_PDM_OK)  reject |= WH_LIVE_TJ_GAIN4;
    if (wh_pdm_set_gain(WH_PDM_CH5, g5) != WH_PDM_OK)  reject |= WH_LIVE_TJ_GAIN5;
    if (wh_pdm_set_source(src) != WH_PDM_OK)           reject |= WH_LIVE_TJ_SRC;

    s_tune_gen = gen;
    tune_echo(gen, reject);
#undef TW
}

/* The host-liveness watchdog; wh_live.h carries the argument.
 *
 * Returns 1 when the host has stopped refreshing T_ALIVE for longer than the timeout in force, at
 * which point the caller leaves live mode and lets app.c publish the result block. The deadline
 * starts when capture starts, so a board that came up in live mode with no host at all leaves it
 * on its own rather than decoding into an empty room until someone reflashes it. */
static int host_gone(uint64_t now)
{
#if !WH_LIVE_HOST_WATCHDOG
    /* A request from the board support is the whole session: nothing on the host refreshes
     * T_ALIVE, and a recording ends itself when it runs out. */
    (void)now;
    return 0;
#endif
    wh_cache_clean_invalidate((const void *)&TUNE[T_ALIVE], 4u);
    const uint32_t a = TUNE[T_ALIVE];
    if (a != s_alive_word) {
        s_alive_word = a;
        s_alive_at   = now;
        return 0;
    }
    return (now - s_alive_at) > (uint64_t)s_tune.alive_ms * WH_LIVE_CYC_PER_MS;
}

static int block_init(void)
{
    /* The ring is kilobytes, so it comes out of the SRAM0 arena and the header publishes where it
     * landed. Taken before any stage has allocated, so it sits at the bottom of the bank and no
     * per-window mark can release it. */
    s_ring = (uint32_t *)wh_mem_alloc_aligned(WH_BANK_SRAM0, WH_LIVE_RING_BYTES, WH_MEM_ALIGN);
    if (!s_ring) return WH_LIVE_E_MEM;

    /* Zeroed, which makes every slot read LR_SEQ == WH_LIVE_SEQ_WRITING. A host that polls before
     * the first record is published sees every slot as mid write, which is what it should
     * conclude. */
    memset(s_ring, 0, WH_LIVE_RING_BYTES);
    __DSB();
    wh_cache_publish((volatile uint32_t *)s_ring, WH_LIVE_RING_BYTES / 4u);

    /* The tune block is zeroed before the live block's magic goes out, which is what makes a
     * stale block from a previous session harmless: T_MAGIC and T_GEN both read 0, so nothing is
     * applied until the current host writes its own. Cleaned here as well, so that from this
     * point on the device holds no dirty line of its own over the block and can read it back with
     * a plain invalidate. */
    {
        volatile uint32_t *tune = (volatile uint32_t *)WH_LIVE_TUNE_ADDR;
        for (uint32_t i = 0; i < WH_LIVE_TUNE_WORDS; i++) tune[i] = 0;
        __DSB();
        wh_cache_publish(tune, WH_LIVE_TUNE_WORDS);
    }

    for (uint32_t i = 0; i < WH_LIVE_BLOCK_WORDS; i++) LIVE[i] = 0;
    LIVE[L_SCHEMA]    = WH_LIVE_SCHEMA;
    LIVE[L_STATE]     = WH_LIVE_STATE_BOOT;
    LIVE[L_RING_ADDR] = (uint32_t)(uintptr_t)s_ring;
    LIVE[L_RING_CAP]  = WH_LIVE_RING_RECS;
    LIVE[L_REC_WORDS] = WH_LIVE_REC_WORDS;
    /* The nominal hop until a window has actually run; from then on the realized advance. */
    LIVE[L_HOP]       = s_tune.hop;
    live_flush();

    /* Written last, as R_STATUS and E_MAGIC are, so a half-built block is never read as a live
     * one. */
    LIVE[L_MAGIC] = WH_LIVE_MAGIC;
    __DSB();
    wh_cache_publish(LIVE, 1);
    return WH_STAGE_OK;
}

/* Is this run reading the staged tensor rather than the microphones? Read from the boot-control
 * block before wh_live_run() disarms WH_BOOT_LIVE, and only meaningful alongside it. */
static int blob_requested(void)
{
    volatile uint32_t *boot = (volatile uint32_t *)WH_BOOT_CTRL_ADDR;
    wh_cache_clean_invalidate((const void *)WH_BOOT_CTRL_ADDR, 16u * 4u);
    return boot[B_MAGIC] == WH_BOOT_MAGIC
        && (boot[B_FLAGS] & WH_BOOT_LIVE) != 0u
        && (boot[B_FLAGS] & WH_BOOT_LIVE_BLOB) != 0u;
}

/* How far the producer may run: one window end ahead of the next, but never so far that the
 * mel ring laps a frame some window still needs. The oldest such frame is the next window's start,
 * `next_due - window`, and the producer overshoots its limit by up to two frames (blob_fill()), so
 * the ceiling is that start plus the ring less those two. At the default half-window hop the first
 * term always wins; a host tune can raise the hop to WH_LIVE_HOP_MAX_FRAMES, and at 1,000 frames
 * over a 1,000 frame window the first term would be 2,002 frames of span against a 2,000 frame
 * ring, which is the lap this exists to prevent. */
static uint64_t blob_limit(uint64_t next_due, uint32_t hop, uint32_t window)
{
    uint64_t ahead = next_due + hop;
    uint64_t ceil  = next_due + WH_MEL_LIVE_RING_FRAMES - window - 2u;
    return ahead < ceil ? ahead : ceil;
}

/* Top the PCM ring up from the tensor, by exactly the room the mel pump has already freed.
 *
 * Sizing it to the free space rather than to a clock is what makes a replay run as fast as the
 * pipeline allows instead of as fast as the audio was recorded: the ring never laps, so there is
 * no overrun to report, and the loop's cadence becomes the encoder's. It is also where the
 * overlap comes from, because this is called from the engine's idle hook as well as the capture
 * state, so the mel for audio the NPU has not reached yet is computed while the NPU is busy. */
static void blob_fill(void)
{
    if (s_blob_done) return;
    const wh_pcm_ring *r = wh_audio_pcm();
    if (!r || r->capacity == 0u) return;

    /* The mel ring is the bound that matters, not the PCM ring. The free-space sizing below keeps
     * the PCM ring from lapping, but live_pump() drains every sample it is given into mel, and the
     * mel ring holds WH_MEL_LIVE_RING_FRAMES. A producer this much faster than the pipeline fills
     * all of it during the first window's decode and overwrites frames the second window still
     * needs: MEASURED without this limit, the run published one window and ended. So audio goes in
     * only up to the samples that make the next window end's mel, two frames of slack included,
     * and the oldest frame any window can still want is one window behind that. */
    uint64_t want = (s_blob_limit + 2u) * (uint64_t)WH_HOP + WH_N_FFT;
    if ((uint64_t)s_blob_pos >= want) return;

    uint32_t used = (uint32_t)(r->head - r->tail);
    if (used >= r->capacity) return;
    uint32_t room = r->capacity - used;
    uint32_t left = s_blob_total - s_blob_pos;
    if (left == 0u) { s_blob_done = 1; return; }
    if (room > left) room = left;
    if ((uint64_t)room > want - s_blob_pos) room = (uint32_t)(want - s_blob_pos);
    if (room == 0u) return;

    if (wh_audio_replay(s_blob_pos, room) != WH_AUDIO_OK) { s_blob_done = 1; return; }
    s_blob_pos += room;
    if (s_blob_pos >= s_blob_total) s_blob_done = 1;
}

/* The pump. Also the engine's idle hook, so it runs between NPU invocations as well as in the
 * capture state. */
static void live_pump(void)
{
    /* Unconditional, and first, in every state including a silent room that produces no frame.
     * wh_time.h's extension misses a wrap if it is not sampled inside 5.37 s and this is the one
     * call the live loop makes on every pass through every state. */
    (void)wh_time_now();

    /* The tensor stands in for the PDM interrupt: it is the producer, and it runs here rather
     * than in a handler because there is nothing asynchronous about it. */
    if (s_blob) blob_fill();

    /* Drain to underrun. The PCM ring is the bound and it is a tight one: at 8,192 samples the
     * most this can ever consume in one call is 49 frames, and a frame is MEASURED at 211 us of
     * mel kernel, so the worst-case call is 10.3 ms. It cannot spin: the interrupt produces 160
     * samples per 10 ms and one frame consumes 160 samples in 211 us, so the consumer is 47x the
     * producer and the loop reaches WH_AUDIO_E_UNDERRUN. */
    while (wh_mel_frame(0, 0) == WH_AUDIO_OK) { }

    /* The heartbeat separates two findings that look identical from L_SEQ alone: a still cursor
     * beside a moving heartbeat says the device is alive and hearing nothing, and neither moving
     * says it is wedged. It follows the PCM head, which only the interrupt writes, so it moves
     * whenever audio is arriving whether or not it is speech. */
    const wh_pcm_ring *r = wh_audio_pcm();
    if (r && r->head != s_head_seen) {
        s_head_seen = r->head;
        LIVE[L_HEARTBEAT]++;
        /* Published on its own rather than at the next tick: this hook is the only thing that
         * runs while a window is in the pipeline, and whether the device is alive while it is
         * busy is the question the heartbeat exists to answer. One cache line. */
        __DSB();
        wh_cache_publish((volatile uint32_t *)&LIVE[L_HEARTBEAT], 1u);
    }
}

/* A mel-side failure, split into the two things a reader needs. The headline has to be
 * WH_FAIL_AUDIO, and wh_engine_stage_status() gets there from WH_ENG_E_AUDIO; a bare WH_AUDIO_E_*
 * falls through its default arm and publishes WH_FAIL_UNIMPL, which sends the reader to the wrong
 * half of the system. The precise code (underrun, overwritten run, straddles the wrap) goes to
 * L_RC, which wh_live.h documents as carrying WH_AUDIO_E_* values. */
static int live_audio(int rc)
{
    note_rc(rc);
    return WH_ENG_E_AUDIO;
}

/* One record. */

/* Everything about a record that is not already in the wh_stage_ctx. Gathered into a struct
 * because a dropped window and a decoded one publish the same shape with different numbers, and a
 * ten-argument call in two places is a call whose arguments end up in the wrong order once. */
typedef struct {
    uint64_t first;     /* the window's first real mel frame, in real-audio space              */
    uint32_t frames;    /* real mel frames in it; the window length except during the warm-up  */
    uint32_t flags;     /* WH_LIVE_R_*                                                         */
    uint32_t ms;        /* wall ms for this window; 0 for a dropped one, which ran no pipeline */
    uint32_t stop;      /* WH_DEC_STOP_*; WH_DEC_STOP_UNSET for a dropped one                  */
    uint32_t ntok;      /* ids in ctx->token_ids; 0 for a dropped one                          */
    uint32_t sat;       /* int8 rail hits in this window                                       */
    uint32_t peak4;     /* PDM peaks since the previous record                                 */
    uint32_t peak5;
    uint32_t gcyc;      /* DWT cycles in the gate                                              */
    uint32_t fresh;     /* LR_G_FRESH: [15:0] fresh loud frames, [31:16] the voiced ones        */
    float    gmax;      /* the window's log10-domain max, before quantisation                  */
    const wh_gate_stats *g;
} wh_live_pub;

/* float32 to its bits, through memcpy rather than a cast: the record is a word array and
 * type-punning through a pointer is undefined. The compiler emits one VMOV. */
static uint32_t f32_bits(float v)
{
    uint32_t bits;
    memcpy(&bits, &v, sizeof bits);
    return bits;
}

__attribute__((weak)) void wh_live_record_out(const uint32_t *rec, uint32_t words)
{
    (void)rec;
    (void)words;
}

static void publish_record(const wh_stage_ctx *ctx, const wh_live_pub *p)
{
    const uint32_t seq = s_seq + 1u;
    /* Slot from the sequence, exactly as the host computes it from L_RING_ADDR / L_RING_CAP /
     * L_REC_WORDS. Sequences start at 1, so record n lives at (n - 1) % cap. `volatile` because
     * the store order below is the protocol and the compiler is not free to reorder it. */
    volatile uint32_t *rec =
        (volatile uint32_t *)(s_ring + (size_t)((seq - 1u) % WH_LIVE_RING_RECS) * WH_LIVE_REC_WORDS);

    /* The writer's order is wh_live.h's seqlock and it is not negotiable: the guard word is
     * cleared first, the body is written, the guard is written last, and only then does the
     * cursor move. A host that reads the body while the guard is clear sees WH_LIVE_SEQ_WRITING
     * and comes back; one that reads across a lap sees two different sequence numbers and
     * discards it. */
    rec[LR_SEQ] = WH_LIVE_SEQ_WRITING;
    __DSB();
    wh_cache_publish(&rec[LR_SEQ], 1u);

    uint32_t n = p->ntok;
    if (n > WH_LIVE_REC_TOKENS) n = WH_LIVE_REC_TOKENS;

    rec[LR_FRAME_LO] = (uint32_t)(p->first & 0xFFFFFFFFu);
    rec[LR_FRAME_HI] = (uint32_t)(p->first >> 32);
    rec[LR_FRAMES]   = p->frames;
    rec[LR_SPEECH]   = ctx->speech_frames;
    rec[LR_FLAGS]    = p->flags;
    rec[LR_STOP]     = p->stop;
    rec[LR_MS]       = p->ms;
    rec[LR_NTOK]     = n;

    /* The twelve statistics, on every record including a dropped one: a window that was not
     * decoded is the one whose numbers say whether the threshold is in the right place. */
    rec[LR_G_MIN]    = (uint32_t)p->g->min;
    rec[LR_G_P10]    = (uint32_t)p->g->p10;
    rec[LR_G_P50]    = (uint32_t)p->g->p50;
    rec[LR_G_P90]    = (uint32_t)p->g->p90;
    rec[LR_G_MAX]    = (uint32_t)p->g->max;
    rec[LR_G_ABOVE]  = p->g->above;
    rec[LR_G_THRESH] = (uint32_t)p->g->thresh;
    rec[LR_GMAX]     = f32_bits(p->gmax);
    rec[LR_SAT]      = p->sat;
    rec[LR_PEAK]     = (p->peak4 & 0xFFFFu) | ((p->peak5 & 0xFFFFu) << 16);
    rec[LR_TUNE]     = (wh_pdm_gain(WH_PDM_CH4) & 0xFFFu) |
                       ((wh_pdm_gain(WH_PDM_CH5) & 0xFFFu) << 12) |
                       ((wh_pdm_source() & 0x3u) << 24);
    rec[LR_G_CYC]    = p->gcyc;
    rec[LR_G_FRESH]  = p->fresh;

    for (uint32_t i = 0; i < n; i++) rec[LR_TOKENS + i] = ctx->token_ids[i];
    /* The tail of the slot is zeroed rather than left holding the ids of the record that used it
     * 32 windows ago. LR_NTOK already bounds what a correct host reads; this removes the question
     * from a hex dump as well. */
    for (uint32_t i = n; i < WH_LIVE_REC_TOKENS; i++) rec[LR_TOKENS + i] = 0;

    __DSB();
    wh_cache_publish(rec, WH_LIVE_REC_WORDS);

    rec[LR_SEQ] = seq;
    __DSB();
    wh_cache_publish(&rec[LR_SEQ], 1u);
    wh_live_record_out((const uint32_t *)rec, WH_LIVE_REC_WORDS);

    /* L_WINDOWS counts decoded windows and is not s_seq: a dropped window publishes a record
     * too, and L_SEQ == L_WINDOWS + L_DROPPED is what the host is entitled to. Both halves are
     * bumped here, in the same stores as the cursor, so a host reading the block between two of
     * them cannot see the invariant broken. SRAM is write-through, so sharing a flush would not
     * have been enough on its own. */
    s_seq = seq;
    if (p->flags & WH_LIVE_R_DROPPED) LIVE[L_DROPPED] = ++s_dropped;
    else                              LIVE[L_WINDOWS] = ++s_windows;
    LIVE[L_SEQ] = seq;   /* the cursor, published last of all */
    live_flush();
}

/* Is this int8 mel column voiced: are its low 40 bins, on average, more than `tilt` steps louder
 * than its top 30 (WH_LIVE_TILT_DEFAULT)? Kept in integers: 120 x the difference of the two means
 * is 3 x the low sum less 4 x the high one. */
static int voiced(const int8_t *q, int32_t tilt)
{
    if (tilt <= WH_LIVE_TILT_MIN) return 1;
    int32_t lo = 0, hi = 0;
    for (uint32_t b = 0; b < 40u; b++) lo += q[b];
    for (uint32_t b = 50; b < 80u; b++) hi += q[b];
    return 3 * lo - 4 * hi > 120 * tilt;
}

/* The fresh frames, [from, n) of the real window: how many clear the level threshold, how many of
 * those are voiced, and the first voiced loud frame at or after `look` (n when there is none),
 * which is where an utterance starting here is anchored. `mel` is the finalized int8 window over
 * the same n frames, or NULL, in which case every loud frame counts as voiced. */
static void fresh_frames(const int8_t *mel, const int32_t *sums, uint32_t n, uint32_t from,
                         uint32_t look, int32_t thresh, int32_t tilt, uint32_t *loud,
                         uint32_t *voice, uint32_t *onset)
{
    uint32_t l = 0u, v = 0u, at = n;
    for (uint32_t f = look; f < n; f++) {
        if (sums[f] <= thresh) continue;
        const int is_voiced = !mel || voiced(mel + (size_t)f * WH_N_MELS, tilt);
        if (f >= from) { l++; if (is_voiced) v++; }
        if (is_voiced && at == n) at = f;
    }
    *loud = l; *voice = v; *onset = at;
}

/* The start of the quietest WH_LIVE_QUIET_SPAN-frame run of sums[lo, hi], the latest on a tie:
 * where an utterance that has outgrown WH_LIVE_SPAN_MAX starts its next window. */
static uint32_t quietest(const int32_t *sums, uint32_t n, uint32_t lo, uint32_t hi)
{
    const uint32_t w = WH_LIVE_QUIET_SPAN;
    if (hi + w > n) hi = (n > w) ? n - w : 0u;
    if (lo > hi) return hi;
    int64_t run = 0;
    for (uint32_t j = lo; j < lo + w; j++) run += sums[j];
    int64_t best = run;
    uint32_t at = lo;
    for (uint32_t f = lo + 1u; f <= hi; f++) {
        run += (int64_t)sums[f + w - 1u] - (int64_t)sums[f - 1u];
        if (run <= best) { best = run; at = f; }
    }
    return at;
}

/* One window. */
static int live_window(wh_stage_ctx *ctx, uint64_t end, uint32_t ctrl)
{
    const uint32_t F     = ctx->window_frames;
    const uint64_t first = end - F;
    const uint64_t t0    = wh_time_now();

    /* Pinned before anything reads a column. wh_encoder.c's mel_window() and the WH_VS_MEL
     * publish both read this field, the gate below reads the same range, and the record publishes
     * it. That is the whole of the sliding-window mechanism. */
    ctx->window_end = end;

    /* Pass 2: the true window max, the clamp and the int8 columns (wh_mel.h 1). Until this has
     * run, wh_mel_window() withholds the run under WH_MEL_CLAMP_WINDOW, so the encoder cannot
     * accidentally consume the provisional normalization. A run the ring has already overwritten
     * fails here with an error, and is not stitched or rounded to a run that does exist.
     *
     * Both out-pointers are taken: gmax says which normalisation the encoder's input got and sat
     * says how much of it was flattened against the int8 rail, and between them they are how a
     * microphone gain change is judged. */
    float    gmax = 0.0f;
    uint32_t sat  = 0u;
    int rc = wh_mel_finalize_window(first, F, &gmax, &sat);
    if (rc != WH_AUDIO_OK) return live_audio(rc);

    /* The voice-activity gate, over exactly the columns the encoder is about to read. The signal
     * is the per-frame sum of the 80 int8 bins wh_mel.h records on every column, and the threshold
     * is built from the window's own 10th percentile rather than the corpus-calibrated absolute
     * floor (wh_gate.h 1). The gate is a pure header, so the arithmetic below can be checked on a
     * host rather than only on silicon.
     *
     * Over the real columns only. During the warm-up the window is mostly seeded silence, and 900
     * identical pad columns put the tenth percentile inside the pad, which drags the threshold
     * down to the pad's own level and lets a silent room clear it (MEASURED). The encoder
     * still reads the whole padded window; the gate judges only the audio that was heard. */
    const uint64_t gt0    = wh_time_now();
    const uint64_t rfirst = (first < (uint64_t)s_seed) ? (uint64_t)s_seed : first;
    const uint32_t rn     = (uint32_t)(end - rfirst);
    rc = wh_mel_frame_energies(rfirst, rn, s_sums);
    if (rc != WH_AUDIO_OK) return live_audio(rc);

    wh_gate_stats g;
    if (wh_gate_run(s_sums, rn, s_tune.gate_abs, s_tune.gate_margin, s_hist, &g) != WH_GATE_OK)
        return WH_LIVE_E_GEOMETRY;   /* only reachable through a window the run refused already */
    ctx->speech_frames = wh_gate_speech_frames(&g);
    ctx->mel_override  = 0;

    /* What is new, and where the utterance starts (WH_LIVE_ANCHOR_MARGIN). */
    const int anchored = !(ctrl & WH_LIVE_C_GATE_OFF) && !s_blob && s_pad_mel != 0;
    int      speech_new = 0;
    uint32_t onset      = rn;
    uint32_t fresh_loud = 0u, fresh_voiced = 0u;
    if (anchored) {
        const uint64_t covered = (s_windows != 0u && s_rec_end > rfirst) ? s_rec_end : rfirst;
        const uint32_t from    = (uint32_t)((covered < end ? covered : end) - rfirst);
        const uint32_t look    = (from > WH_LIVE_ONSET_LOOKBACK) ? from - WH_LIVE_ONSET_LOOKBACK : 0u;
        fresh_frames(wh_mel_window(rfirst, rn), s_sums, rn, from, look, g.thresh, s_tune.tilt,
                     &fresh_loud, &fresh_voiced, &onset);
        speech_new = fresh_voiced >= s_tune.min_frames;
    }
    const uint32_t gcyc = (uint32_t)(wh_time_now() - gt0);

    /* The microphone's own level for this window, and the counter is cleared so the next record's
     * span starts here. Taken for every window, dropped ones included, or a run of dropped windows
     * would hand its peaks to the next decoded record and make a quiet room look loud. */
    uint32_t peak4 = 0u, peak5 = 0u;
    wh_pdm_peak_take(&peak4, &peak5);

    const int speech = anchored ? (speech_new || s_close) : (g.above >= s_tune.min_frames);

    /* In real-audio space. The host stitches on these indices, and a padded window claiming to be
     * a full window of speech would tell it two consecutive windows overlap almost entirely when
     * they do not. Every record shifts by the same constant, so differences are untouched once the
     * warm-up has scrolled out. */
    wh_live_pub pub;
    pub.first  = rfirst - (uint64_t)s_seed;
    pub.frames = rn;
    pub.flags = speech ? WH_LIVE_R_SPEECH : 0u;
    pub.ms    = 0u;
    pub.stop  = WH_DEC_STOP_UNSET;
    pub.ntok  = 0u;
    pub.sat   = sat;
    pub.peak4 = peak4;
    pub.peak5 = peak5;
    pub.gcyc  = gcyc;
    pub.fresh = (fresh_loud & 0xFFFFu) | ((fresh_voiced & 0xFFFFu) << 16);
    pub.gmax  = gmax;
    pub.g     = &g;

    if (!speech && !(ctrl & WH_LIVE_C_GATE_OFF)) {
        /* A rate, not an error (wh_live.h L_DROPPED), and it publishes a record. The statistics
         * above are the reason: they say how close this window came, which is the only evidence
         * there is for where the threshold should sit. No WH_LIVE_R_GAP, because the gap is
         * measured between decoded windows and s_rec_end does not move here; no LR_MS, because no
         * pipeline ran. */
        pub.flags |= WH_LIVE_R_DROPPED;   /* publish_record() bumps L_DROPPED from this bit */
        if (anchored && s_anchor) pub.flags |= WH_LIVE_R_CLOSED;
        s_anchor = 0u;
        s_close  = 0;
        publish_record(ctx, &pub);
        return WH_STAGE_OK;
    }

    /* The window this decode covers: [a, end). From the anchor while the utterance is shorter
     * than the encoder's window, padded behind; the latest F frames once it is longer. */
    uint64_t a = rfirst;
    int fresh_anchor = 0;
    if (anchored) {
        if (!s_anchor) {
            const uint64_t on = rfirst + onset;
            s_anchor = (on > rfirst + WH_LIVE_ANCHOR_MARGIN) ? on - WH_LIVE_ANCHOR_MARGIN : rfirst;
            fresh_anchor = 1;
        }
        s_close = speech_new;
        /* Not on the closing decode, which is there to finish the last word of what the window
         * before it heard: re-anchoring it drops the context and makes the host join two windows
         * over a phrase that has already ended. MEASURED on silicon, a count: the closing window
         * re-anchored onto "eight, nine, ten", decoded "A nine-ta 10." and the page drew it after
         * the "nine, 10" it had. It keeps its anchor unless that would no longer leave room. */
        if (end - s_anchor > WH_LIVE_SPAN_MAX && (speech_new || end - s_anchor > F - WH_LIVE_QUIET_SPAN)) {
            const uint64_t lo = end - WH_LIVE_SPAN_MAX, hi = end - WH_LIVE_SPAN_MIN;
            if (lo >= rfirst)
                s_anchor = rfirst + quietest(s_sums, rn, (uint32_t)(lo - rfirst),
                                             (uint32_t)(hi - rfirst));
        }
        if (s_anchor > a) a = s_anchor;
    }
    if (a > first || s_enc_F > F) {
        if (!s_pad_mel) return WH_LIVE_E_MEM;
        rc = wh_mel_window_padded(a, (uint32_t)(end - a), s_enc_F, s_pad_mel);
        if (rc != WH_AUDIO_OK) return live_audio(rc);
        ctx->mel_override = s_pad_mel;
    }
    /* Speech length against the window the decoder is given, for its step cap and LR_SPEECH. */
    {
        const uint64_t sp_end = rfirst + ctx->speech_frames;
        ctx->speech_frames = (ctx->speech_frames && sp_end > a) ? (uint32_t)(sp_end - a) : 0u;
    }
    pub.first  = a - (uint64_t)s_seed;
    pub.frames = (uint32_t)(end - a);

    /* WH_LIVE_STATE_DECODE means the encoder and the decoder are running, which is why it is set
     * here and not above: finalizing and gating a silent window is under a millisecond, and a
     * device in a quiet room would otherwise flicker through decode once a second having decoded
     * nothing. */
    LIVE[L_STATE] = WH_LIVE_STATE_DECODE;
    live_flush();

    /* The decoder appends and does not reset (wh_decoder.c: ctx->token_ids[ctx->tokens++]).
     * Window 2 would otherwise start writing where window 1 stopped and hit WH_TOKEN_CAP after a
     * handful of windows, with every record after the first carrying its predecessors' ids. */
    ctx->tokens = 0;

    ctx->window_frames = s_enc_F;
    rc = wh_stage_encoder(ctx);
    ctx->mel_override = 0;
    if (rc != WH_STAGE_OK) { ctx->window_frames = F; return rc; }
    if (wh_engine_stopped()) return WH_LIVE_E_VERIFY;

    rc = wh_stage_decoder(ctx);
    ctx->window_frames = F;
    if (rc != WH_STAGE_OK) return rc;
    if (wh_engine_stopped()) return WH_LIVE_E_VERIFY;

    if (ctx->tokens > WH_LIVE_REC_TOKENS) pub.flags |= WH_LIVE_R_TRUNC;
    /* The seam. The previous decoded window ended at s_rec_end; frames between that and this
     * window's first were never decoded, whether because the gate dropped them or because the
     * pipeline fell behind. The host draws the seam instead of concatenating across it. */
    if (s_windows != 0u && a > s_rec_end && !fresh_anchor) pub.flags |= WH_LIVE_R_GAP;

    pub.stop = wh_engine_get(E_DEC_STOP_REASON);
    pub.ntok = ctx->tokens;
    /* Window latency, MEASURED per window and not averaged over the run: from the moment the
     * scheduler picked this window up to the record being visible to the host. */
    pub.ms = wh_time_ms(wh_time_now() - t0);

    publish_record(ctx, &pub);
    s_rec_end = end;

    /* Memory, per window. The first decoded window legitimately allocates what the run keeps (the
     * engine's profile area, the cross-attention K/V blobs), so it sets the baseline; every window
     * after it has to come back to the same three numbers. A window that does not is a leak, and
     * it is named here rather than hours later as an arena that would not fit. */
    uint32_t used[3] = { wh_mem_used(WH_BANK_SRAM0),
                         wh_mem_used(WH_BANK_SRAM1),
                         wh_mem_used(WH_BANK_DTCM) };
    if (!s_mem_have) {
        s_mem_base[0] = used[0];
        s_mem_base[1] = used[1];
        s_mem_base[2] = used[2];
        s_mem_have    = 1;
    } else if (used[0] != s_mem_base[0] || used[1] != s_mem_base[1] || used[2] != s_mem_base[2]) {
        return WH_LIVE_E_DRIFT;
    }

    return WH_STAGE_OK;
}

/* Capture bring-up. app.c calls this instead of wh_audio_init() when WH_BOOT_LIVE is set. */
int wh_live_capture_init(void)
{
    /* The sliding geometry: 2,000 frames of ring and 1,000 of mirror, which is what lets
     * wh_mel_window() hand back a contiguous run that straddles the wrap (wh_mel.h 4). The replay
     * path's 1,001-frame ring can only ever fetch the first window of a boot. */
    int rc = wh_audio_init_ring(WH_BANK_SRAM1, WH_LIVE_PCM_MS,
                                WH_MEL_LIVE_RING_FRAMES, WH_MEL_LIVE_MIRROR_FRAMES,
                                WH_MEL_CLAMP_WINDOW);
    if (rc != WH_AUDIO_OK) return rc;

    /* The source is decided here, because everything below this point is microphone bring-up and
     * a tensor needs none of it. Skipping the probe is not an optimisation either: the probe
     * refuses a run when both data lines read stuck, which is the right answer for a microphone
     * and the wrong one for a recording, and it would make a replay depend on hardware it never
     * touches. */
    s_blob = blob_requested();
    s_blob_pos = 0u;
    s_blob_done = 0;
    s_blob_total = 0u;
    s_blob_limit = 0u;
    s_blob_tail = 0;
    if (s_blob) {
        const wh_tensor_desc *t = wh_model_find(WH_T_AUDIO_PCM, 0);
        if (!t || !wh_model_blob(t)) return WH_AUDIO_E_TABLES;
        s_blob_total = t->bytes / (uint32_t)sizeof(int16_t);
        /* One window of audio is the floor, the same one pre_post.c applies: fail rather than
         * zero-pad, because a short tensor would otherwise decode as a full window of silence. */
        if (s_blob_total / WH_HOP < WH_MEL_LIVE_MIRROR_FRAMES) {
            /* not fatal by itself: the run refuses only if it cannot fill the window it is asked
             * for, which wh_live_run() knows and this does not. Leave the total and let it judge. */
            (void)0;
        }
        return WH_AUDIO_OK;
    }

    rc = wh_pdm_init();
    if (rc != WH_PDM_OK) return WH_LIVE_E_PDM_RC(rc);

    /* Is the PDM clocking, asked before the run rather than inferred from a transcript that never
     * appears. wh_pdm.h 2 is explicit that the 76.8 MHz gate is the one thing in that driver which
     * is not verified, and that a register gate reading back correctly while no clock reaches the
     * decimator looks exactly like a quiet room. The probe runs with every interrupt still
     * disabled, so it cannot fight the handler. */
    wh_pdm_probe_result pr;
    memset(&pr, 0, sizeof pr);
    rc = wh_pdm_probe(WH_LIVE_PROBE_US, &pr);
    if (rc != WH_PDM_OK) return WH_LIVE_E_PDM_RC(rc);

    /* min == max over every set the probe drained says the decimator is clocking and the data line
     * is stuck at one value, which is a pad or a microphone. Both mics sit on one data line, so
     * both being stuck is the case worth refusing; one of them alone is a finding for the board
     * record and not a reason to refuse the run. */
    if (pr.sets == 0u || (pr.min_ch4 == pr.max_ch4 && pr.min_ch5 == pr.max_ch5))
        return WH_LIVE_E_PDM_RC(WH_PDM_E_DEAD);

    return WH_AUDIO_OK;
}

/* The loop. */
static int live_run(wh_stage_ctx *ctx);

int wh_live_run(wh_stage_ctx *ctx)
{
    if (!ctx) return WH_ENG_E_ARG;
    s_enc_F = ctx->window_frames;
    if (ctx->window_frames > WH_LIVE_AUDIO_FRAMES) ctx->window_frames = WH_LIVE_AUDIO_FRAMES;
    int rc = live_run(ctx);
    ctx->window_frames = s_enc_F;
    return rc;
}

static int live_run(wh_stage_ctx *ctx)
{

    /* The window has to fit the mirror or every window that straddles the wrap would be a
     * wh_mel_window() NULL. WH_BOOT_ENC_30S in live mode is that case, and it is refused here
     * rather than at the first wrap, minutes in. */
    if (ctx->window_frames == 0u || ctx->window_frames > WH_MEL_LIVE_MIRROR_FRAMES)
        return WH_LIVE_E_GEOMETRY;

    int rc = block_init();
    if (rc != WH_STAGE_OK) return rc;

    /* Up front, so that a verify request is refused before the microphone is started rather than
     * served once and then ignored for the rest of an unbounded run. A verify halts the pipeline
     * on purpose and publishes an address that only means anything while the buffer still holds
     * what was published; live mode overwrites that buffer every 2.4 s. */
    rc = wh_engine_init(ctx);
    if (rc != WH_ENG_OK) return live_fault(rc);
    if (wh_engine_verify_stage() != WH_VS_NONE) return live_fault(WH_LIVE_E_VERIFY);

    /* Disarm the boot request, now that it has been served and the engine has taken its own words
     * out of the same block. wh_result.h MEASURED that the boot-control block does not survive an
     * nRESET, so this is a second line of defence rather than the mechanism: if the block ever
     * does survive one, a session nobody came back for cannot put the next boot into live mode as
     * well. Only the one bit is cleared; the magic and the engine's words 4..6 are left as the
     * host wrote them, so a reset that keeps the block keeps the rest of its instructions. */
    {
        volatile uint32_t *boot = (volatile uint32_t *)WH_BOOT_CTRL_ADDR;
        wh_cache_clean_invalidate((const void *)WH_BOOT_CTRL_ADDR, 16u * 4u);
        if (boot[B_MAGIC] == WH_BOOT_MAGIC && (boot[B_FLAGS] & WH_BOOT_LIVE)) {
            boot[B_FLAGS] &= ~(uint32_t)WH_BOOT_LIVE;
            __DSB();
            wh_cache_publish(&boot[B_FLAGS], 1u);
        }
    }

    /* Interrupts; the banner has the argument and this is the line. Cleared here and not in
     * main(): everything before this point is the boot sequence the replay image is MEASURED on
     * (psram_init()'s reset pulses, the destructive platform self-test, stage_rx's receive loop,
     * wh_model_open()'s CRC), and running it unmasked would make a live image's platform numbers
     * describe a different image from the one the board records quote. Nothing before this line
     * needs an interrupt: the only other source this image enables is the weight-stream DMA, and
     * wh_stream_begin() unmasks around its own transfer and restores the caller's PRIMASK
     * afterwards, which from here on is 0 and stays 0. */
    __enable_irq();

    if (!s_blob) {
        rc = wh_pdm_start();
        if (rc != WH_PDM_OK) {
            __disable_irq();
            return live_fault(WH_LIVE_E_PDM_RC(rc));
        }
    } else if (s_blob_total / WH_HOP < ctx->window_frames) {
        __disable_irq();
        return live_fault(WH_AUDIO_E_UNDERRUN);
    }

    /* From here the engine pumps mel frames between NPU invocations as well (wh_engine.h). NULL
     * again on the way out, so nothing survives into finish(). */
    wh_eng_set_idle(live_pump);

    s_samples0 = wh_audio_samples();
    s_head_seen = s_samples0;

    /* The warm-up seed. The encoder graph takes a fixed window, so without this the session
     * publishes nothing until the ring has filled: 14.0 s to the first words, MEASURED on silicon.
     * Seeding the ring with silence lets a window end before the ring is full, the way whisper is
     * padded in training, and the first window then arrives one warm-up plus one pipeline after
     * Listen.
     *
     * The seed is silence in the shadow ring, which is what pass 2 re-quantises every window from,
     * and it moves no PCM: wh_audio_samples() and everything derived from it still measure real
     * capture. `next_due` is left at the window length, because seeding has already advanced the
     * frame counter by exactly the difference. */
    {
        uint32_t reject = 0u;
        /* A recording is not waiting for anybody, so it takes no warm-up: seeding exists to put
         * the first words on screen before the ring has filled, and the ring here fills as fast
         * as the mel kernel runs. Taking the seed would also move every published frame index by
         * the warm-up and make this path's transcript differ from the one-window-per-boot
         * replay's for a reason that has nothing to do with the audio. */
        uint32_t warmup = s_blob ? ctx->window_frames : live_warmup(ctx->window_frames, &reject);
        s_seed = wh_mel_seed_silence(ctx->window_frames - warmup);
        if (reject) tune_echo(0u, reject);
    }

    /* The padded window every decode reads (the encoder's frames, the audio first). */
    s_anchor  = 0u;
    s_close   = 0;
    /* SRAM0, not DTCM: at the 15 s window it is 120,000 B, and the live rings already take DTCM to
     * 680,608 of 786,432 B (MEASURED). Only the core reads it (the stem's im2col). */
    s_pad_mel = (int8_t *)wh_mem_alloc_aligned(WH_BANK_SRAM0, s_enc_F * WH_N_MELS, 16u);

    uint64_t next_due   = ctx->window_frames;   /* no window can end before F frames exist */

    /* A recording's hop is half its window, set here rather than asked for, because asking races.
     * The host's tune generation is applied at the tick and the first window's decode blocks
     * inside live_window(), so `next_due = ready + s_tune.hop` runs on whatever hop was in force
     * before the host's write landed: the 1 s microphone default, which shifts the whole schedule
     * by an extra window. Half the window is the schedule the one-boot-per-window replay uses,
     * 5 s over a 10 s window, and a later generation can still override it. */
    if (s_blob && s_tune_gen == 0u) s_tune.hop = (ctx->window_frames * 3u) / 4u;

    /* One window ahead, which is where the overlap comes from. The producer runs in the engine's
     * idle hook, while the NPU is decoding window N, and a limit of window N's own end would leave
     * it nothing to do there: window N+1's mel would then be made after window N returned, on the
     * critical path. Running to the end after next_due means that mel is ready when the pipeline
     * comes back for it. The mel ring holds it: the oldest frame still wanted is window N's start,
     * and window + hop + 2 frames is 1,502 against WH_MEL_LIVE_RING_FRAMES of 2,000. */
    s_blob_limit = blob_limit(next_due, s_tune.hop, ctx->window_frames);
    uint64_t last_end   = 0;                    /* window_end of the previous window considered */
    uint64_t t_tick     = wh_time_now();
    uint64_t t_audio    = t_tick;
    uint32_t seen_samp  = wh_pdm_samples();
    int      out        = WH_STAGE_OK;
    int      timed_out  = 0;

    /* The host-liveness deadline starts here, before the first keepalive rather than at it. A
     * board that booted into live mode with nobody attached is the case that needs a reflash, and
     * a watchdog that waits to be introduced does not cover it. */
    s_alive_word = 0u;
    s_alive_at   = t_tick;

    LIVE[L_STATE] = WH_LIVE_STATE_CAPTURE;
    live_flush();

    for (;;) {
        /* The capture-state pump is the one that counts into R_MEL_CYC, because the result
         * block's per-stage buckets are exhaustive and non-overlapping and the frames the idle
         * hook pumps inside wh_stage_encoder() are already inside R_ENC_CYC. Counting them here
         * as well would put the same cycles in two buckets. So R_MEL_CYC after a live run is the
         * mel kernel's cost while the pipeline was idle, which on silence is the whole front end
         * and on a busy device is the part the encoder did not absorb. The mel kernel's own
         * session total is wh_mel_cycles() either way. */
        uint64_t m0 = wh_mel_cycles();
        live_pump();
        ctx->mel_cycles += wh_mel_cycles() - m0;

        uint64_t now = wh_time_now();
        if (now - t_tick < (uint64_t)WH_LIVE_TICK_MS * WH_LIVE_CYC_PER_MS) continue;
        t_tick = now;

        /* R_MEL_FRAMES, as a session total: frames the front end has produced, not the length of
         * one window. Updated every tick so an aborted run carries it too. uint32 holds 497 days
         * of 100 frames per second. */
        ctx->mel_frames = (uint32_t)(wh_mel_frames_ready() - (uint64_t)s_seed);

        /* Capture liveness. Whether the counter changed is all this asks, so the uint32 wrap at
         * 74.6 h cannot make a live PDM look dead. A tensor cannot stop clocking, and when it runs
         * out that is the run ending rather than a fault, so the deadline is the microphone's. */
        if (!s_blob) {
            uint32_t samp = wh_pdm_samples();
            if (samp != seen_samp) {
                seen_samp = samp;
                t_audio   = now;
            } else if (now - t_audio > (uint64_t)WH_LIVE_SILENT_MS * WH_LIVE_CYC_PER_MS) {
                out = live_fault(WH_LIVE_E_PDM);
                break;
            }
        }

        /* What the host reads between windows. */
        const wh_pcm_ring *r = wh_audio_pcm();
        if (r && r->overruns) {
            LIVE[L_PCM_OVER] = r->overruns;
            /* Published and sticky, not fatal. Every overrun is audio that was captured and
             * lost, a transcript with a hole in it; stopping the run at the first one loses the
             * rest of the transcript as well. The record stream carries WH_LIVE_R_GAP wherever
             * the hole was big enough to skip a window. */
            note_rc(WH_LIVE_E_OVERRUN);
        }
        LIVE[L_AUDIO_MS] = (uint32_t)((wh_audio_samples() - s_samples0) / (WH_SAMPLE_RATE / 1000u));

        uint32_t ctrl = live_ctrl();
        if (ctrl & WH_LIVE_C_STOP) break;

        /* The tune block, and the host that has to keep saying it is there. Both at the tick
         * rather than per window, so a gain change lands within 2 ms while somebody is speaking
         * into the microphone, and so the deadline is tested at the finest rate this loop has
         * when no window is in the pipeline. */
        tune_apply(ctx->window_frames);
        if (host_gone(now)) {
            /* Not a fault: the run is over and the result block is published exactly as it is for
             * a stop. L_STATE says which of the two it was. */
            timed_out = 1;
            break;
        }

        /* Is a window due? The end is the freshest frame the ring has produced, and next_due is
         * the floor the hop puts under the advance. */
        uint64_t ready = wh_mel_frames_ready();
        /* A recording marches; a microphone catches up. The blob fills the ring far faster than
         * the pipeline drains it, so wh_mel_frames_ready() is already at the end of the recording
         * while window 1 is still decoding. Taking that as the window end is right for a
         * microphone, where the freshest audio is the audio somebody wants, and wrong for a
         * recording, where it silently skips everything in between: MEASURED without this clamp,
         * window 1 covered frames 29..1029 and window 2 started at 1998, so ten seconds of the
         * sample were never transcribed. */
        if (s_blob && ready > next_due) ready = next_due;
        if (ready < next_due) {
            /* The one place a recording ends itself: the tensor is exhausted and drained into
             * mel, and the mel left cannot reach the next window end.
             *
             * Drained means fewer samples than one frame needs, which is WH_N_FFT and not WH_HOP.
             * wh_mel_frame() peeks a whole 400 sample window and then advances the tail by only
             * 160, so when it underruns anything up to 399 samples are still sitting in the ring
             * and can never become a frame. Both simpler tests hang: an empty-ring test never
             * holds, and neither does a WH_HOP one, MEASURED as stuck after the fourth window of
             * a 30 s sample with the fifth never decoded and the run never ending. */
            int ending = 0;
            if (s_blob && s_blob_done) {
                const wh_pcm_ring *rr = wh_audio_pcm();
                ending = rr && (rr->head - rr->tail) < (uint64_t)WH_N_FFT;
            }
            if (!ending) {
                LIVE[L_STATE] = WH_LIVE_STATE_CAPTURE;
                live_flush();
                continue;
            }
            /* A recording rarely ends on a window end, and the audio after the last one is the
             * last thing said. So one more window is decoded, flush with the end, when it holds
             * audio the previous window did not: with a 5 s hop over a 30 s sample the regular
             * schedule stops at 25 s of window end and this is the one that reaches 30, the
             * window the one-boot-per-window replay has. Then the run stops. */
            if (s_blob_tail || ready <= last_end || ready < ctx->window_frames) break;
            s_blob_tail = 1;
        }

        int wrc = live_window(ctx, ready, ctrl);
        if (wrc != WH_STAGE_OK) { out = live_fault(wrc); break; }

        /* L_HOP is the advance this window achieved over the last one, which on a busy device is
         * the pipeline and on a silent one is the floor. There is no previous window to measure
         * against until the second one. */
        if (last_end && ready > last_end) LIVE[L_HOP] = (uint32_t)(ready - last_end);
        last_end = ready;
        next_due = ready + s_tune.hop;
        s_blob_limit = blob_limit(next_due, s_tune.hop, ctx->window_frames);

        LIVE[L_STATE] = WH_LIVE_STATE_CAPTURE;
        live_flush();
    }

    /* Leaving: capture off, hook off, interrupts masked again, in that order. finish() then
     * publishes the result block from the same masked, single-threaded state a replay run
     * publishes it from. */
    wh_eng_set_idle(0);
    if (!s_blob) (void)wh_pdm_stop();
    __disable_irq();

    /* Real audio only, as the in-loop assignment above. This is the value that reaches the
     * result block, and without the subtraction a live run reports the seeded columns as captured
     * frames and R_MEL_FRAMES disagrees with R_AUDIO_SAMPLES by the whole warm-up. */
    ctx->mel_frames = (uint32_t)(wh_mel_frames_ready() - (uint64_t)s_seed);

    if (out == WH_STAGE_OK) {
        LIVE[L_STATE] = timed_out ? WH_LIVE_STATE_TIMEOUT : WH_LIVE_STATE_STOPPED;
        live_flush();
    }

    /* What the result block's words mean after a live run. Every bucket app.c publishes from
     * wh_stage_ctx is a session total, because the stages accumulate with += and this loop never
     * resets them: R_STEM_CYC, R_ENC_CYC, R_DEC_CYC, R_HEAD_CYC and R_ENC_WINDOWS all describe
     * the run as a whole, which is what wh_live.h says the result block is for. R_MEL_CYC and
     * R_MEL_FRAMES are session totals too, filled by the capture loop above; the comment there
     * says which cycles R_MEL_CYC does and does not contain.
     *
     * R_TOKENS and the token buffer are the exception, and not an oversight. The buffer holds one
     * window's ids by construction, so R_TOKENS is left holding the count of the ids in it, the
     * last published window's. A session total there would name a number the buffer does not back
     * up. The per-window stream is the live ring; L_WINDOWS says how many windows there were. */
    return out;
}
