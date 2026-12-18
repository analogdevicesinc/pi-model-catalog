/* wh_gate: the live voice-activity gate, as arithmetic and nothing else.
 *
 * This header holds no state, touches no peripheral and reads no clock. Every function is
 * `static inline`, every buffer is the caller's, and the only include is <stdint.h>, so the same
 * text compiles on a host machine and can be checked there against a reference, as
 * arm/app/wh_head_select.h can. A gate inside wh_live.c could only be checked on silicon, and
 * what it decides is whether a window
 * is transcribed at all.
 *
 * 1. What the signal is, and why the threshold is relative
 *
 * The front end records one int32 per mel frame: the sum of that column's 80 int8 bins as they
 * stand in the ring (wh_mel.h). Under WH_MEL_CLAMP_WINDOW the quantiser is
 * q = saturate_int8(rint(31.75 * max(x, gmax - 8) + 127)) with nothing dividing by gmax, so the
 * sum is an absolute log-power meter:
 *
 *     mean log10 mel power = (S / 80 - 127) / 31.75      one decade of mean power = 2,540 units
 *
 * A fixed threshold of -6,080, which is pre_post.c's mean floor of -76 LSB written as a sum
 * (wh_mel.h), is right on the replay path: LibriSpeech is the corpus the floor was calibrated on
 * and its silence is digital zero. On the microphone it is a sound-pressure threshold pointed at
 * audio some 45 to 50 dB quieter than that corpus, and it rejects every window: 22 windows that
 * transcribed correctly off the board's own mics all published LR_SPEECH = 0 (MEASURED).
 * [PROJ] from a numpy model of wh_mel.c's quantiser: LibriSpeech attenuated to
 * a peak of 67 LSB, about what that microphone delivers at the shipped gain, clears -6,080 on 0 of
 * 1,000 frames.
 *
 * So the threshold is built from the window's own floor instead:
 *
 *     T = max(p10 + margin, absolute_floor)      frame f is speech iff S_f > T
 *
 * p10 is the 10th percentile of the window's frame sums, which is the room, and the margin is how
 * far above the room a frame has to sit to count. [PROJ] on the same model, pure Gaussian noise at
 * 1, 2 and 4 LSB gives max - p10 of 88, 484 and 640 and p90 - p10 of 43, 176 and 336, while
 * speech at a 67 LSB peak gives 86 frames above p10 + 1,905 and read speech at 10x that gives
 * 774. The default margin of 1,905 (0.75 decade of mean power) is three times the noisiest
 * still-room excursion and well under the speech separation, in a quantity that moves with the
 * room rather than with the microphone gain.
 *
 * The absolute term is kept because a relative gate alone cannot tell a fan switching on from
 * speech: 7.5 dB above the floor is both. Once a room's levels are known, T_ABS pins a floor from
 * evidence. It defaults to WH_GATE_SUM_MIN, which is below the smallest sum an 80-bin int8 column
 * can produce, so by default it decides nothing.
 *
 * 2. The percentile estimator is an exact integer definition
 *
 * Sorting 1,000 int32 per window for three percentiles is work nobody needs, and a floating point
 * estimator would put the gate's answer at the mercy of which machine evaluated it. So:
 *
 *   bucket     b(S) = (S - WH_GATE_SUM_MIN) >> 7, clamped to 0 .. 159. 160 buckets of width 128
 *              cover the whole reachable range [-10,240, 10,240). 128 sum units is 0.05 decade of
 *              mean power, i.e. 1/15 of the default margin.
 *   rank       ceil(q * n), spelled in integers: (n + 9) / 10, (n + 1) / 2, (9n + 9) / 10.
 *   percentile the lower edge b * 128 + WH_GATE_SUM_MIN of the first bucket at which the
 *              cumulative count reaches that rank.
 *
 * Counting in increasing bucket order means that bucket is the one holding the rank-th smallest
 * sum, so the estimate is that value floored to its bucket edge and never more than 127 units
 * (0.05 decade) below it. Reading the rank-th element of the sorted array and flooring it to its
 * bucket edge gives the same value, so the definition does not depend on this loop or on the
 * machine that runs it.
 *
 * Counts are uint16 because a window is at most WH_MEL_LIVE_MIRROR_FRAMES = 1,000 frames and 320 B
 * of scratch is cheaper than 640. wh_gate_run() refuses n above WH_GATE_MAX_FRAMES rather than
 * wrapping a count.
 *
 * 3. Cost
 *
 * Two passes over n int32 and one 160-entry scan: [PROJ] about 17k cycles at n = 1,000 on the M55
 * at 400 MHz, plus 2k for the 4,000 B the caller copies out of the mel ring first, so about 50 us
 * against the MEASURED 2,376.9 ms a decoded window costs. A per-frame wh_mel_frame_energy() loop
 * costs 0.4 ms on a silent window instead, because each call does a uint64 modulo, which on this
 * core is a libgcc __aeabi_uldivmod.
 *
 * The record publishes LR_G_CYC, the DWT delta spent here, so the estimate above is checked on
 * every window rather than quoted forever.
 */
#ifndef WH_GATE_H
#define WH_GATE_H

#include <stdint.h>

/* The reachable range of a frame sum. An 80-bin column of int8 spans -10,240 .. 10,160, and
 * WH_GATE_SUM_MAX is rounded up to 10,240 so the histogram covers exactly 160 buckets of 128. */
#define WH_GATE_SUM_MIN       (-10240)
#define WH_GATE_SUM_MAX       10240
#define WH_GATE_HIST_SHIFT    7u
#define WH_GATE_HIST_BUCKETS  160u

/* The widest window this estimator will take, bounded by the uint16 histogram counts. */
#define WH_GATE_MAX_FRAMES    65535u

/* The margin is a distance in sum units, so it can never need more than the full span. */
#define WH_GATE_MARGIN_MAX    20480u

#define WH_GATE_OK      0
#define WH_GATE_E_ARG  (-1)

_Static_assert((uint32_t)(WH_GATE_SUM_MAX - WH_GATE_SUM_MIN) ==
               (WH_GATE_HIST_BUCKETS << WH_GATE_HIST_SHIFT),
               "the histogram does not cover the reachable range of a frame sum exactly");
_Static_assert(WH_GATE_MARGIN_MAX == (uint32_t)(WH_GATE_SUM_MAX - WH_GATE_SUM_MIN),
               "the margin cannot exceed the span it is measured in");

/* What one window's frame sums came to, and the verdict that follows from them. Published per
 * record (wh_live.h LR_G_*), so a reader can see why a window was kept or dropped without having
 * to re-run anything. */
typedef struct {
    int32_t  min;      /* smallest frame sum in the window                                      */
    int32_t  p10;      /* 10th percentile, the window's own floor (section 2)                   */
    int32_t  p50;      /* median                                                                */
    int32_t  p90;      /* 90th percentile                                                       */
    int32_t  max;      /* largest frame sum                                                     */
    int32_t  thresh;   /* the threshold this window was judged against                          */
    uint32_t above;    /* frames whose sum is strictly above `thresh`                           */
    uint32_t last;     /* index of the last such frame; 0 when `above` is 0, which is why the
                        * speech length is `above ? last + 1 : 0` and never `last + 1`.         */
} wh_gate_stats;

/* Which bucket a sum falls in. Clamped at both ends rather than shifted: a right shift of a
 * negative int is implementation defined, and a sum outside the range would index off the array
 * either way. */
static inline uint32_t wh_gate_bucket(int32_t sum)
{
    if (sum <= WH_GATE_SUM_MIN) return 0u;
    if (sum >= WH_GATE_SUM_MAX) return WH_GATE_HIST_BUCKETS - 1u;
    return (uint32_t)(sum - WH_GATE_SUM_MIN) >> WH_GATE_HIST_SHIFT;
}

/* The lower edge of a bucket, which is what a percentile reports. */
static inline int32_t wh_gate_edge(uint32_t bucket)
{
    return WH_GATE_SUM_MIN + (int32_t)(bucket << WH_GATE_HIST_SHIFT);
}

/* ceil(q * n) for q = 0.1, 0.5 and 0.9, in integers. n >= 1 gives rank >= 1. */
static inline uint32_t wh_gate_rank10(uint32_t n) { return (n + 9u) / 10u; }
static inline uint32_t wh_gate_rank50(uint32_t n) { return (n + 1u) / 2u; }
static inline uint32_t wh_gate_rank90(uint32_t n) { return (9u * n + 9u) / 10u; }

/* The first bucket at which the cumulative count reaches `rank`, as its lower edge. `rank` is
 * clamped into 1 .. n by the caller, so the fall-through is unreachable for a histogram that
 * holds n entries; it returns the top edge rather than reading past the array. */
static inline int32_t wh_gate_percentile(const uint16_t *hist, uint32_t rank)
{
    uint32_t cum = 0u;
    for (uint32_t b = 0u; b < WH_GATE_HIST_BUCKETS; b++) {
        cum += hist[b];
        if (cum >= rank) return wh_gate_edge(b);
    }
    return wh_gate_edge(WH_GATE_HIST_BUCKETS - 1u);
}

/* T = max(p10 + margin, abs_floor), with margin 0 meaning "no relative term" and an abs_floor of
 * WH_GATE_SUM_MIN meaning "no absolute term". Both off is a threshold of WH_GATE_SUM_MIN, which
 * every frame is above, i.e. the gate is open: that is the same value WH_LIVE_C_GATE_OFF asks for,
 * so the A/B switch and the tuning agree by construction.
 *
 * No overflow: p10 is at most 10,112 (the top bucket's edge), the margin at most 20,480. */
static inline int32_t wh_gate_threshold(int32_t p10, int32_t abs_floor, uint32_t margin)
{
    int32_t rel = (margin != 0u) ? (p10 + (int32_t)margin) : (int32_t)WH_GATE_SUM_MIN;
    return (rel > abs_floor) ? rel : abs_floor;
}

/* The whole gate over one window's frame sums.
 *
 *   sums   n frame sums, oldest first, as wh_mel_frame_energies() copies them out of the ring
 *   hist   WH_GATE_HIST_BUCKETS uint16 of caller scratch, zeroed here, not read on entry
 *   out    the statistics and the verdict
 *
 * The caller decides what to do with the verdict: wh_live.c decodes the window when
 * out->above >= min_frames. Returns WH_GATE_OK or WH_GATE_E_ARG; on E_ARG nothing is written. */
static inline int wh_gate_run(const int32_t *sums, uint32_t n, int32_t abs_floor, uint32_t margin,
                              uint16_t *hist, wh_gate_stats *out)
{
    if (!sums || !hist || !out) return WH_GATE_E_ARG;
    if (n == 0u || n > WH_GATE_MAX_FRAMES) return WH_GATE_E_ARG;
    if (margin > WH_GATE_MARGIN_MAX) return WH_GATE_E_ARG;

    for (uint32_t b = 0u; b < WH_GATE_HIST_BUCKETS; b++) hist[b] = 0u;

    int32_t lo = sums[0], hi = sums[0];
    for (uint32_t f = 0u; f < n; f++) {
        const int32_t s = sums[f];
        if (s < lo) lo = s;
        if (s > hi) hi = s;
        hist[wh_gate_bucket(s)]++;
    }

    out->min = lo;
    out->max = hi;
    out->p10 = wh_gate_percentile(hist, wh_gate_rank10(n));
    out->p50 = wh_gate_percentile(hist, wh_gate_rank50(n));
    out->p90 = wh_gate_percentile(hist, wh_gate_rank90(n));
    out->thresh = wh_gate_threshold(out->p10, abs_floor, margin);

    uint32_t above = 0u, last = 0u;
    for (uint32_t f = 0u; f < n; f++) {
        if (sums[f] > out->thresh) { above++; last = f; }
    }
    out->above = above;
    out->last  = last;
    return WH_GATE_OK;
}

/* The speech length the decoder's step cap reads (wh_stage_ctx.speech_frames): 1 + the index of
 * the last frame above the threshold, or 0 when there was none. Written once, here, so the two
 * places that need it cannot spell it differently. */
static inline uint32_t wh_gate_speech_frames(const wh_gate_stats *g)
{
    return (g && g->above) ? g->last + 1u : 0u;
}

/* Frames of sums[from, n) strictly above `thresh`, and in *first the index of the first of them
 * (n when there is none). Live mode asks this of the frames no decoded window has covered yet:
 * the whole-window verdict above says only that a window holds speech, and a window whose speech
 * was all transcribed by the window before it holds speech for ten seconds after the room goes
 * quiet. */
static inline uint32_t wh_gate_above_from(const int32_t *sums, uint32_t n, uint32_t from,
                                          int32_t thresh, uint32_t *first)
{
    uint32_t above = 0u, at = n;
    for (uint32_t f = from; f < n; f++) {
        if (sums[f] > thresh) {
            if (above == 0u) at = f;
            above++;
        }
    }
    if (first) *first = at;
    return above;
}

#endif /* WH_GATE_H */
