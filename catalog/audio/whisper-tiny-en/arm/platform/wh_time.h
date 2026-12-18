/* Wrap-extending 64-bit cycle counter, the one permitted time source in this kit.
 *
 * FROZEN INTERFACE. Adapted from a silicon-proven original; the changes are the symbol prefix and
 * the addition of wh_time_us().
 *
 * DWT->CYCCNT is 32 bits and wraps every 2^32 / 400e6 = 10.74 s. The
 * ordinary embedded idiom
 *     uint64_t t0 = now(); ...work...; total += now() - t0;
 * does not produce a small negative number across a wrap, it produces ~1.8e19 -- a bucket that
 * looks like 1.5 billion years and is obviously wrong, but only if somebody looks. Whisper's own
 * spans make it likely: a 30 s encoder window is MEASURED at 815.3 ms, a full sliding-window
 * session runs for minutes, and the PSRAM staging phase for a ~56 MB image is minutes long.
 * Each of those spans more than one wrap.
 *
 * The extension is a pure function of (raw, state), so a host build can drive it with a synthetic
 * wrapping sequence and check monotonicity across several wraps with no device involved.
 *
 * Correctness precondition: wh_time_now() must be called at least once per 2^31 cycles (5.37 s) or
 * a wrap is missed and time jumps backwards by 2^32. Two places in this design can violate that if
 * written carelessly and both are called out where they live:
 *   - stage_rx_run()'s receive loop  -- it calls wh_time_now() every iteration, deliberately.
 *   - a single NPU invocation        -- at 400 MHz a 5.37 s command stream is 2.1 Gcycle, ~13x the
 *                                       whole MEASURED 30 s encoder. No single graph comes close.
 *
 * Not interrupt safe. This image runs with interrupts masked during timed regions. Documented
 * rather than paid for: a critical section around a counter read that happens thousands of times
 * per token would itself be a measurable fraction of what it measures.
 */
#ifndef WH_TIME_H
#define WH_TIME_H

#include <stdint.h>

/* DWT-confirmed on this silicon (the E8 M55-HP DSP benchmark). MEASURED. */
#define WH_CORE_HZ 400000000u

/* Software half of the extended counter. Exposed so a host test can own an instance. */
typedef struct {
    uint32_t last;   /* last raw CYCCNT observed */
    uint32_t high;   /* wrap count */
} wh_time_state;

/* Enable TRCENA + CYCCNT, zero both halves. Call once, before anything else is timed. */
void wh_time_init(void);

/* Extend one raw 32-bit sample. A sample lower than the previous one is a wrap: CYCCNT only ever
 * counts up while enabled, so "decreased" and "wrapped" are the same event. Pure -- no globals. */
static inline uint64_t wh_time_extend(uint32_t raw, wh_time_state *st)
{
    if (raw < st->last) st->high++;
    st->last = raw;
    return ((uint64_t)st->high << 32) | raw;
}

/* The extended counter. Monotonic for as long as it is polled inside every 2^31 cycles. */
uint64_t wh_time_now(void);

static inline uint32_t wh_time_ms(uint64_t cycles) { return (uint32_t)(cycles / (WH_CORE_HZ / 1000u)); }
static inline uint32_t wh_time_us(uint64_t cycles) { return (uint32_t)(cycles / (WH_CORE_HZ / 1000000u)); }

/* Busy-wait. Only for bring-up sequences (reset pulses); never inside a timed region. */
void wh_time_delay_us(uint32_t us);

#endif /* WH_TIME_H */
