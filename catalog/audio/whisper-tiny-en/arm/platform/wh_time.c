/* See wh_time.h for why the extension exists.
 *
 * Body copied from a silicon-proven original, symbol prefix changed and
 * wh_time_delay_us() added. */
#include <RTE_Components.h>
#include CMSIS_device_header

#include "wh_time.h"

static wh_time_state s_time;

void wh_time_init(void)
{
    CoreDebug->DEMCR |= CoreDebug_DEMCR_TRCENA_Msk;
#ifdef E8_SAMPLE_MODE
    /* The board support started the counter and times the whole run with it; it keeps counting. */
    s_time.last = DWT->CYCCNT;
#else
    DWT->CYCCNT = 0;
    s_time.last = 0;
#endif
    DWT->CTRL |= DWT_CTRL_CYCCNTENA_Msk;
    s_time.high = 0;
}

uint64_t wh_time_now(void)
{
    return wh_time_extend(DWT->CYCCNT, &s_time);
}

void wh_time_delay_us(uint32_t us)
{
    /* Reads the raw counter and compares deltas in 32-bit arithmetic. That is correct across a
     * wrap for any delay shorter than 2^32 cycles and, unlike wh_time_now(), it does not disturb
     * the extension state -- a delay called from a bring-up path must not be able to consume the
     * one wrap observation that a concurrently-running timed region depends on. */
    /* Chunked at 1 ms. `us * 400` overflows uint32 above 10,737,418 us, and a delay of 11 s would
     * otherwise return almost immediately -- the exact shape of bug this file exists to prevent,
     * one level down. The bring-up sequences that use this ask for milliseconds, so the chunking
     * costs nothing they can measure. */
    while (us) {
        uint32_t chunk = (us > 1000u) ? 1000u : us;
        const uint32_t target = chunk * (WH_CORE_HZ / 1000000u);
        const uint32_t t0 = DWT->CYCCNT;
        while ((uint32_t)(DWT->CYCCNT - t0) < target) { __NOP(); }
        us -= chunk;
    }
}
