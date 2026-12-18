/* Copyright © 2026 Analog Devices, Inc. */
/* 64-bit cycle counter over DWT->CYCCNT, which wraps every 10.74 s at 400 MHz.
 *
 * A sample lower than the previous one is a wrap, so e8_time_now() must be called at least once
 * every 2^31 cycles (5.37 s). Not interrupt-safe; the firmware runs with interrupts masked.
 */
#ifndef E8_TIME_H
#define E8_TIME_H

#include <stdint.h>

#define E8_CORE_HZ 400000000u

typedef struct {
    uint32_t last;
    uint32_t high;
} e8_time_state;

void e8_time_init(void);

static inline uint64_t e8_time_extend(uint32_t raw, e8_time_state *st)
{
    if (raw < st->last) st->high++;
    st->last = raw;
    return ((uint64_t)st->high << 32) | raw;
}

uint64_t e8_time_now(void);

#endif
