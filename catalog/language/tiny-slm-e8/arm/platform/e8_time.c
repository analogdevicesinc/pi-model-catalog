/* Copyright © 2026 Analog Devices, Inc. */
#include <RTE_Components.h>
#include CMSIS_device_header

#include "e8_time.h"

static e8_time_state s_time;

/* The counter is left running where it is: board_init() started it, and the board's own count
 * of the run (the mailbox's cpu_cycles_total) reads it too. */
void e8_time_init(void)
{
    CoreDebug->DEMCR |= CoreDebug_DEMCR_TRCENA_Msk;
    DWT->CTRL |= DWT_CTRL_CYCCNTENA_Msk;
    s_time.last = DWT->CYCCNT;
    s_time.high = 0;
}

uint64_t e8_time_now(void)
{
    return e8_time_extend(DWT->CYCCNT, &s_time);
}
