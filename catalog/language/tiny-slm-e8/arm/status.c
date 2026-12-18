/* Copyright © 2026 Analog Devices, Inc. */
#include "status.h"

static uint32_t s_status[SLM_STATUS_WORDS];

void slm_status_put(uint32_t idx, uint32_t v)
{
    if (idx < SLM_STATUS_WORDS) s_status[idx] = v;
}

uint32_t slm_status_get(uint32_t idx)
{
    return idx < SLM_STATUS_WORDS ? s_status[idx] : 0u;
}
