/* Copyright © 2026 Analog Devices, Inc. */
#include <RTE_Components.h>
#include CMSIS_device_header

#include "e8_cache.h"

void e8_cache_enable(void)
{
    SCB_EnableICache();
    SCB_EnableDCache();
}

void e8_cache_clean(const void *addr, size_t bytes)
{
    if (bytes) SCB_CleanDCache_by_Addr((uint32_t *)(uintptr_t)addr, (int32_t)bytes);
}

void e8_cache_invalidate(const void *addr, size_t bytes)
{
    if (bytes) SCB_InvalidateDCache_by_Addr((uint32_t *)(uintptr_t)addr, (int32_t)bytes);
}

void e8_cache_clean_invalidate(const void *addr, size_t bytes)
{
    if (bytes) SCB_CleanInvalidateDCache_by_Addr((uint32_t *)(uintptr_t)addr, (int32_t)bytes);
}

void e8_cache_publish(volatile uint32_t *addr, uint32_t words)
{
    __DSB();
    SCB_CleanDCache_by_Addr((uint32_t *)(uintptr_t)addr, (int32_t)(words * 4u));
    __DSB();
}
