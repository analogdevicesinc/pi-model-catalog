/* Copyright © 2026 Analog Devices, Inc. */
/* D-cache maintenance for memory with a second observer: the debug port (host) and PSRAM written
 * through the write-back XIP mapping. */
#ifndef E8_CACHE_H
#define E8_CACHE_H

#include <stddef.h>
#include <stdint.h>

void e8_cache_enable(void);

void e8_cache_clean(const void *addr, size_t bytes);
void e8_cache_invalidate(const void *addr, size_t bytes);
void e8_cache_clean_invalidate(const void *addr, size_t bytes);

/* Make `words` uint32 at `addr` visible to the debug port. */
void e8_cache_publish(volatile uint32_t *addr, uint32_t words);

#endif
