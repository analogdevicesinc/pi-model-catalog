/* Copyright © 2026 Analog Devices, Inc. */
/* Two bump allocators: SLM_SRAM_ARENA_BYTES of on-chip SRAM and SLM_DTCM_ARENA_BYTES of DTCM.
 *
 * Every allocation is 32-byte aligned (the M55 D-cache line). Nothing is freed except the staging
 * landing buffer (mark and release). A release does not lower the high-water mark. The SRAM arena
 * sits in .e8_bulk, which the image places in on-chip SRAM and zeroes at boot; the DTCM arena is
 * ordinary .bss.
 */
#ifndef E8_MEM_H
#define E8_MEM_H

#include <stddef.h>
#include <stdint.h>

#define E8_MEM_ALIGN 32u

/* The KV cache, the int4 head and the U85 arena; the PSRAM landing buffer before them. */
#define SLM_SRAM_ARENA_BYTES 0x00280000u   /* 2.5 MiB */
/* The int8 dense core, norms, activations, logits and the RoPE table. */
#define SLM_DTCM_ARENA_BYTES 0x000BC400u   /* 753 KiB */

typedef struct {
    uint8_t *base, *cur, *end;
    uint32_t hwm;
    uint32_t fail;
} e8_arena;

/* Bind both arenas to their buffers. Returns -1 if either is empty. */
int e8_mem_init(void);
void e8_mem_bind(uint8_t *sram_base, uint8_t *sram_end, uint8_t *dtcm_base, uint8_t *dtcm_end);
void e8_mem_reset(void);

void *e8_mem_alloc_sram(size_t bytes);
void *e8_mem_alloc_dtcm(size_t bytes);

uint32_t e8_mem_mark_sram(void);
void     e8_mem_release_sram(uint32_t mark);

uint32_t e8_mem_hwm_sram(void);
uint32_t e8_mem_hwm_dtcm(void);
uint32_t e8_mem_free_sram(void);
uint32_t e8_mem_failed(void);

#endif
