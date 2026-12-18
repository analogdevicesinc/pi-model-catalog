/* Copyright © 2026 Analog Devices, Inc. */
#include "e8_mem.h"

static uint8_t s_sram_arena[SLM_SRAM_ARENA_BYTES] __attribute__((section(".e8_bulk"), aligned(32)));
static uint8_t s_dtcm_arena[SLM_DTCM_ARENA_BYTES] __attribute__((aligned(32)));

static e8_arena s_sram, s_dtcm;

static void arena_bind(e8_arena *a, uint8_t *base, uint8_t *end)
{
    uintptr_t b = ((uintptr_t)base + (E8_MEM_ALIGN - 1u)) & ~(uintptr_t)(E8_MEM_ALIGN - 1u);
    a->base = (uint8_t *)b;
    a->cur  = (uint8_t *)b;
    a->end  = end;
    a->hwm  = 0;
    a->fail = 0;
}

static void *arena_alloc(e8_arena *a, size_t bytes)
{
    uintptr_t p = ((uintptr_t)a->cur + (E8_MEM_ALIGN - 1u)) & ~(uintptr_t)(E8_MEM_ALIGN - 1u);
    /* Compared in the pointer domain so a huge size cannot wrap past the check. */
    if (bytes > (size_t)(a->end - (uint8_t *)p)) { a->fail++; return 0; }
    a->cur = (uint8_t *)p + bytes;
    uint32_t used = (uint32_t)(a->cur - a->base);
    if (used > a->hwm) a->hwm = used;
    return (void *)p;
}

void e8_mem_bind(uint8_t *sram_base, uint8_t *sram_end, uint8_t *dtcm_base, uint8_t *dtcm_end)
{
    arena_bind(&s_sram, sram_base, sram_end);
    arena_bind(&s_dtcm, dtcm_base, dtcm_end);
}

int e8_mem_init(void)
{
    e8_mem_bind(s_sram_arena, s_sram_arena + sizeof s_sram_arena,
                s_dtcm_arena, s_dtcm_arena + sizeof s_dtcm_arena);
    if (s_sram.end <= s_sram.base || s_dtcm.end <= s_dtcm.base) return -1;
    return 0;
}

void e8_mem_reset(void)
{
    s_sram.cur = s_sram.base;
    s_sram.fail = 0;
    s_dtcm.cur = s_dtcm.base;
    s_dtcm.fail = 0;
}

void *e8_mem_alloc_sram(size_t bytes) { return arena_alloc(&s_sram, bytes); }
void *e8_mem_alloc_dtcm(size_t bytes) { return arena_alloc(&s_dtcm, bytes); }

uint32_t e8_mem_mark_sram(void) { return (uint32_t)(s_sram.cur - s_sram.base); }

void e8_mem_release_sram(uint32_t mark)
{
    if (mark <= (uint32_t)(s_sram.cur - s_sram.base)) s_sram.cur = s_sram.base + mark;
}

uint32_t e8_mem_hwm_sram(void)  { return s_sram.hwm; }
uint32_t e8_mem_hwm_dtcm(void)  { return s_dtcm.hwm; }
uint32_t e8_mem_free_sram(void) { return (uint32_t)(s_sram.end - s_sram.cur); }
uint32_t e8_mem_failed(void)    { return s_sram.fail + s_dtcm.fail; }
