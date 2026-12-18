/* Banked bump allocator. See wh_mem.h for the contract, for why the one contiguous 8 MiB SRAM
 * aperture is cut into two policy banks rather than at a hardware boundary, and for why
 * WH_BANK_PSRAM is a bank.
 *
 * Patterned on the two-arena allocator this kit was ported from, and extended to four banks
 * with an address->bank query, a span check, and the capacity guard.
 *
 * Host-compilable on purpose. Everything below is portable C; the only CMSIS dependency is the
 * include itself. Define WH_HOST_TEST and bind the banks with wh_mem_bind() to run this exact
 * allocator off-target, rather than a reimplementation of it. */
#ifndef WH_HOST_TEST
#include <RTE_Components.h>
#include CMSIS_device_header
#endif

#include "wh_mem.h"

/* Linker symbols, from a linker script that cuts the arenas itself. Absent on the host and in the
 * DK-E8 image, where the app binds every bank (wh_mem_bind) before wh_mem_init(). */
#if !defined(WH_HOST_TEST) && !defined(E8_SAMPLE_MODE)
extern uint8_t __sram0_arena_start[], __sram0_arena_limit[];
extern uint8_t __sram1_arena_start[], __sram1_arena_limit[];
extern uint8_t __dtcm_arena_start[],  __dtcm_arena_limit[];
#endif

static wh_arena s_bank[WH_BANK_COUNT];
static uint32_t s_guard_trips;      /* allocations refused by WH_SRAM_COMBINED_LIMIT alone */

/* Hardware extent of each bank, from wh_mem.h -- Not from the arena bounds. An arena is a subset of
 * its bank (SRAM0's gives up the bottom 8 KiB); the span and bank-of queries answer about the
 * silicon, because that is what a bus error is about. */
static uint32_t s_bank_base[WH_BANK_COUNT] = {
    WH_SRAM0_BASE, WH_SRAM1_BASE, WH_DTCM_BASE, WH_PSRAM_BASE
};
static uint32_t s_bank_size[WH_BANK_COUNT] = {
    WH_SRAM0_SIZE, WH_SRAM1_SIZE, WH_DTCM_SIZE, WH_PSRAM_SIZE
};

/* What wh_mem_init() expects each arena to start at, from the linker script's own contract. */
static const uint32_t s_expect_base[WH_BANK_COUNT] = {
    WH_SRAM0_BASE + WH_RESERVED_BYTES,
    WH_SRAM1_BASE,
    WH_DTCM_BASE,
    WH_PSRAM_BASE,          /* PSRAM is bound by wh_psram_bank_open(), not by the linker */
};

void wh_mem_bind(wh_bank_t bank, uint8_t *base, uint8_t *end)
{
    if ((unsigned)bank >= WH_BANK_COUNT) return;
    /* Align the base up. The linker already ALIGNs to 32, but an arena whose first allocation is
     * silently misaligned is a bug that shows up as a slow MVE load and never as a fault. */
    uintptr_t b = ((uintptr_t)base + (WH_MEM_ALIGN - 1u)) & ~(uintptr_t)(WH_MEM_ALIGN - 1u);
    s_bank[bank].base = (uint8_t *)b;
    s_bank[bank].cur  = (uint8_t *)b;
    s_bank[bank].end  = (end > (uint8_t *)b) ? end : (uint8_t *)b;
    s_bank[bank].hwm  = 0;
    s_bank[bank].fail = 0;
}

int wh_mem_init(void)
{
#ifdef E8_SAMPLE_MODE
    /* The board build places the arenas (app.c), so the banks are whatever was bound, and a bank's
     * extent is its arena: wh_mem_bank_of() and wh_mem_span_ok() then answer for these addresses.
     * The one address rule kept is the DMA one: the SRAM0 bank, the only DMA destination, stays
     * below WH_SRAM1_BASE, as it does in the layout the PSRAM DMA path was measured on. */
    s_guard_trips = 0;
    for (int b = 0; b < WH_BANK_PSRAM; b++) {
        if (s_bank[b].end <= s_bank[b].base) return -(b + 1);
        s_bank_base[b] = (uint32_t)(uintptr_t)s_bank[b].base;
        s_bank_size[b] = (uint32_t)(s_bank[b].end - s_bank[b].base);
    }
    if ((uintptr_t)s_bank[WH_BANK_SRAM0].end > WH_SRAM1_BASE) return -11;
    return 0;
#else
#ifndef WH_HOST_TEST
    wh_mem_bind(WH_BANK_SRAM0, __sram0_arena_start, __sram0_arena_limit);
    wh_mem_bind(WH_BANK_SRAM1, __sram1_arena_start, __sram1_arena_limit);
    wh_mem_bind(WH_BANK_DTCM,  __dtcm_arena_start,  __dtcm_arena_limit);
#endif
    /* WH_BANK_PSRAM stays unbound (base == cur == end == 0) until wh_psram_bank_open(). An
     * allocation from it fails and counts; it never silently succeeds against a dead window. */
    s_guard_trips = 0;

    /* The linker script and this header are two statements of the same fact. Check them against
     * each other at run time rather than trusting that whoever edited one edited the other: a
     * disagreement here is silent, and it corrupts every address the allocator hands out.
     *
     * DTCM is checked loosely (>=) because the pack's own sections are placed below the arena on
     * that region; SRAM0 and SRAM1 are exact because whisper-e8 owns their whole layout. */
    for (int b = 0; b < WH_BANK_PSRAM; b++) {
        if (s_bank[b].end <= s_bank[b].base) return -(b + 1);
    }
    if ((uintptr_t)s_bank[WH_BANK_SRAM0].base != s_expect_base[WH_BANK_SRAM0]) return -11;
    if ((uintptr_t)s_bank[WH_BANK_SRAM1].base != s_expect_base[WH_BANK_SRAM1]) return -12;
    if ((uintptr_t)s_bank[WH_BANK_DTCM].base  <  s_expect_base[WH_BANK_DTCM])  return -13;
    /* SRAM1 must not have been placed inside SRAM0's address space -- i.e. the 6/2 policy cut in
     * wh_mem.h and the one in app_mem_regions.h must agree. If they do not, the two arenas overlap
     * and the allocator hands the same bytes out twice, which presents as data that changes under
     * you rather than as a fault. It is not a pack defect: the pack is right about this part
     * (wh_mem.h 1). */
    if ((uintptr_t)s_bank[WH_BANK_SRAM1].base < WH_SRAM1_BASE) return -14;
    /* And the cut must tile the aperture: SRAM1 begins exactly where SRAM0 ends, and the pair ends
     * exactly at the measured end of the aperture. A gap is wasted silicon nobody would notice. */
    if (WH_SRAM1_BASE != WH_SRAM0_BASE + WH_SRAM0_SIZE) return -15;
    if (WH_SRAM0_SIZE + WH_SRAM1_SIZE != WH_SRAM_SIZE)  return -16;
    /* And no arena may extend past the silicon its bank is made of. The linker ASSERTs cover the
     * statically placed part; this covers the limit symbol itself, which is arithmetic in the
     * script and is exactly what a careless edit gets wrong. */
    for (int b = 0; b < WH_BANK_PSRAM; b++) {
        uintptr_t lo = s_bank_base[b], hi = lo + s_bank_size[b];
        /* -30/-31/-32; app.c already publishes -20 for a failed landing-buffer allocation and two
         * different faults sharing one R_ERROR value is a diagnosis nobody can make. */
        if ((uintptr_t)s_bank[b].base < lo || (uintptr_t)s_bank[b].end > hi) return -(30 + b);
    }
    return 0;
#endif
}

int wh_psram_bank_open(void *base, uint32_t bytes)
{
    uintptr_t lo = (uintptr_t)base, hi = lo + bytes;
    if (bytes == 0u) return -1;
    if (lo < WH_PSRAM_BASE || hi > (uintptr_t)WH_PSRAM_BASE + WH_PSRAM_SIZE || hi < lo) return -2;
    wh_mem_bind(WH_BANK_PSRAM, (uint8_t *)base, (uint8_t *)hi);
    return 0;
}

int wh_psram_online(void) { return wh_mem_bank_online(WH_BANK_PSRAM); }

int wh_mem_bank_online(wh_bank_t bank)
{
    if ((unsigned)bank >= WH_BANK_COUNT) return 0;
    return s_bank[bank].end > s_bank[bank].base;
}

/* allocation */
static uint32_t onchip_used(void)
{
    return (uint32_t)((uintptr_t)s_bank[WH_BANK_SRAM0].cur - (uintptr_t)s_bank[WH_BANK_SRAM0].base)
         + (uint32_t)((uintptr_t)s_bank[WH_BANK_SRAM1].cur - (uintptr_t)s_bank[WH_BANK_SRAM1].base);
}

uint32_t wh_mem_onchip_used(void) { return onchip_used(); }
uint32_t wh_mem_guard_trips(void) { return s_guard_trips; }

static void *bump(wh_bank_t bank, size_t bytes, size_t align)
{
    wh_arena *a = &s_bank[bank];
    uintptr_t p = ((uintptr_t)a->cur + (align - 1u)) & ~(uintptr_t)(align - 1u);

    /* Overflow-safe, and safe against an unbound bank (base == cur == end == 0): compare in the
     * pointer domain rather than by forming p + bytes, because a size large enough to wrap the
     * address space would otherwise pass and hand back a pointer into whatever is below. */
    if (bytes == 0u || p < (uintptr_t)a->cur || p > (uintptr_t)a->end ||
        bytes > (size_t)((uintptr_t)a->end - p)) {
        a->fail++;
        return 0;
    }

    /* The capacity guard. Only SRAM0/SRAM1 are counted -- DTCM is a separate physical block and
     * PSRAM is off-chip entirely. Counted before committing so a refused allocation leaves the
     * arena exactly as it was. */
    if (bank == WH_BANK_SRAM0 || bank == WH_BANK_SRAM1) {
        uint32_t after = onchip_used() + (uint32_t)((p + bytes) - (uintptr_t)a->cur);
        if (after > (uint32_t)WH_SRAM_COMBINED_LIMIT) {
            a->fail++;
            s_guard_trips++;
            return 0;
        }
    }

    a->cur = (uint8_t *)(p + bytes);
    uint32_t used = (uint32_t)((uintptr_t)a->cur - (uintptr_t)a->base);
    if (used > a->hwm) a->hwm = used;
    return (void *)p;
}

void *wh_mem_alloc_aligned(wh_bank_t bank, size_t bytes, size_t align)
{
    if ((unsigned)bank >= WH_BANK_COUNT) return 0;
    if (align < WH_MEM_ALIGN || (align & (align - 1u))) align = WH_MEM_ALIGN;
    return bump(bank, bytes, align);
}

void *wh_mem_alloc(wh_bank_t bank, size_t bytes)
{
    return wh_mem_alloc_aligned(bank, bytes, WH_MEM_ALIGN);
}

void *wh_mem_alloc_either(size_t bytes, wh_bank_t *chosen)
{
    /* SRAM0 and SRAM1 only. PSRAM is a bank but it is 20x slower to the U85's port and 460x
     * slower than SRAM to the NPU; landing there "because it fit" would be the single easiest way
     * to lose a factor of ten and never notice. Asking for PSRAM has to be deliberate. */
    wh_bank_t b = (wh_mem_free(WH_BANK_SRAM1) > wh_mem_free(WH_BANK_SRAM0))
                      ? WH_BANK_SRAM1 : WH_BANK_SRAM0;
    void *p = wh_mem_alloc(b, bytes);
    if (chosen) *chosen = b;
    return p;
}

uint32_t wh_mem_mark(wh_bank_t bank)
{
    if ((unsigned)bank >= WH_BANK_COUNT) return 0;
    return (uint32_t)((uintptr_t)s_bank[bank].cur - (uintptr_t)s_bank[bank].base);
}

void wh_mem_release(wh_bank_t bank, uint32_t mark)
{
    if ((unsigned)bank >= WH_BANK_COUNT) return;
    uint8_t *p = s_bank[bank].base + mark;
    if (p >= s_bank[bank].base && p <= s_bank[bank].cur) s_bank[bank].cur = p;
}

uint32_t wh_mem_used(wh_bank_t bank)
{
    if ((unsigned)bank >= WH_BANK_COUNT) return 0;
    return (uint32_t)((uintptr_t)s_bank[bank].cur - (uintptr_t)s_bank[bank].base);
}
uint32_t wh_mem_hwm(wh_bank_t bank)
{
    return ((unsigned)bank < WH_BANK_COUNT) ? s_bank[bank].hwm : 0;
}
uint32_t wh_mem_free(wh_bank_t bank)
{
    if ((unsigned)bank >= WH_BANK_COUNT) return 0;
    return (uint32_t)((uintptr_t)s_bank[bank].end - (uintptr_t)s_bank[bank].cur);
}
uint32_t wh_mem_capacity(wh_bank_t bank)
{
    if ((unsigned)bank >= WH_BANK_COUNT) return 0;
    return (uint32_t)((uintptr_t)s_bank[bank].end - (uintptr_t)s_bank[bank].base);
}
uint32_t wh_mem_base(wh_bank_t bank)
{
    return ((unsigned)bank < WH_BANK_COUNT) ? (uint32_t)(uintptr_t)s_bank[bank].base : 0;
}

uint32_t wh_mem_failed(void)
{
    uint32_t n = 0;
    for (int b = 0; b < WH_BANK_COUNT; b++) n += s_bank[b].fail;
    return n;
}

const char *wh_mem_bank_name(wh_bank_t bank)
{
    switch (bank) {
    case WH_BANK_SRAM0: return "sram0";
    case WH_BANK_SRAM1: return "sram1";
    case WH_BANK_DTCM:  return "dtcm";
    case WH_BANK_PSRAM: return "psram";
    default:            return "?";
    }
}

wh_bank_t wh_mem_bank_of(const void *p)
{
    uintptr_t a = (uintptr_t)p;
    for (int b = 0; b < WH_BANK_COUNT; b++) {
        if (a >= s_bank_base[b] && a < (uintptr_t)s_bank_base[b] + s_bank_size[b]) {
            return (wh_bank_t)b;
        }
    }
    return WH_BANK_COUNT;
}

int wh_mem_span_ok(const void *p, uint32_t bytes)
{
    uintptr_t lo = (uintptr_t)p, hi = lo + bytes;
    if (bytes == 0u || hi < lo) return 0;              /* zero length, or an address-space wrap */
    wh_bank_t b = wh_mem_bank_of(p);
    if (b == WH_BANK_COUNT) return 0;                  /* not in any bank at all                */
    /* The end must be in the same bank, not merely in some bank.
     *
     * Note what this does and does not mean. SRAM0 and SRAM1 are adjacent halves of one
     * aperture (wh_mem.h 1), so a span that runs off SRAM0 into SRAM1 addresses real memory and
     * would not fault -- it would just collide with whatever SRAM1 has already handed out. That is
     * the failure this catches for SRAM: double-allocation, not a bus error. For DTCM and for the
     * top of SRAM1 it is a bus error, because 0x02800000 faults (MEASURED). Either way the check
     * is the same; only the reason differs. */
    return hi <= (uintptr_t)s_bank_base[b] + s_bank_size[b];
}
