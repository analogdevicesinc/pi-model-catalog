/* PSRAM -> SRAM weight streamer, and the double buffer over it.
 *
 * See wh_mem.h section 3 for the contract and the MEASURED numbers that fix the burst
 * configuration. Derived from the OSPI0 DMA sweep on this silicon, the
 * engine that produced the MEASURED 130.0 MB/s read and 148.0 MB/s write figures; wh_mem.h
 * section 3 lists the three deliberate changes from it.
 *
 * The cache discipline, in full. This is the part that is silently wrong if it is wrong.
 * Three masters touch these bytes and none of them snoop each other: the M55's L1 D-cache, the DMA
 * controller, and the NPU. The MPU maps OSPI0 XIP as Normal write-back read/write-allocate
 * and SRAM as Normal write-through (vendor mpu.c; the live attributes are published every run in
 * R_MPU_ATTR, so this paragraph does not have to be taken on faith).
 *
 *   Source, before the transfer: must be clean in the CPU's cache, or the DMA reads stale PSRAM
 *     while the current bytes sit in a dirty line. The pack's own driver does this for us --
 *     DMA_Start() calls DMA_CleanDCache() over the source range for a mem-to-mem transfer
 *     (Driver_DMA.c:274-286, :587). It is inside the transfer we time, and it is real: 8,192 line
 *     operations for a 256 KiB granule. We do not repeat it.
 *
 *   Destination, before the transfer: must have no dirty lines, or a later eviction lands on top of
 *     bytes the DMA already wrote. The driver invalidates the destination here (:281, :590), which
 *     discards a dirty line rather than writing it back -- harmless for a pure destination buffer,
 *     but it is a discard, not a write-back. We clean first anyway. On write-through SRAM that is
 *     nearly free, and the alternative is depending on an MPU attribute this image does not own.
 *
 *   Destination, after the last beat: must be invalidated, and this one nothing else does. The
 *     driver's invalidate happens before the transfer starts, so any line the CPU speculatively
 *     filled from the destination range while the DMA was running is stale and would be read in
 *     preference to what arrived. wh_stream_wait() invalidates exactly once, after completion, and
 *     only on the success path -- invalidating a range the transfer never wrote would throw away
 *     whatever was legitimately there.
 *
 *   Never in wh_stream_poll(). Poll is called in a loop; the invalidate has to happen once, and
 *     after the final beat. That is why poll reports and wait completes.
 *
 * What wh_stream_cycles() actually measures -- state it, because a rate is computed from it
 * The timed region is exactly [before DMA->Start(), after the completion poll]. That is the same
 * boundary that sweep used, deliberately, so a rate derived from
 * wh_stream_bytes()/wh_stream_cycles() is directly comparable with the MEASURED 130.0 MB/s read /
 * 148.0 MB/s write it MEASURED. Comparability is the whole reason
 * the boundary is where it is.
 *
 * It therefore includes the driver's own work inside DMA->Start(): microcode generation, the clean
 * of the source and the invalidate of the destination (Driver_DMA.c:584-588) -- roughly 8,192 line
 * operations each for a 256 KiB granule.
 *
 * It excludes this file's two extra cache operations: wh_cache_clean(dst) before s_t0, and
 * wh_cache_invalidate(dst) after t1. Those are real costs the streamer pays on every granule and
 * they are not in the published number. So:
 *
 *   wh_stream_cycles()  ->  compare against 130.0 MB/s. Do not call it the streamer's throughput.
 *   end-to-end cost     ->  time the wh_dbuf_fetch()/wh_dbuf_ready() pair from the caller.
 *
 * The self-test's rate gate (wh_selftest.c, WH_ST_MIN_PSRAM_KBPS) uses the first definition on
 * purpose: its job is to ask whether this board reproduces the MEASURED number, and a gate that
 * silently measured something else would fail on a healthy board or pass on a slow one.
 *
 * Interrupts
 * This driver signals completion only through its IRQ callback -- there is no user-visible "done"
 * bit -- so a transfer cannot complete with PRIMASK set. app.c runs with interrupts masked
 * (wh_time.h explains why). wh_stream_begin() therefore unmasks around the transfer and
 * wh_stream_wait() restores the caller's PRIMASK after accounting. Explicitly, because the pack
 * does it implicitly anyway: DMA_Start() and DMA_GetStatus() both end in an unconditional
 * __enable_irq(). An image that thought it stayed masked across a DMA was already wrong; this makes
 * the window bounded and visible instead.
 */
#include "wh_mem.h"
#include "wh_cache.h"
#include "wh_time.h"

#ifndef WH_HAVE_DMA
#define WH_HAVE_DMA 1
#endif

/* Statistics are kept in both builds so the result block always has the fields, and they are
 * always zero when there was no streamer. */
static uint64_t s_bytes, s_cycles, s_stall_cycles;
static uint32_t s_transfers, s_stalls;
static int32_t  s_drv_rc;
static uint32_t s_progress;

uint64_t wh_stream_bytes(void)        { return s_bytes; }
uint64_t wh_stream_cycles(void)       { return s_cycles; }
uint32_t wh_stream_transfers(void)    { return s_transfers; }
uint64_t wh_stream_stall_cycles(void) { return s_stall_cycles; }
uint32_t wh_stream_stalls(void)       { return s_stalls; }
int32_t  wh_stream_last_driver_rc(void) { return s_drv_rc; }
uint32_t wh_stream_last_progress(void)  { return s_progress; }
void     wh_stream_reset_stats(void)
{
    s_bytes = s_cycles = s_stall_cycles = 0;
    s_transfers = s_stalls = 0;
}

#if !WH_HAVE_DMA

int  wh_stream_init(void)      { return WH_STREAM_E_UNSUPPORTED; }
void wh_stream_deinit(void)    { }
int  wh_stream_available(void) { return 0; }
int  wh_stream_begin(void *dst, const void *src, uint32_t bytes)
{
    (void)dst; (void)src; (void)bytes;
    return WH_STREAM_E_UNSUPPORTED;
}
int  wh_stream_poll(void)      { return WH_STREAM_E_UNSUPPORTED; }
int  wh_stream_wait(void)      { return WH_STREAM_E_UNSUPPORTED; }

#else  /* WH_HAVE_DMA */

#include <string.h>
#include <RTE_Components.h>
#include CMSIS_device_header
#include "Driver_DMA.h"

extern ARM_DRIVER_DMA Driver_DMA0;               /* the GLOBAL DMA at 0x49080000/0x490A0000.
                                                  * DMA1 is M55-HP-core-local and is not the
                                                  * master that reached PSRAM in that sweep. */
static ARM_DRIVER_DMA *const DMA = &Driver_DMA0;

static volatile uint32_t g_dma_event;
static void dma_cb(uint32_t event, int8_t peri_num) { (void)peri_num; g_dma_event |= event; }

static DMA_Handle_Type s_handle;
static int             s_ready;      /* Allocate() succeeded and the handle is live */
static int             s_inflight;
static void           *s_dst;
static uint32_t        s_len;
static uint64_t        s_t0;
static uint64_t        s_deadline;   /* absolute cycle count past which we stop waiting */
static uint32_t        s_saved_primask;

int wh_stream_available(void) { return s_ready; }

int wh_stream_init(void)
{
    if (s_ready) return 0;
    ARM_DMA_CAPABILITIES cap = DMA->GetCapabilities();
    if (!cap.mem_to_mem) return WH_STREAM_E_INIT;
    s_drv_rc = DMA->Initialize();
    if (s_drv_rc != ARM_DRIVER_OK) return WH_STREAM_E_INIT;
    s_drv_rc = DMA->PowerControl(ARM_POWER_FULL);
    if (s_drv_rc != ARM_DRIVER_OK) return WH_STREAM_E_INIT;
    /* Allocated once. The sweep allocated per transfer so its timing could exclude the cost;
     * a streamer that pays it ~40 times per encoder layer would be measuring the driver. */
    s_drv_rc = DMA->Allocate(&s_handle);
    if (s_drv_rc != ARM_DRIVER_OK) return WH_STREAM_E_INIT;
    s_ready = 1;
    s_inflight = 0;
    return 0;
}

void wh_stream_deinit(void)
{
    if (!s_ready) return;
    if (s_inflight) { DMA->Stop(&s_handle); s_inflight = 0; }
    DMA->DeAllocate(&s_handle);
    DMA->PowerControl(ARM_POWER_OFF);
    DMA->Uninitialize();
    s_ready = 0;
}

/* A generous but finite deadline, in cycles, for `bytes`. The floor rate is 8 MB/s -- sixteen times
 * slower than the MEASURED 130.0 MB/s and slower than the slowest configuration in the whole
 * sweep grid (21.0 MB/s at 4 B transactions) -- plus a fixed 2 ms for the driver's own cache
 * maintenance and microcode generation. Anything past it is a stopped controller, not impatience.
 *
 * A cycle deadline, not an iteration count: an iteration count means a different
 * timeout at every optimisation level and says nothing about how long it actually waited. */
static uint64_t deadline_for(uint32_t bytes)
{
    const uint64_t floor_cyc_per_byte = (uint64_t)WH_CORE_HZ / 8000000u;   /* 50 cyc/B at 8 MB/s */
    return (uint64_t)bytes * floor_cyc_per_byte + (uint64_t)WH_CORE_HZ / 500u;
}

int wh_stream_begin(void *dst, const void *src, uint32_t bytes)
{
    if (!s_ready)   return WH_STREAM_E_UNSUPPORTED;
    if (s_inflight) return WH_STREAM_E_BUSY;
    if (bytes == 0u) return WH_STREAM_E_ARG;

    /* The alignment rejection. Driver_DMA.c:238 walks burst_size down until (src|dst|len) fits it,
     * silently, and a 4-byte-aligned transfer therefore runs at the MEASURED 96.6 MB/s instead of
     * 130.0 with nothing anywhere reporting a demotion. Refusing is the only way the configuration
     * this kit publishes is the configuration that ran. */
    if ((uintptr_t)dst & (WH_DMA_ALIGN - 1u))                return WH_STREAM_E_ARG;
    if ((uintptr_t)src & (WH_STREAM_MIN_ALIGN - 1u))         return WH_STREAM_E_ARG;
    if (bytes & (WH_STREAM_MIN_ALIGN - 1u))                  return WH_STREAM_E_ARG;

    /* The destination has to be on-chip, and it has to fit in one bank. Streaming PSRAM -> PSRAM
     * would run at the OSPI0 interface's rate twice over and is never what the caller meant; and a
     * destination that runs off the end of SRAM0 crosses into SRAM1, which the SWD measurement
     * says is real memory rather than nothing. It is refused anyway: SRAM0 and SRAM1 are separate
     * allocation domains, so a transfer that straddles the seam writes over bytes SRAM1's arena
     * believes are its own to hand out. */
    if (!wh_mem_is_onchip(dst))       return WH_STREAM_E_ARG;
    if (!wh_mem_span_ok(dst, bytes))  return WH_STREAM_E_ARG;
    /* The source may be PSRAM, SRAM or DTCM (all banks, so wh_mem_span_ok covers them including the
     * end address) or MRAM, which is not a bank and is checked here. A source span that runs off
     * the end of its memory is rejected for the same reason the destination is. */
    if (!wh_mem_span_ok(src, bytes) &&
        !((uintptr_t)src >= WH_MRAM_BASE &&
          (uintptr_t)src + bytes <= (uintptr_t)WH_MRAM_BASE + WH_MRAM_SIZE)) {
        return WH_STREAM_E_ARG;
    }

    /* Clean the destination before the DMA writes it -- see the banner. The driver invalidates it,
     * which discards a dirty line rather than writing it back; that is fine for a pure destination
     * and wrong for anything else, and depending on the caller to have meant "pure destination" is
     * not a discipline. */
    wh_cache_clean(dst, bytes);

    ARM_DMA_PARAMS p;
    memset(&p, 0, sizeof p);
    p.peri_reqno   = -1;                       /* mem-to-mem: no peripheral handshake            */
    p.dir          = ARM_DMA_MEM_TO_MEM;
    p.burst_len    = WH_STREAM_BURST_LEN;      /* 8                                              */
    p.burst_size   = (ARM_DMA_BS_Type)WH_STREAM_BURST_SIZE;   /* BS_BYTE_8 -> 64 B transactions  */
    p.src_addr     = src;
    p.dst_addr     = dst;
    p.num_bytes    = bytes;
    p.irq_priority = 0;
    p.cb_event     = dma_cb;

    /* Completion arrives only through the IRQ. Unmask deliberately and restore in wait(). */
    s_saved_primask = __get_PRIMASK();
    g_dma_event = 0;
    s_progress  = 0;
    __enable_irq();

    s_t0 = wh_time_now();
    s_drv_rc = DMA->Start(&s_handle, &p);
    if (s_drv_rc != ARM_DRIVER_OK) {
        __set_PRIMASK(s_saved_primask);
        return WH_STREAM_E_CONFIG;
    }

    s_inflight = 1;
    s_dst      = dst;
    s_len      = bytes;
    s_deadline = s_t0 + deadline_for(bytes);
    return 0;
}

int wh_stream_poll(void)
{
    if (!s_ready)    return WH_STREAM_E_UNSUPPORTED;
    if (!s_inflight) return WH_STREAM_IDLE;
    uint32_t ev = g_dma_event;
    if (ev & ARM_DMA_EVENT_ABORT)    return WH_STREAM_E_ABORT;
    if (ev & ARM_DMA_EVENT_COMPLETE) return WH_STREAM_DONE;
    /* Deliberately does not invalidate the destination and does not clear s_inflight. The
     * invalidate must happen exactly once and after the last beat, so only wait() completes. */
    return WH_STREAM_BUSY;
}

int wh_stream_wait(void)
{
    if (!s_ready)    return WH_STREAM_E_UNSUPPORTED;
    if (!s_inflight) return 0;

    /* Bounded poll, not WFI. At 256 KiB / 130 MB/s a granule is ~2 ms; an interrupt round trip is a
     * measurable fraction of the smaller transfers, and the whole point of the design is that the
     * CPU has nothing better to do here -- the U85 is busy. wh_time_now() is called every iteration,
     * which also satisfies wh_time.h's "sample at least once per 2^31 cycles" precondition for the
     * duration of the wait. */
    const uint32_t done_mask = ARM_DMA_EVENT_COMPLETE | ARM_DMA_EVENT_ABORT;
    uint64_t w0 = wh_time_now();
    int      blocked = !(g_dma_event & done_mask);
    int      timed_out = 0;

    while (!(g_dma_event & done_mask)) {
        if (wh_time_now() > s_deadline) { timed_out = 1; break; }
    }
    uint64_t t1 = wh_time_now();

    if (timed_out) {
        /* Ask the controller how far it got before giving up on it. Zero means it never started
         * (a configuration or clock problem); a partial count means it stalled mid-transfer (a bus
         * or memory problem). Those two send you to different parts of the board. */
        uint32_t moved = 0;
        if (DMA->GetStatus(&s_handle, &moved) == ARM_DRIVER_OK) s_progress = moved;
        DMA->Stop(&s_handle);
        s_inflight = 0;
        s_stall_cycles += (t1 - w0);
        if (blocked) s_stalls++;
        __set_PRIMASK(s_saved_primask);
        return WH_STREAM_E_TIMEOUT;
    }

    int rc = (g_dma_event & ARM_DMA_EVENT_ABORT) ? WH_STREAM_E_ABORT : 0;
    s_inflight = 0;

    if (rc == 0) {
        /* Invalidate after the last beat, and once. The DMA does not snoop L1, and the driver's
         * own invalidate happened before the transfer, so any line the CPU speculatively
         * filled while it was in flight is stale. */
        wh_cache_invalidate(s_dst, s_len);
        s_bytes  += s_len;
        s_cycles += (t1 - s_t0);
        s_transfers++;
        if (blocked) { s_stalls++; s_stall_cycles += (t1 - w0); }
    }
    __set_PRIMASK(s_saved_primask);
    return rc;
}

#endif /* WH_HAVE_DMA */

/* Double buffer. Built on the API above and therefore identical in both configurations -- it just
 * fails early when there is no streamer.
  */
int wh_dbuf_init(wh_dbuf *db, wh_bank_t bank, uint32_t granule)
{
    if (!db || granule == 0 || (granule & (WH_DMA_ALIGN - 1u))) return WH_STREAM_E_ARG;
    db->granule  = granule;
    db->inflight = 0;
    db->cur      = 0;
    db->primed   = 0;
    db->buf[0] = db->buf[1] = 0;
    for (int i = 0; i < 2; i++) {
        db->buf[i] = (uint8_t *)wh_mem_alloc_aligned(bank, granule, WH_DMA_ALIGN);
        if (!db->buf[i]) return WH_STREAM_E_ARG;
    }
    return 0;
}

void *wh_dbuf_fetch(wh_dbuf *db, const void *src, uint32_t bytes)
{
    if (!db || bytes == 0u || bytes > db->granule || !db->buf[db->cur]) return 0;
    uint8_t *dst = db->buf[db->cur];
    int rc = wh_stream_begin(dst, src, bytes);
    if (rc == WH_STREAM_E_BUSY) {
        /* E_BUSY is not like the other failures and clearing state on it is a trap. It means a
         * Different transfer -- this buffer's previous fetch -- is still in flight. Marking the
         * double buffer unprimed here would strand that transfer: wh_dbuf_ready() would decline to
         * wait for it (not primed), the channel would stay busy, and every subsequent begin() would
         * return E_BUSY forever. The caller violated the fetch/ready alternation; report it and
         * leave the in-flight transfer owned by the ready() that is still due. */
        return 0;
    }
    if (rc != 0) {
        /* A failed kick must leave the buffer unprimed. Leaving primed set from a previous cycle
         * would make the next wh_dbuf_ready() return the half that is now stale as though it had
         * just been filled -- silently correct-looking, silently a repeat of the last tile. */
        db->primed   = 0;
        db->inflight = 0;
        return 0;
    }
    db->inflight = bytes;
    db->primed   = 1;
    return dst;
}

void *wh_dbuf_ready(wh_dbuf *db)
{
    if (!db || !db->primed) return 0;
    if (wh_stream_wait() != 0) { db->primed = 0; db->inflight = 0; return 0; }
    uint8_t *filled = db->buf[db->cur];
    db->cur      ^= 1u;          /* the next fetch fills the other half */
    db->inflight  = 0;
    db->primed    = 0;
    return filled;
}
