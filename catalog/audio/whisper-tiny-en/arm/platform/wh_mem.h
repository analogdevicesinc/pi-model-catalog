/* Memory map, banked bump allocator, and the PSRAM weight streamer.
 *
 * FROZEN INTERFACE. Everything else allocates through this file and nothing else. The constants
 * below and the linker script describe the same map; wh_mem_init() refuses to bind a bank whose
 * linker origin disagrees with this header, so change the two together.
 *
 * 1. SRAM is one contiguous 8 MiB aperture
 *
 * MEASURED on silicon over SWD, read-write-verify at each address: 0x02000000, 0x023FFFF0,
 * 0x02400000, 0x02600000 and 0x027FFFF0 all store and read back; 0x02800000 faults, past the end,
 * and 0x08000000 faults entirely. The on-chip bulk SRAM of this part is a single contiguous
 * aperture at 0x02000000-0x027FFFFF and there is no second bank.
 *
 * AlifSemiconductor.Ensemble.pdsc says two 4 MiB banks and is wrong here: its <memory> list is
 * family-generic, and 0x08000000 is the E7's SRAM1 base carried into the E8 subFamily entry. The
 * pack's own E8 RTE header, RTE/Device/AE822FA0E5597LS0_M55_HP/app_mem_regions.h, contradicts the
 * .pdsc and is right (SRAM0_SRAM1_COMBINED 1, APP_SRAM_SIZE 0x00800000, APP_SRAM1_BASE
 * 0x02400000). An image built to the .pdsc addresses bus-faults with BFAR=0x08000000.
 *
 * Two things are still a constraint, and neither is a bank: the last megabyte of the aperture is
 * unproven, which is what section 2 guards, and an allocation may not run off the end of the
 * aperture, which wh_mem_span_ok() is the test for.
 *
 * The SRAM0/SRAM1 split is policy, not silicon. The two bank enumerators stay (they are a frozen,
 * append-only enum and about 40 call sites name them) and they carve the one aperture into a large
 * bank and a small one at a boundary this kit chooses:
 *
 *     WH_BANK_SRAM0   0x02002000 .. 0x02600000   6 MiB - 8 KiB   big tensors, Vela arenas
 *     WH_BANK_SRAM1   0x02600000 .. 0x02800000   2 MiB           caches, rings, staging landing
 *
 * 6/2 rather than 4/4 because the largest single allocation the design asks for is the 4,331,520 B
 * decoder body, followed by the 3,847,168 B Bq=128 encoder attention arena. Both need one span
 * longer than 4 MiB is deep, both fit 6 MiB, and nothing in the firmware needs a span longer than
 * 6 MiB. The boundary is cut in exactly two places and nowhere else: the WH_SRAM*_BASE/size
 * constants below, and APP_SRAM0_SIZE / APP_SRAM1_BASE / APP_SRAM1_SIZE in
 * RTE/Device/AE822FA0E5597LS0_M55_HP/app_mem_regions.h, which the linker script reads. Re-cutting
 * it is a two-file edit, and wh_mem_init() fails if the two disagree.
 *
 * 2. Why bump allocation
 *
 * The residency plan is decided once at boot and then executed: allocate the mel ring, the tile
 * buffers, the Vela arenas, the KV caches; run; on a phase change, rewind to a mark and re-plan.
 * No free list, no fragmentation, and no failure mode more interesting than running out, which is
 * reported. wh_mem_failed() is checked before any timing is published,
 * because a half-allocated pipeline still produces tokens; they are just the wrong tokens.
 *
 * Every allocation is 32-byte aligned (the M55 D-cache line) so no two allocations share a line
 * and one can be cleaned or invalidated for the NPU without touching its neighbour.
 *
 * 3. The PSRAM weight streamer
 *
 * MEASURED by a DMA sweep on this silicon, 110 rows, 0
 * dropped: reads from OSPI0 PSRAM saturate at 130.0 MB/s once DMA transactions reach 64 B and go
 * no faster at 128 B, writes hit 148.0 MB/s on the same boundary, and below it the curve falls off
 * a cliff at 96.6 MB/s for 32 B, 63.8 for 16 B and 21.0 for 4 B. BS_BYTE_16 is rejected by the
 * driver (DMA_MAX_BURST_SIZE = 8), so 256 B transactions are unreachable.
 *
 * The streamer therefore pins burst_len = 8, burst_size = BS_BYTE_8, i.e. 64 B transactions. 64 B
 * and 128 B both read at 130.0 MB/s, but the SRAM to SRAM control path is 23 % slower at 128 B
 * (1,489.1 against 1,941.2 MB/s MEASURED) and the NPU contends for the same interconnect.
 *
 * Three changes from the DMA sweep those numbers came from:
 *   (a) Allocate and DeAllocate are hoisted out of the transfer. The sweep paid them per transfer
 *       on purpose, so its timing excluded them; a streamer issuing about 40 transfers per encoder
 *       layer cannot.
 *   (b) It is asynchronous: wh_stream_begin() kicks tile n+1, the U85 runs on tile n, and
 *       wh_stream_wait() collects. That overlap is the point, at one encoder layer streaming
 *       24.2 ms against about 23.3 ms of compute at S=500, balanced within 4 %.
 *   (c) It counts its own stall. wh_stream_stall_cycles() is the budget's input: the weight
 *       stream may not stall compute for more than 5 % of layer time, and that has to be a
 *       measurement rather than an assertion.
 *
 * Cache discipline at the boundary. OSPI0 is mapped Normal WB-RA-WA and SRAM Normal WT (see
 * wh_cache.h), and the DMA is a second bus master that does not snoop L1. wh_stream_begin() cleans
 * the destination range before the transfer and wh_stream_wait() invalidates it after, so the CPU
 * and the NPU both see PSRAM's bytes and not a stale line. It is not optional and it is not free;
 * it is inside the measured transfer.
 */
#ifndef WH_MEM_H
#define WH_MEM_H

#include <stddef.h>
#include <stdint.h>

/* Address map. The SRAM aperture is MEASURED over SWD (section 1) rather than taken from a pack
 * file: the .pdsc and app_mem_regions.h disagree about it and the .pdsc is the wrong one.
 * Everything below is a cut of the one aperture. */
#define WH_SRAM_BASE    0x02000000u
#define WH_SRAM_SIZE    0x00800000u    /* 8 MiB, 0x02000000-0x027FFFFF, contiguous (MEASURED)   */
#define WH_SRAM_CONTIGUOUS 1           /* 0 would mean a second aperture exists. It does not.   */

/* The policy cut (section 1). 6 MiB + 2 MiB, adjacent, same aperture, and not a hardware
 * boundary: an allocation may not straddle it only because the bump allocator is per-bank, and
 * the split can be re-cut here and in app_mem_regions.h whenever the residency plan wants a
 * different one. */
#define WH_SRAM0_BASE   0x02000000u
#define WH_SRAM0_SIZE   0x00600000u    /* 6 MiB -- holds the decoder body and the encoder arena */
#define WH_SRAM1_BASE   0x02600000u    /* == WH_SRAM0_BASE + WH_SRAM0_SIZE. Adjacent (MEASURED) */
#define WH_SRAM1_SIZE   0x00200000u    /* 2 MiB -- KV caches, mel ring, staging landing buffer  */
#define WH_DTCM_BASE    0x20000000u    /* M55-HP DTCM alias; 1 MiB (SRAM3 backing)              */
#define WH_DTCM_SIZE    0x00100000u
#define WH_ITCM_BASE    0x00000000u
#define WH_ITCM_SIZE    0x00040000u    /* 256 KiB (SRAM2 backing)                               */
#define WH_MRAM_BASE    0x80000000u
#define WH_MRAM_SIZE    0x00580000u    /* 5.5 MB, rx. MEASURED read ~193 MB/s                   */
#define WH_PSRAM_BASE   0xA0000000u    /* OSPI0 APS512 XIP. JP7 has to be on 1.8 V              */
#define WH_PSRAM_SIZE   0x04000000u    /* 64 MB, MEASURED 100.0000%-clean address-unique verify  */

/* OSPI1 NOR flash is wired on this board and is not where the image can live. The DevKit routes
 * the ISSI flash on the OSPI1 "C" variant (Boards/DevKit-e8/pins.h selects OSPI1_SCLK_C on P5_5,
 * OSPI1_SS0_C on P5_7, OSPI1_SCLKN_C on P8_0 and OSPI1_D0_C through D7_C on P9_5 to P10_4) and the
 * SD card on P5_0 through P5_3, so both are present at once. P5_0 to P5_2 carry OSPI1 "A"
 * alternates as well, but the board never selects them, so they are not evidence of a clash.
 *
 * Two reasons it cannot hold the image, each sufficient: BOARD_OSPI1_MEM_SIZE is 33,554,432 B
 * against a 56,422,656 B image, and its XIP bring-up fails at issi_flash_probe on this board
 * (MEASURED).
 *
 * The SD card is the transport this board offers for bulk data. It is wired with SD_CMD on P7_0,
 * SD_CLK on P7_1 and SD_D0 through SD_D3 on P5_0 to P5_3, reset on GPIO14_7, detect on GPIO3_3,
 * and RTE_SDC_BUS_WIDTH 1 is the enum for four bit, not one. Against the 0.156 MB/s a 2 MHz SWD
 * port carries, four-bit SD at 50 MHz with a CMD6 high-speed switch is [PROJ] about 3 s for the
 * whole image instead of 362 s.
 *
 * Nothing in whisper-e8 may depend on OSPI1; there is no WH_FLASH_BASE on purpose. */

/* Reserved 8 KiB at the bottom of SRAM0, by a convention of the platform layer this kit is built
 * on. app/wh_result.h has the block layout; the arenas start above it. */
#define WH_RESERVED_BYTES  0x2000u

#define WH_MEM_ALIGN       32u         /* M55 D-cache line */
#define WH_DMA_ALIGN       64u         /* the MEASURED knee of the PSRAM DMA read curve */

/* The on-chip capacity guard. The aperture is 8,388,608 B and the arenas cover 8,380,416 B of it,
 * the bottom 8 KiB being the result block. None of the top 2 MiB has been exercised by a real
 * workload. What has been measured on this silicon is a U85 capacity-wall sweep:
 *
 *   cap_6mb   arena 6,291,456 B, ~6.07 MiB staged from 0x02000000  ran, 204.7 GOPS, within 1 LSB
 *   cap_8mb   arena 8,388,608 B, ~8.04 MiB staged from 0x02000000  failed
 *
 * cap_8mb is 42 KiB past the physical end of the aperture, so it demonstrates the end and nothing
 * else. The accompanying report's sentence about an arena plus weights past roughly 7 MB
 * overflowing the region is prose wrapped around those two rows; there is no measurement at 7 MB.
 * So the measured-good contiguous span is 6,365,315 B, the physical end is 8,388,608 B, and
 * 2,023,293 B between them are unproven.
 *
 * Two guards:
 *
 *   - the structural guard, which cannot be switched off: no allocation may cross the bank
 *     boundary and none may leave the aperture. wh_mem_span_ok() exposes the same test for a
 *     region assembled elsewhere, such as an NPU arena handed to wh_npu_run().
 *   - the capacity guard, WH_SRAM_COMBINED_LIMIT, defaulting to 7,340,032 B: a deliberate
 *     1,040,384 B margin below the 8,380,416 B linked capacity and 1,048,576 B below the physical
 *     end. It is a choice rather than a measurement, made because the design's peak is 6,815,360 B
 *     at the decode phase, which 7 MiB clears by 524,672 B without walking into the last untested
 *     megabyte. Compile with -DWH_SRAM_COMBINED_LIMIT=8380416 to use the whole linked capacity;
 *     rejections are reported through wh_mem_guard_trips().
 *
 * Retiring the margin: wh_selftest.c's T-SRAM-EXTENT writes and verifies an address-unique pattern
 * across the entire extent of both banks and reports the first address that does not read back.
 * A clean T-SRAM-EXTENT result on a board is the evidence for raising the limit to 8,380,416. */
#define WH_SRAM_COMBINED_CAPACITY  ((WH_SRAM0_SIZE - WH_RESERVED_BYTES) + WH_SRAM1_SIZE)
#ifndef WH_SRAM_COMBINED_LIMIT
#define WH_SRAM_COMBINED_LIMIT     7340032u    /* 7.00 MiB. See above: a margin, not a wall. */
#endif

/* Banks. */
typedef enum {
    WH_BANK_SRAM0 = 0,   /* 0x02002000, 6 MiB less the reserved 8 KiB. The big-tensor bank.      */
    WH_BANK_SRAM1 = 1,   /* 0x02600000, 2 MiB, adjacent to SRAM0: same aperture, policy cut.     */
    WH_BANK_DTCM  = 2,   /* 0x20000000, 0-wait; the front end's FFT tables and scratch live here */
    WH_BANK_PSRAM = 3,   /* 0xA0000000, 64 MB. Appended; see the paragraph below.                */
    WH_BANK_COUNT = 4
} wh_bank_t;

/* WH_BANK_PSRAM is a bank even though the staged model image is not allocated: the image is laid
 * out by the host packer and wh_model.c addresses it by offset. Three other things do need
 * run-time PSRAM space, and a bank is where they are accounted rather than hard-coded addresses
 * that quietly overlap the image: the platform self-test's scratch regions, any spill the
 * residency plan cannot fit on-chip, and the staging landing area when the image is larger than
 * the 1 MiB SRAM1 buffer.
 *
 * WH_BANK_COUNT is 4, so every `for (b = 0; b < WH_BANK_COUNT; b++)` visits PSRAM. wh_mem.c
 * handles that explicitly: PSRAM is the one bank that can be absent, because a build with
 * WH_CFG_HAS_PSRAM 0 has no OSPI0 at all, it is bound only by wh_psram_bank_open() after
 * psram_init() succeeds, and an allocation from an unbound bank fails and counts exactly as an
 * exhausted one does. It is never silently treated as present.
 *
 * It is not interchangeable with the others: PSRAM reads at a MEASURED 130.0 MB/s by DMA and
 * 13.8 MB/s by uncached scalar load, against 6.27 GB/s for the U85 reading SRAM.
 * wh_mem_alloc_either() therefore chooses only between SRAM0 and SRAM1, and asking for PSRAM has
 * to be deliberate. */

typedef struct {
    uint8_t *base, *cur, *end;
    uint32_t hwm;    /* bytes ever handed out, ignoring releases: what the plan has to budget for */
    uint32_t fail;   /* allocations that did not fit                                              */
} wh_arena;

/* Bind all three banks to their linker symbols. Returns 0, or negative if a bank's origin is not
 * what this header says it is, which means the linker script and this header have drifted. That
 * is a hard failure (WH_FAIL_ARENA) and it is never worked around at run time. */
int wh_mem_init(void);

/* Bind explicit bounds instead; wh_mem_init() is a thin wrapper over this. It exists so a host
 * test can exercise the allocator that ships, rather than a reimplementation of it. */
void wh_mem_bind(wh_bank_t bank, uint8_t *base, uint8_t *end);

/* 32-byte-aligned bump allocation from one named bank. NULL on exhaustion, and the bank's fail
 * counter increments. There is no fallback to another bank, because falling back would make the
 * SRAM high-water numbers this project publishes meaningless. */
void *wh_mem_alloc(wh_bank_t bank, size_t bytes);

/* Same, with an explicit alignment: a power of two, >= WH_MEM_ALIGN. Use WH_DMA_ALIGN for
 * anything the weight streamer writes into. */
void *wh_mem_alloc_aligned(wh_bank_t bank, size_t bytes, size_t align);

/* Allocate from whichever of SRAM0/SRAM1 has the most room. For buffers with no residency
 * requirement of their own. Named "either" and not "auto" because it is a real choice with a real
 * consequence: the bank it lands in is reported, so a later phase can pin it. */
void *wh_mem_alloc_either(size_t bytes, wh_bank_t *chosen);

/* Phase rewind. The decoder's weights are evicted for the encoder phase and reloaded afterwards,
 * and the staging landing buffer is transient. A release does not lower the high-water mark. */
uint32_t wh_mem_mark(wh_bank_t bank);
void     wh_mem_release(wh_bank_t bank, uint32_t mark);

uint32_t wh_mem_used(wh_bank_t bank);
uint32_t wh_mem_hwm(wh_bank_t bank);
uint32_t wh_mem_free(wh_bank_t bank);
uint32_t wh_mem_capacity(wh_bank_t bank);
uint32_t wh_mem_base(wh_bank_t bank);

/* Non-zero if any allocation in any bank ever failed. app.c aborts on this rather than running a
 * half-allocated pipeline. */
uint32_t wh_mem_failed(void);

/* Allocations rejected by the WH_SRAM_COMBINED_LIMIT capacity guard specifically, as opposed to by
 * a bank running out. Counted separately because the two mean different things: one says the plan
 * is too big for the silicon, the other says the plan tripped a ceiling this kit chose. */
uint32_t wh_mem_guard_trips(void);

/* SRAM0 + SRAM1 bytes currently handed out. What the capacity guard is measured against. */
uint32_t wh_mem_onchip_used(void);

/* "sram0", "sram1", "dtcm", "psram" or "?", for result decoding and log lines. */
const char *wh_mem_bank_name(wh_bank_t bank);

/* Non-zero if `bank` has been bound to real memory. Only WH_BANK_PSRAM can answer 0 on a
 * successfully initialised image: a build with WH_CFG_HAS_PSRAM 0 has no OSPI0 at all. */
int wh_mem_bank_online(wh_bank_t bank);

/* Does [p, p+bytes) lie wholly inside one bank? Zero for a span that crosses a bank boundary,
 * runs off the end of a bank, or is not in a bank at all. It catches the capacity fault before it
 * becomes a bus error: a Vela arena based at 0x02000000 and 5 MB long passes every
 * pointer-validity test one address at a time and still addresses memory that does not exist.
 * Region descriptors handed to wh_npu_run() go through it. */
int wh_mem_span_ok(const void *p, uint32_t bytes);

/* PSRAM (WH_BANK_PSRAM), bound separately because it can be absent.
 *
 * Bring it online over [base, base+bytes) after psram_init() returns 0 and never before: the OSPI0
 * XIP window answers nothing until then, and an allocator handing out addresses in it would be
 * handing out addresses that do not store. Returns 0, or negative if the range is not inside the
 * declared PSRAM window. `base` is normally WH_PSRAM_BASE + image_bytes rounded up, so the
 * allocator gets what the staged model image did not take and cannot overwrite it. */
int wh_psram_bank_open(void *base, uint32_t bytes);

/* Non-zero once wh_psram_bank_open() has succeeded. */
int wh_psram_online(void);

/* Which bank an address belongs to, or WH_BANK_COUNT for none of them (PSRAM, MRAM, a peripheral
 * or garbage). wh_npu.c uses it to decide whether a region needs the EXT AXI port, and
 * wh_stream.c to reject a transfer whose destination is not on-chip. */
wh_bank_t wh_mem_bank_of(const void *p);

static inline int wh_mem_is_psram(const void *p)
{
    uintptr_t a = (uintptr_t)p;
    return a >= WH_PSRAM_BASE && a < (uintptr_t)(WH_PSRAM_BASE + WH_PSRAM_SIZE);
}
static inline int wh_mem_is_onchip(const void *p)
{
    uintptr_t a = (uintptr_t)p;
    return (a >= WH_SRAM0_BASE && a < WH_SRAM0_BASE + WH_SRAM0_SIZE) ||
           (a >= WH_SRAM1_BASE && a < WH_SRAM1_BASE + WH_SRAM1_SIZE) ||
           (a >= WH_DTCM_BASE  && a < WH_DTCM_BASE  + WH_DTCM_SIZE);
}

/* The PSRAM weight streamer: DMA0 (global, 0x49080000), memory to memory, 64 B transactions.
 *
 * The pinned configuration, exposed as constants rather than buried, so a later contention
 * measurement that changes them is a one-line, reportable change. */
#define WH_STREAM_BURST_LEN   8u   /* transfers per burst                                       */
#define WH_STREAM_BURST_SIZE  3u   /* ARM_DMA_BS_Type BS_BYTE_8; 8 << 3 == 64 B per transaction */
#define WH_STREAM_TXN_BYTES   (WH_STREAM_BURST_LEN << WH_STREAM_BURST_SIZE)   /* == 64 */

/* The alignment that is not cosmetic. Driver_DMA.c's DMA_CopyDesc() does this for a mem-to-mem
 * transfer (pack 2.1.0, Alif_CMSIS/Source/Driver_DMA.c:238-242):
 *
 *     while ((dst_addr | src_addr | total_len) & ((1 << dst_bsize) - 1))
 *         dst_bsize = dst_bsize - 1;
 *
 * It returns no error for a misaligned transfer: it walks the burst size down until the addresses
 * fit. burst_size 3 (8 B beats, 64 B transactions, MEASURED 130.0 MB/s) becomes burst_size 2
 * (32 B transactions, MEASURED 96.6 MB/s) if any one of source, destination or length is merely
 * 4-byte aligned, and burst_size 1 (16 B, 63.8 MB/s) if it is 2-byte aligned. The transfer still
 * completes, still verifies, and runs at half rate with nothing reporting why.
 *
 * So the streamer rejects anything below this alignment rather than accepting a quiet demotion. It
 * is the minimum that preserves the configuration; WH_DMA_ALIGN (64) is what the double buffer
 * uses and what a WH_TIER_STREAM tensor is packed at. */
#define WH_STREAM_MIN_ALIGN   (1u << WH_STREAM_BURST_SIZE)   /* == 8 */

/* Granule the weight stream uses: <= 512 KiB resident, as a 2 x 256 KiB double buffer. */
#define WH_STREAM_GRANULE     (256u * 1024u)

typedef enum {
    WH_STREAM_IDLE = 0,
    WH_STREAM_BUSY = 1,
    WH_STREAM_DONE = 2
} wh_stream_state_t;

/* Claim DMA0 and one channel handle for the life of the image. Returns 0, or negative on failure
 * (no mem-to-mem capability, driver init, or no free channel). Call once, at boot. */
int  wh_stream_init(void);
void wh_stream_deinit(void);

/* Non-zero when the DMA path is present and initialised. A build without the
 * DMA driver (WH_HAVE_DMA 0) has every wh_stream_* call there returns WH_STREAM_E_UNSUPPORTED, so
 * a phase that silently ran without streaming cannot be mistaken for one that streamed. */
int  wh_stream_available(void);

/* Kick an asynchronous transfer. `dst` has to be on-chip (SRAM0, SRAM1 or DTCM) and WH_DMA_ALIGN
 * (64 B) aligned; `src` is normally PSRAM, but MRAM and SRAM are permitted. `src` and `bytes`
 * both have to be multiples of WH_STREAM_MIN_ALIGN, and 4-byte alignment is rejected here
 * because the driver would accept it and halve the rate without telling anyone.
 *
 * Cleans `dst` before the transfer so the DMA cannot be overtaken by a dirty line. Returns 0 if
 * the transfer started, else a negative WH_STREAM_E_*. Only one transfer may be in flight;
 * beginning a second before waiting on the first returns WH_STREAM_E_BUSY.
 *
 * Interrupts. Completion is signalled by the DMA0 IRQ into the driver's callback, since this
 * driver exposes no polled completion bit, so a transfer cannot complete with PRIMASK set and
 * app.c runs with interrupts masked. wh_stream_begin() therefore unmasks and wh_stream_wait()
 * restores the caller's PRIMASK once the transfer is accounted. It is done here because the pack
 * does it either way: DMA_Start() and DMA_GetStatus() both end with an unconditional
 * __enable_irq() (Driver_DMA.c:620, :399), so an image that believed it was masked across a
 * transfer was already wrong. Doing it here makes the window explicit and bounded. */
int  wh_stream_begin(void *dst, const void *src, uint32_t bytes);

/* Non-blocking. Returns WH_STREAM_BUSY, WH_STREAM_DONE, WH_STREAM_IDLE, or a negative
 * WH_STREAM_E_*. It does not invalidate the destination; only wh_stream_wait() does, because the
 * invalidate has to happen once and after the last beat. */
int  wh_stream_poll(void);

/* Block until the in-flight transfer completes, invalidate the destination, and account the
 * stall. Returns 0, or a negative WH_STREAM_E_*. Calling it with nothing in flight is a no-op
 * returning 0, which is what makes the double-buffer loop below writable without a state flag. */
int  wh_stream_wait(void);

#define WH_STREAM_E_UNSUPPORTED (-1)   /* built without the DMA driver                            */
#define WH_STREAM_E_INIT        (-2)   /* DMA0 has no mem-to-mem capability, or would not start up */
#define WH_STREAM_E_BUSY        (-3)   /* a transfer is already in flight                          */
#define WH_STREAM_E_ARG         (-4)   /* alignment, size, or destination is not on-chip           */
#define WH_STREAM_E_CONFIG      (-5)   /* the driver rejected (burst_len, burst_size)              */
#define WH_STREAM_E_TIMEOUT     (-6)   /* the controller stopped signalling; guard bound hit       */
#define WH_STREAM_E_ABORT       (-7)   /* the controller reported ARM_DMA_EVENT_ABORT              */

/* Accounting, all MEASURED on device. The host turns (bytes, cycles, WH_CORE_HZ) into MB/s, so
 * the rate arithmetic lives in one place and the firmware never publishes a computed rate. */
uint64_t wh_stream_bytes(void);         /* total bytes moved                                     */
uint64_t wh_stream_cycles(void);        /* total cycles inside transfers                         */
uint32_t wh_stream_transfers(void);     /* transfers issued                                      */
uint64_t wh_stream_stall_cycles(void);  /* cycles wh_stream_wait() spent blocked. The budget is
                                         * under 5 % of layer time.                              */
uint32_t wh_stream_stalls(void);        /* waits that were not already complete on entry          */
void     wh_stream_reset_stats(void);

/* The last value the pack's DMA driver returned, so a WH_STREAM_E_CONFIG or E_INIT arrives with
 * the vendor's code attached rather than flattened into one of ours. ARM_DRIVER_OK is 0,
 * ARM_DMA_ERROR_UNALIGNED is -12 and ARM_DMA_ERROR_BUSY is -10 (Driver_DMA.h). */
int32_t  wh_stream_last_driver_rc(void);

/* Bytes the controller reported having moved on the transfer that timed out, read back through
 * DMA_GetStatus(). Zero means it never started; a partial count means it stalled mid-transfer, and
 * those two send you to different places. Valid only after a WH_STREAM_E_TIMEOUT. */
uint32_t wh_stream_last_progress(void);

/* Double buffer over the streamer. */
typedef struct {
    uint8_t *buf[2];       /* the two halves, each `granule` bytes, WH_DMA_ALIGN aligned */
    uint32_t granule;
    uint32_t inflight;     /* bytes of the transfer currently in flight, 0 if none        */
    uint8_t  cur;          /* index the next wh_dbuf_fetch() fills                        */
    uint8_t  primed;
} wh_dbuf;

/* Allocate the two halves from `bank`. Returns 0 or negative. */
int wh_dbuf_init(wh_dbuf *db, wh_bank_t bank, uint32_t granule);

/* Start filling the next half from `src`; returns the pointer to the half being filled. The
 * encoder-layer loop this is budgeted for:
 *
 *     wh_dbuf_fetch(&db, w + 0, g);                    // prime
 *     for (i = 0; i < n; i++) {
 *         uint8_t *tile = wh_dbuf_ready(&db);          // waits for tile i
 *         if (i + 1 < n) wh_dbuf_fetch(&db, w + (i+1)*g, g);   // kick i+1
 *         run_npu_on(tile);                            // overlaps with the DMA
 *     }
 */
void *wh_dbuf_fetch(wh_dbuf *db, const void *src, uint32_t bytes);

/* Wait for the outstanding fetch and return the half it landed in. NULL if the transfer failed. */
void *wh_dbuf_ready(wh_dbuf *db);

#endif /* WH_MEM_H */
