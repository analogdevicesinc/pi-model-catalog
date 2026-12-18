/* wh_engine.c -- graph binding, residency, NPU dispatch policy, profiling, stage verify.
 *
 * See app/wh_engine.h for the dispatch contract (the ExecuTorch arena model: copy-in / copy-out)
 * that this file enforces; the contract is stated once, there, and every clause of it is checked
 * here at bind time. Nothing in this file interprets a command stream -- it cannot -- so everything
 * it knows comes from the wh_graph_desc and the image's WH_T_GRAPH_IO table, and a descriptor that
 * disagrees with the contract is WH_ENG_E_CONTRACT and stops the run. There is no path on which a
 * misbinding produces numbers.
 *
 * No constant in this file is a measurement.
 *
 * The DISPATCH path, and the 1,610-cycle floor
 * platform/wh_npu.c holds the ethosu_init / PMU / ethosu_invoke_async / STATUS-poll sequence
 * lifted from a single-graph NPU runner, including the ethosu_config_select()
 * override that routes each region to MEM_ATTR[0] (SRAM port) or MEM_ATTR[3] (EXT port). This file adds exactly
 * this on top of it per invocation:
 *
 *   1. assemble_regions() -- a copy of two 16-byte regions, a one-slot check that the weight blob
 *      is still pinned in the ring, and two span checks. No allocation, no search.
 *   2. cache maintenance: clean the input slices the CPU handed out since the last run, invalidate
 *      every output slice after it. Both are proportional to bytes, which is why they are not in
 *      the fixed per-invocation instruction budget.
 *   3. one wh_eng_rec (16 bytes) and one aggregate update.
 *
 * The run measures that cost rather than asserting it: perf.wall_cycles (M55 DWT) minus
 * perf.cycles (NPU PMU CCNT) is accumulated into E_OVH_MIN / max / sum / N, and only when the PMU
 * is on -- with it off the whole wall time would masquerade as overhead.
 */
#include <string.h>

#include <RTE_Components.h>
#include CMSIS_device_header

#include "wh_engine.h"
#include "../platform/wh_cache.h"
#include "../platform/wh_time.h"

#if defined(__ARM_FEATURE_MVE) && (__ARM_FEATURE_MVE & 1)
#include <arm_mve.h>
#define WH_ENG_MVE 1
#else
#define WH_ENG_MVE 0
#endif

/* Engine block. Written through a volatile pointer; E_MAGIC last, exactly as R_STATUS is. */
static volatile uint32_t *const ENG = (volatile uint32_t *)WH_ENG_BLOCK_ADDR;

_Static_assert(WH_ENG_BLOCK_OFF >= WH_TOKENS_OFF + WH_TOKEN_CAP * 4u,
               "the engine block overlaps the token buffer");
_Static_assert(WH_ENG_BLOCK_OFF + WH_ENG_BLOCK_WORDS * 4u <= WH_HOST_AREA_BYTES,
               "the engine block runs into the SRAM0 arena origin");
_Static_assert(E_WORDS <= WH_ENG_BLOCK_WORDS, "the engine block outgrew WH_ENG_BLOCK_WORDS");
_Static_assert(sizeof(wh_eng_rec) == 16, "the trace record must stay 16 bytes");
_Static_assert(sizeof(wh_eng_agg) == 32, "the aggregate must stay 32 bytes");
_Static_assert(WH_ENG_MAX_IO <= 32u, "in_dirty is a 32-bit mask");
_Static_assert(WH_NPU_MAX_REGIONS >= 2, "the arena model needs two regions");

static void eng_put(uint32_t i, uint32_t v) { if (i < WH_ENG_BLOCK_WORDS) ENG[i] = v; }

static uint32_t sat32(uint64_t v) { return v > 0xFFFFFFFFull ? 0xFFFFFFFFu : (uint32_t)v; }

/* State */
static int      s_up;
static uint32_t s_ctrl;
static uint32_t s_vs_stage, s_vs_index;
static int      s_stopped;
static int32_t  s_rc;

static wh_eng_agg *s_agg;
static wh_eng_rec *s_trace;
static uint32_t    s_trace_cap, s_trace_used, s_trace_seen;
static uint8_t    *s_prof;
static uint32_t    s_prof_bytes;

static uint32_t s_ovh_min = 0xFFFFFFFFu, s_ovh_max, s_ovh_n;
static uint64_t s_ovh_sum;

static uint32_t s_last_gid, s_last_part, s_last_tile;
static uint32_t s_npu_status, s_npu_faults;

static uint32_t s_twin_cases, s_twin_bad;

/* M55 LayerNorm cost, both stages. */
static uint64_t s_ln_cyc;
static uint32_t s_ln_calls, s_ln_elems;

/* Every weight ring, both stages, since boot. The decoder's per-token streaming cost is these
 * minus the encoder's own E_ENC_DMA / E_ENC_STALL, with no counter in the decoder to forget. */
static uint64_t s_wr_bytes, s_wr_stall;
static uint32_t s_wr_fetches;

/* Every other PSRAM read the engine makes (psram_copy), DMA or memcpy. */
static uint64_t s_rd_bytes, s_rd_cycles;

/* The GRAPH_IO table, copied on-chip once at init. Every bind reads it, and the decoder binds its
 * graphs once per run -- but a PSRAM table would still be the one uncached read on the bind path.
 * NULL when the image has none. */
static const wh_graph_io *s_io_tab;
static uint32_t           s_io_n;

/* The arena most recently clean-invalidated, so a stage that binds twenty graphs over one shared
 * arena pays for one full-arena pass, not twenty. Forgotten at every wh_eng_release(). */
static const uint8_t *s_memo_arena;
static uint32_t       s_memo_bytes;

/* The residency table: tensor index -> on-chip address, for tensors the engine promoted itself.
 * 64 entries covers every command stream and resident blob of the 30-graph image with room to
 * spare; running out is a named failure rather than a silent re-promotion. Entries promoted under
 * a stage mark are dropped by wh_eng_release() -- see the header. */
#define WH_ENG_RES_SLOTS 64
static struct { uint32_t idx; uint8_t *ptr; } s_res[WH_ENG_RES_SLOTS];
static uint32_t s_res_n;

/* Small helpers */
uint32_t wh_engine_ctrl(void)         { return s_ctrl; }
uint32_t wh_engine_verify_stage(void) { return s_vs_stage; }
uint32_t wh_engine_verify_index(void) { return s_vs_index; }
int      wh_engine_stopped(void)      { return s_stopped; }

int wh_engine_frontend_bypassed(void)
{
    /* Read straight out of the boot block rather than out of s_ctrl: app.c calls this before the
     * first stage runs, so wh_engine_init() may not have happened yet. Cheap and idempotent. */
    wh_cache_clean_invalidate((const void *)WH_BOOT_CTRL_ADDR, 16u * 4u);
    const volatile uint32_t *B = (const volatile uint32_t *)WH_BOOT_CTRL_ADDR;
    if (B[B_MAGIC] != WH_BOOT_MAGIC) return 0;
    return (B[WH_ENG_B_CTRL] & WH_ENG_C_GOLDEN_MEL) ? 1 : 0;
}

uint32_t wh_engine_stage_status(int rc)
{
    switch (rc) {
    case WH_STAGE_OK:        return WH_STATUS_DONE;
    case WH_STAGE_UNIMPL:    return WH_FAIL_UNIMPL;
    case WH_ENG_E_NPU:       return WH_FAIL_NPU_RUN;
    case WH_ENG_E_MEM:       return WH_FAIL_ARENA;
    case WH_ENG_E_STREAM:    return WH_FAIL_STREAM;
    case WH_ENG_E_RESIDENCY: return WH_FAIL_RESIDENCY;
    case WH_ENG_E_AUDIO:     return WH_FAIL_AUDIO;
    case WH_ENG_E_TWIN:      return WH_FAIL_SELFTEST;
    case WH_ENG_E_MISSING:
    case WH_ENG_E_CONTRACT:
    case WH_ENG_E_GEOMETRY:
    case WH_ENG_E_VERIFY:    return WH_FAIL_IMAGE;
    /* Live mode (wh_engine.h). WH_LIVE_E_UNIMPL is the weak stub and keeps WH_FAIL_UNIMPL from
     * the default arm; the rest name the half of the system to go and look at, which is the whole
     * job of this function. */
    case WH_LIVE_E_PDM:
    case WH_LIVE_E_OVERRUN:  return WH_FAIL_AUDIO;
    case WH_LIVE_E_MEM:
    case WH_LIVE_E_DRIFT:    return WH_FAIL_ARENA;
    case WH_LIVE_E_GEOMETRY: return WH_FAIL_IMAGE;
    case WH_LIVE_E_VERIFY:   return WH_FAIL_VERIFY;
    default:                 return WH_FAIL_UNIMPL;
    }
}

uint32_t wh_eng_tensor_index(uint16_t role, uint16_t part)
{
    uint32_t n = wh_model_tensor_count();
    for (uint32_t i = 0; i < n; i++) {
        const wh_tensor_desc *t = wh_model_tensor(i);
        if (t && t->role == role && t->part == part) return i;
    }
    return WH_TENSOR_NONE;
}

void *wh_eng_alloc(wh_bank_t bank, uint32_t bytes, uint32_t align)
{
    if (bank != WH_BANK_SRAM0 && bank != WH_BANK_SRAM1) bank = WH_BANK_SRAM0;
    if (align < WH_MEM_ALIGN || (align & (align - 1u))) align = WH_MEM_ALIGN;
    wh_bank_t other = (bank == WH_BANK_SRAM0) ? WH_BANK_SRAM1 : WH_BANK_SRAM0;
    /* Worst-case alignment padding is align - 1; asking for bytes + align is conservative. */
    uint64_t need = (uint64_t)bytes + align;
    if ((uint64_t)wh_mem_free(bank) < need && (uint64_t)wh_mem_free(other) >= need) bank = other;
    return wh_mem_alloc_aligned(bank, bytes, align);
}

/* PSRAM -> on-chip
 *
 * DMA when the streamer is up (MEASURED 130.0 MB/s at >=64 B transactions), memcpy otherwise
 * (MEASURED 60.6 MB/s). `cap` is how many bytes the destination may take: when the caller has
 * room past `bytes` the DMA length is rounded up to the 8-byte multiple wh_stream_begin()
 * requires (reading a few bytes past a blob is harmless -- the image continues), which is far
 * better than letting Driver_DMA.c silently walk the burst size down, 130.0 -> 96.6 MB/s with
 * nothing reported (wh_mem.h 3). With cap == bytes nothing past `bytes` is ever written, which is
 * what an arena input slice needs: the bytes after it may be another input.
 *
 * A DMA destination is SRAM0 or nothing: a PSRAM -> SRAM1 DMA destination is the one difference
 * behind an unexplained staging corruption on this silicon, so anything else is copied by the CPU, and everything the engine itself allocates as a copy
 * destination (promotions, arenas, ring slots) comes from SRAM0 only.
 *
 * Every byte through here is counted (E_PSRAM_RD_*): the ring is not the only per-token PSRAM
 * reader -- the decoder's token rows and tail slabs come through wh_eng_psram_read().
  */
static int dma_dst_ok(const uint8_t *dst)
{
    return wh_mem_bank_of(dst) == WH_BANK_SRAM0 && (((uintptr_t)dst & (WH_DMA_ALIGN - 1u)) == 0u);
}

static int psram_copy(uint8_t *dst, const uint8_t *src, uint32_t bytes, uint32_t cap)
{
    if (bytes == 0) return WH_ENG_OK;
    uint64_t t0 = wh_time_now();
    int rc = WH_ENG_OK;
    uint32_t n8 = (bytes + 7u) & ~7u;
    if (wh_stream_available() && n8 <= cap &&
        (((uintptr_t)src & (WH_STREAM_MIN_ALIGN - 1u)) == 0u) && dma_dst_ok(dst) &&
        wh_stream_begin(dst, src, n8) == 0) {
        rc = (wh_stream_wait() == 0) ? WH_ENG_OK : WH_ENG_E_STREAM;
    } else {
        memcpy(dst, src, bytes);
        wh_cache_clean(dst, bytes);
    }
    s_rd_bytes  += bytes;
    s_rd_cycles += wh_time_now() - t0;
    return rc;
}

int wh_eng_psram_read(void *dst, const void *src, uint32_t bytes)
{
    if (!dst || !src) return WH_ENG_E_ARG;
    return psram_copy((uint8_t *)dst, (const uint8_t *)src, bytes, bytes);
}

/* Residency: promote an image tensor into the tier it asked for.
 *
 * A tensor that does not fit its tier is WH_ENG_E_MEM / WH_ENG_E_RESIDENCY and stops the run. It is
 * never demoted to PSRAM and read in place: that produces the right answer at a tenth of the rate,
 * which is worse than failing because it produces a number.
  */
static uint8_t *res_lookup(uint32_t idx)
{
    for (uint32_t i = 0; i < s_res_n; i++) if (s_res[i].idx == idx) return s_res[i].ptr;
    return 0;
}

static int res_promote(uint32_t idx, const wh_tensor_desc *t, uint8_t **out)
{
    uint8_t *p = res_lookup(idx);
    if (p) { *out = p; return WH_ENG_OK; }
    if (s_res_n >= WH_ENG_RES_SLOTS) return WH_ENG_E_MEM;

    uint32_t align = (t->align_log2 >= 5 && t->align_log2 < 20) ? (1u << t->align_log2)
                                                                : WH_DMA_ALIGN;
    if (align < WH_DMA_ALIGN) align = WH_DMA_ALIGN;
    /* Round the allocation up so a DMA that overshoots to the next 8-byte boundary still lands
     * inside our own buffer. */
    uint32_t room = (t->bytes + 7u) & ~7u;
    if (room == 0) return WH_ENG_E_CONTRACT;

    /* The invariant: no DMA ever lands in SRAM1 (a PSRAM -> SRAM1 DMA destination is behind an
     * unexplained staging corruption on this silicon). psram_copy() enforces it in one place,
     * dma_dst_ok(), which takes the DMA path only for an SRAM0 destination and memcpys everywhere else.
     *
     * So an explicit WH_TIER_SRAM1 pin is honoured: the blob is promoted into SRAM1 by CPU copy.
     * The decoder uses it to keep per-token streamed weights resident without touching the
     * hazard. WH_TIER_SRAM and an unpinned tier still mean SRAM0, so the default stays the safe
     * one, and a tensor that does not fit its bank is WH_ENG_E_MEM -- never a quiet move. DTCM is
     * not a DMA-reachable address (the M55's TCM alias) and is filled by the CPU too. */
    switch (t->tier) {
    case WH_TIER_SRAM1: p = (uint8_t *)wh_mem_alloc_aligned(WH_BANK_SRAM1, room, align); break;
    case WH_TIER_DTCM:  p = (uint8_t *)wh_mem_alloc_aligned(WH_BANK_DTCM, room, align); break;
    case WH_TIER_SRAM0:
    case WH_TIER_SRAM:
    default:            p = (uint8_t *)wh_mem_alloc_aligned(WH_BANK_SRAM0, room, align); break;
    }
    if (!p) return WH_ENG_E_MEM;

    const uint8_t *src = wh_model_blob(t);
    if (!src) return WH_ENG_E_MISSING;
    int rc = psram_copy(p, src, t->bytes, room);
    if (rc != WH_ENG_OK) return rc;

    s_res[s_res_n].idx = idx;
    s_res[s_res_n].ptr = p;
    s_res_n++;
    *out = p;
    return WH_ENG_OK;
}

void *wh_eng_resident(uint32_t tensor_index)
{
    const wh_tensor_desc *t = wh_model_tensor(tensor_index);
    if (!t) return 0;
    wh_tensor_desc forced = *t;
    if (forced.tier == WH_TIER_PSRAM || forced.tier == WH_TIER_STREAM) forced.tier = WH_TIER_SRAM;
    uint8_t *p = 0;
    if (res_promote(tensor_index, &forced, &p) != WH_ENG_OK) return 0;
    return p;
}

void wh_eng_mark(wh_eng_mark_t *m)
{
    if (!m) return;
    m->used[0] = wh_mem_mark(WH_BANK_SRAM0);
    m->used[1] = wh_mem_mark(WH_BANK_SRAM1);
    m->used[2] = wh_mem_mark(WH_BANK_DTCM);
    m->res_n   = s_res_n;
}

void wh_eng_release(const wh_eng_mark_t *m)
{
    if (!m) return;
    wh_mem_release(WH_BANK_SRAM0, m->used[0]);
    wh_mem_release(WH_BANK_SRAM1, m->used[1]);
    wh_mem_release(WH_BANK_DTCM,  m->used[2]);
    /* The residency table is append-only between marks, so everything promoted since the mark is
     * exactly the tail past res_n. Dropping it is what keeps a later lookup of the same tensor from
     * returning an address the next stage has already been handed. */
    if (m->res_n < s_res_n) s_res_n = m->res_n;
    s_memo_arena = 0;
    s_memo_bytes = 0;
}

uint8_t *wh_eng_arena_alloc(wh_bank_t bank, uint32_t bytes)
{
    /* SRAM0 only, whatever was asked: arena input slices are PSRAM copy destinations. */
    (void)bank;
    if (bytes == 0) return 0;
    uint8_t *p = (uint8_t *)wh_mem_alloc_aligned(WH_BANK_SRAM0, bytes, WH_DMA_ALIGN);
    if (!p) return 0;
    /* One clean-invalidate, at allocation. The CPU never reads the arena as scratch; this only
     * guarantees nothing a previous tenant left in L1 can be taken for the NPU's bytes. */
    wh_cache_clean_invalidate(p, bytes);
    s_memo_arena = p;
    s_memo_bytes = bytes;
    return p;
}

/* init / publish */
static void io_table_init(void)
{
    s_io_tab = 0;
    s_io_n   = 0;
    uint32_t ti = wh_eng_tensor_index(WH_T_GRAPH_IO, 0);
    if (ti == WH_TENSOR_NONE) return;             /* no table: every bind will refuse, by name */
    const wh_tensor_desc *t = wh_model_tensor(ti);
    /* A partial trailing entry means the table was truncated. Refuse the whole table rather than
     * reading a half-written record as quantization parameters. */
    if (!t || t->bytes == 0 || (t->bytes % (uint32_t)sizeof(wh_graph_io)) != 0u) return;
    const uint8_t *p = (const uint8_t *)wh_eng_resident(ti);
    if (!p || ((uintptr_t)p & 3u)) return;
    s_io_tab = (const wh_graph_io *)(const void *)p;
    s_io_n   = t->bytes / (uint32_t)sizeof(wh_graph_io);
}

int wh_engine_init(wh_stage_ctx *ctx)
{
    if (s_up) return WH_ENG_OK;
    (void)ctx;

    /* Host -> device. The host wrote these over the debug AHB port, which does not go through L1. */
    wh_cache_clean_invalidate((const void *)WH_BOOT_CTRL_ADDR, 16u * 4u);
    const volatile uint32_t *B = (const volatile uint32_t *)WH_BOOT_CTRL_ADDR;
    uint32_t want_trace = WH_ENG_TRACE_DEFAULT;
    if (B[B_MAGIC] == WH_BOOT_MAGIC) {
        s_ctrl = B[WH_ENG_B_CTRL];
        s_vs_index = B[WH_ENG_B_INDEX];
        if (B[WH_ENG_B_TRACE]) want_trace = B[WH_ENG_B_TRACE];
    }
    s_vs_stage = (s_ctrl & WH_ENG_C_STAGE_MASK) >> WH_ENG_C_STAGE_SHIFT;
    if (s_vs_stage > WH_VS_MAX) return WH_ENG_E_VERIFY;
    if (s_ctrl & WH_ENG_C_NO_TRACE) want_trace = 0;
    if (want_trace > (1u << 20)) want_trace = 1u << 20;   /* a garbage word must not wrap `need` */

    for (uint32_t i = 0; i < WH_ENG_BLOCK_WORDS; i++) ENG[i] = 0;

    /* The profile area is kilobytes, so it comes out of the arena and only its address goes in the
     * fixed block. A trace that will not fit degrades to aggregates-only and says so in E_PROF_CAP
     * -- decided from the free space, so the degraded case does not also count a failed
     * allocation. Losing the aggregates is WH_ENG_E_MEM. */
    uint32_t agg_bytes = WH_ENG_AGG_SLOTS * (uint32_t)sizeof(wh_eng_agg);
    uint32_t room = wh_mem_free(WH_BANK_SRAM0) > wh_mem_free(WH_BANK_SRAM1)
                  ? wh_mem_free(WH_BANK_SRAM0) : wh_mem_free(WH_BANK_SRAM1);
    if ((uint64_t)agg_bytes + (uint64_t)want_trace * sizeof(wh_eng_rec) + WH_MEM_ALIGN > room)
        want_trace = 0;
    uint32_t need = agg_bytes + want_trace * (uint32_t)sizeof(wh_eng_rec);
    wh_bank_t chosen;
    s_prof = (uint8_t *)wh_mem_alloc_either(need, &chosen);
    if (!s_prof) return WH_ENG_E_MEM;
    s_prof_bytes = need;
    s_trace_cap  = want_trace;
    memset(s_prof, 0, s_prof_bytes);
    s_agg   = (wh_eng_agg *)(void *)s_prof;
    s_trace = s_trace_cap ? (wh_eng_rec *)(void *)(s_prof + agg_bytes) : 0;

    /* Before any stage mark, so the copy outlives both stages. */
    io_table_init();

    s_up = 1;
    return WH_ENG_OK;
}

int wh_engine_wants(uint32_t stage, uint32_t index)
{
    return (!s_stopped && s_vs_stage != WH_VS_NONE &&
            s_vs_stage == stage && s_vs_index == index);
}

int wh_engine_publish(uint32_t stage, uint32_t index, const void *addr, uint32_t bytes)
{
    /* The buffer may have been written by the NPU. Invalidate before the CRC or the CRC describes
     * whatever the CPU happened to have cached. */
    if (addr && bytes) wh_cache_invalidate(addr, bytes);
    eng_put(E_VS_STAGE, stage);
    eng_put(E_VS_INDEX, index);
    eng_put(E_VS_ADDR,  (uint32_t)(uintptr_t)addr);
    eng_put(E_VS_BYTES, bytes);
    eng_put(E_VS_CRC,   (addr && bytes) ? wh_crc32(addr, bytes) : 0);
    eng_put(E_VS_RC,    (addr && bytes) ? 0u : (uint32_t)(int32_t)WH_ENG_E_VERIFY);
    s_stopped = 1;
    return WH_ENG_OK;
}

void wh_engine_publish_block(int rc)
{
    if (rc != WH_ENG_OK) s_rc = rc;
    eng_put(E_SCHEMA, WH_ENG_SCHEMA);
    eng_put(E_CTRL,   s_ctrl);
    eng_put(E_RC,     (uint32_t)s_rc);

    eng_put(E_PROF_ADDR,  (uint32_t)(uintptr_t)s_prof);
    eng_put(E_PROF_AGGS,  s_prof ? WH_ENG_AGG_SLOTS : 0u);
    eng_put(E_PROF_TRACE, WH_ENG_AGG_SLOTS * (uint32_t)sizeof(wh_eng_agg));
    eng_put(E_PROF_CAP,   s_trace_cap);
    eng_put(E_PROF_USED,  s_trace_used);
    eng_put(E_PROF_SEEN,  s_trace_seen);

    /* Dispatch overhead. Left at its sentinel when no sample was taken (PMU off), because a zero
     * here would read as "no overhead", which is the most quotable wrong number in the block. */
    eng_put(E_OVH_MIN,    s_ovh_n ? s_ovh_min : 0xFFFFFFFFu);
    eng_put(E_OVH_MAX,    s_ovh_max);
    eng_put(E_OVH_SUM_LO, (uint32_t)(s_ovh_sum & 0xFFFFFFFFu));
    eng_put(E_OVH_SUM_HI, (uint32_t)(s_ovh_sum >> 32));
    eng_put(E_OVH_N,      s_ovh_n);

    eng_put(E_ARGMAX_CASES, s_twin_cases);
    eng_put(E_ARGMAX_BAD,   s_twin_bad);

    eng_put(E_WRING_BYTES_LO, (uint32_t)(s_wr_bytes & 0xFFFFFFFFu));
    eng_put(E_WRING_BYTES_HI, (uint32_t)(s_wr_bytes >> 32));
    eng_put(E_WRING_STALL_LO, (uint32_t)(s_wr_stall & 0xFFFFFFFFu));
    eng_put(E_WRING_STALL_HI, (uint32_t)(s_wr_stall >> 32));
    eng_put(E_WRING_FETCHES,  s_wr_fetches);
    eng_put(E_PSRAM_RD_BYTES, sat32(s_rd_bytes));
    eng_put(E_PSRAM_RD_CYC,   sat32(s_rd_cycles));

    eng_put(E_M55_LN_CYC_LO, (uint32_t)(s_ln_cyc & 0xFFFFFFFFu));
    eng_put(E_M55_LN_CYC_HI, (uint32_t)(s_ln_cyc >> 32));
    eng_put(E_M55_LN_CALLS,  s_ln_calls);
    eng_put(E_M55_LN_ELEMS,  s_ln_elems);

    eng_put(E_NPU_FAULTS, s_npu_faults);
    eng_put(E_NPU_STATUS, s_npu_status);
    eng_put(E_LAST_GID,   s_last_gid);
    eng_put(E_LAST_PART,  s_last_part);
    eng_put(E_LAST_TILE,  s_last_tile);

    __DSB();
    wh_cache_publish(ENG, WH_ENG_BLOCK_WORDS);
    ENG[E_MAGIC] = WH_ENG_MAGIC;                /* last, exactly as R_STATUS is */
    wh_cache_publish(ENG, 1);
    __DSB();
}

void wh_engine_put(uint32_t index, uint32_t value) { eng_put(index, value); }

uint32_t wh_engine_get(uint32_t index)
{
    return (index < WH_ENG_BLOCK_WORDS) ? ENG[index] : 0u;
}

void wh_eng_ln_account(uint64_t cycles, uint32_t elems)
{
    s_ln_cyc += cycles;
    s_ln_calls++;
    s_ln_elems += elems;
}

/* 32 bits is 10.7 s at 400 MHz, and the encoder resets these once per stage. */
static uint32_t s_t[WH_ENG_T_N];

void wh_eng_times(uint32_t out[WH_ENG_T_N], int reset)
{
    for (uint32_t i = 0; i < (uint32_t)WH_ENG_T_N; i++) {
        if (out) out[i] = s_t[i];
        if (reset) s_t[i] = 0u;
    }
}

/* The weight ring */
int wh_wring_init(wh_wring *r, wh_bank_t bank, uint32_t nslots, uint32_t granule)
{
    if (!r || nslots == 0 || nslots > WH_ENC_WSLOT_MAX) return WH_ENG_E_ARG;
    /* Slots are DMA destinations: SRAM0 or refuse. Refused, not moved, so a caller that
     * asked for SRAM1 finds out here and not as a corrupted weight blob. */
    if (bank != WH_BANK_SRAM0) return WH_ENG_E_RESIDENCY;
    memset(r, 0, sizeof *r);
    r->inflight = -1;

    if (granule == 0) {
        /* Size from the image: the ring must hold the largest streamed tensor whole, because a
         * partially resident weight tensor is not a thing the NPU can be handed. */
        uint32_t n = wh_model_tensor_count(), big = 0;
        for (uint32_t i = 0; i < n; i++) {
            const wh_tensor_desc *t = wh_model_tensor(i);
            if (t && t->tier == WH_TIER_STREAM && t->bytes > big) big = t->bytes;
        }
        granule = big;
    }
    granule = (granule + WH_DMA_ALIGN - 1u) & ~(WH_DMA_ALIGN - 1u);
    if (granule == 0) granule = WH_ENC_WSLOT_BYTES;
    r->granule = granule;

    for (uint32_t i = 0; i < nslots; i++) {
        r->hold[i] = WH_TENSOR_NONE;
        if ((uint64_t)wh_mem_free(bank) < (uint64_t)granule + WH_DMA_ALIGN) {
            /* Fewer slots is a slower schedule, not a wrong answer -- down to the minimum. Decided
             * from the free space so a short ring does not also count a failed allocation. */
            if (i >= WH_ENC_WSLOT_MIN) { r->nslots = (uint8_t)i; return WH_ENG_OK; }
        }
        r->slot[i] = (uint8_t *)wh_mem_alloc_aligned(bank, granule, WH_DMA_ALIGN);
        if (!r->slot[i]) {
            if (i >= WH_ENC_WSLOT_MIN) { r->nslots = (uint8_t)i; return WH_ENG_OK; }
            return WH_ENG_E_MEM;
        }
    }
    r->nslots = (uint8_t)nslots;
    return WH_ENG_OK;
}

static int wring_find(wh_wring *r, uint32_t idx)
{
    for (uint32_t i = 0; i < (uint32_t)r->nslots; i++)
        if (r->hold[i] == idx && r->state[i] != WH_WRING_EMPTY) return (int)i;
    return -1;
}

/* Is `idx` resident, pinned, and at `addr`? The per-run guard against running a bind whose weight
 * slot was released and refilled with another blob. One loop over nslots (1). */
static int wring_holds(const wh_wring *r, uint32_t idx, uint64_t addr)
{
    for (uint32_t i = 0; i < (uint32_t)r->nslots; i++)
        if (r->hold[i] == idx && r->state[i] == WH_WRING_READY && r->pinned[i] &&
            (uint64_t)(uintptr_t)r->slot[i] == addr) return 1;
    return 0;
}

void wh_wring_pump(wh_wring *r)
{
    if (!r) return;
    if (r->inflight >= 0) {
        int st = wh_stream_poll();
        if (st == WH_STREAM_DONE) {
            int s = r->inflight;
            int rc = wh_stream_wait();          /* the invalidate happens here, exactly once */
            r->inflight = -1;
            if (rc != 0) { r->rc = WH_ENG_E_STREAM; r->state[s] = WH_WRING_EMPTY; }
            else {
                r->state[s] = WH_WRING_READY;
                r->bytes_moved += r->bytes[s];
                s_wr_bytes     += r->bytes[s];
            }
        } else if (st < 0) {
            int s = r->inflight;
            r->inflight = -1;
            r->rc = WH_ENG_E_STREAM;
            r->state[s] = WH_WRING_EMPTY;
        }
    }
    if (r->inflight >= 0 || r->n_fifo == 0) return;

    int s = r->fifo[0];
    for (uint32_t i = 1; i < (uint32_t)r->n_fifo; i++) r->fifo[i - 1] = r->fifo[i];
    r->n_fifo--;

    uint32_t n8 = (r->bytes[s] + 7u) & ~7u;
    if (wh_stream_available() && n8 <= r->granule &&
        (((uintptr_t)r->src[s] & (WH_STREAM_MIN_ALIGN - 1u)) == 0u) &&
        wh_stream_begin(r->slot[s], r->src[s], n8) == 0) {
        r->state[s]  = WH_WRING_INFLIGHT;
        r->inflight  = (int8_t)s;
        r->fetches++;
        s_wr_fetches++;
        return;
    }
    /* No DMA (streamer not up, WH_BOOT_NO_STREAM, or the driver refused): a synchronous copy. It is
     * MEASURED 60.6 MB/s against 130.0, and it is counted as stall, so an A/B against the streamer
     * shows up as the schedule difference it is instead of disappearing. */
    uint64_t t0 = wh_time_now();
    memcpy(r->slot[s], r->src[s], r->bytes[s]);
    wh_cache_clean(r->slot[s], r->bytes[s]);
    uint64_t dt = wh_time_now() - t0;
    r->stall_cycles += dt;
    r->bytes_moved  += r->bytes[s];
    r->fetches++;
    s_wr_stall   += dt;
    s_wr_bytes   += r->bytes[s];
    s_wr_fetches++;
    r->state[s] = WH_WRING_READY;
}

int wh_wring_request(wh_wring *r, uint32_t tensor_index)
{
    if (!r || tensor_index == WH_TENSOR_NONE) return WH_ENG_E_ARG;
    int s = wring_find(r, tensor_index);
    if (s >= 0) { r->pinned[s] = 1; return WH_ENG_OK; }

    const wh_tensor_desc *t = wh_model_tensor(tensor_index);
    if (!t) return WH_ENG_E_MISSING;
    if (t->bytes > r->granule) return WH_ENG_E_MEM;
    const uint8_t *src = wh_model_blob(t);
    if (!src) return WH_ENG_E_MISSING;

    int free_slot = -1;
    for (uint32_t i = 0; i < (uint32_t)r->nslots; i++)
        if (!r->pinned[i] && r->state[i] == WH_WRING_EMPTY) { free_slot = (int)i; break; }
    if (free_slot < 0)
        for (uint32_t i = 0; i < (uint32_t)r->nslots; i++)
            if (!r->pinned[i] && r->state[i] == WH_WRING_READY) { free_slot = (int)i; break; }
    if (free_slot < 0) return WH_ENG_E_MEM;

    r->hold[free_slot]   = tensor_index;
    r->src[free_slot]    = src;
    r->bytes[free_slot]  = t->bytes;
    r->state[free_slot]  = WH_WRING_QUEUED;
    r->pinned[free_slot] = 1;
    r->fifo[r->n_fifo++] = (uint8_t)free_slot;
    wh_wring_pump(r);
    return WH_ENG_OK;
}

void *wh_wring_addr(wh_wring *r, uint32_t tensor_index)
{
    if (!r) return 0;
    int s = wring_find(r, tensor_index);
    if (s < 0 || r->state[s] != WH_WRING_READY) return 0;
    return r->slot[s];
}

void *wh_wring_claim(wh_wring *r, uint32_t tensor_index)
{
    if (!r) return 0;
    int s = wring_find(r, tensor_index);
    if (s < 0) {
        if (wh_wring_request(r, tensor_index) != WH_ENG_OK) return 0;
        s = wring_find(r, tensor_index);
        if (s < 0) return 0;
    }
    uint64_t t0 = wh_time_now();
    int waited = 0;
    while (r->state[s] != WH_WRING_READY) {
        if (r->rc != WH_ENG_OK) return 0;
        waited = 1;
        wh_wring_pump(r);
        if (r->state[s] == WH_WRING_EMPTY) return 0;   /* the fetch failed */
    }
    if (waited) {
        uint64_t dt = wh_time_now() - t0;
        r->stall_cycles += dt;
        s_wr_stall      += dt;
    }
    r->pinned[s] = 1;
    return r->slot[s];
}

void wh_wring_release(wh_wring *r, uint32_t tensor_index)
{
    if (!r) return;
    int s = wring_find(r, tensor_index);
    if (s >= 0) r->pinned[s] = 0;
}

/* The streamer is one channel, and a ring that goes away must not leave it busy.
 *
 * The decoder's wrap-around prefetch (wh_decoder.c prefetch_next) kicks a fetch for the next
 * token's first blob during every step, the last one included, and nothing claims that fetch. A
 * one-shot run ends there. Live mode runs the encoder again, and wh_stream_begin() answers every
 * request with WH_STREAM_E_BUSY until a wh_stream_wait() clears the channel. Without this drain
 * every later weight fetch and promotion takes the synchronous memcpy fallback: MEASURED on
 * silicon, 28.7 ms of stall per decode step against 12.8 of hidden DMA, 1.66 MB per step at
 * 58 MB/s, and 7.5 MB of decode-entry promotion at the same rate, or 0.4 to 0.8 s more per live
 * window after the first. */
void wh_wring_drain(wh_wring *r)
{
    if (!r || r->nslots == 0u) return;
    for (uint32_t i = 0; i < (uint32_t)r->n_fifo; i++) {
        int s = r->fifo[i];
        r->state[s]  = WH_WRING_EMPTY;
        r->hold[s]   = WH_TENSOR_NONE;
        r->pinned[s] = 0;
    }
    r->n_fifo = 0;
    if (r->inflight < 0) return;
    int s  = r->inflight;
    int rc = wh_stream_wait();           /* bounded, and the invalidate happens here */
    r->inflight = -1;
    if (rc != 0) { r->rc = WH_ENG_E_STREAM; r->state[s] = WH_WRING_EMPTY; return; }
    r->state[s]     = WH_WRING_READY;
    r->bytes_moved += r->bytes[s];
    s_wr_bytes     += r->bytes[s];
}

/* Graph binding */
static int region_addr_for_const(uint32_t tidx, wh_npu_region_t *reg, uint16_t gflags)
{
    const wh_tensor_desc *t = wh_model_tensor(tidx);
    if (!t) return WH_ENG_E_MISSING;
    reg->bytes = t->bytes;

    if (t->tier == WH_TIER_STREAM) {
        /* Deliberately left unbound. wh_eng_bind_ring() supplies the ring slot; running with it
         * unbound is caught in assemble_regions(). */
        reg->addr = 0;
        reg->port = WH_NPU_PORT_SRAM;
        return WH_ENG_OK;
    }
    if (t->tier == WH_TIER_PSRAM) {
        /* Only reachable over the EXT AXI port, and whether the EXT port decodes 0xA0000000 on this
         * silicon is unproven (wh_npu.h). The graph has to have opted in. */
        if (!(gflags & WH_GF_EXT_WEIGHTS) && !(wh_engine_ctrl() & WH_ENG_C_NO_STREAM))
            return WH_ENG_E_RESIDENCY;
        reg->addr = (uint64_t)(uintptr_t)wh_model_blob(t);
        reg->port = WH_NPU_PORT_EXT;
        return reg->addr ? WH_ENG_OK : WH_ENG_E_MISSING;
    }
    if (t->tier == WH_TIER_MRAM) {
        /* In place. The U85 reaches MRAM only over its EXT port; its SRAM port faults on it. */
        reg->addr = (uint64_t)(uintptr_t)wh_model_blob(t);
        reg->port = WH_NPU_PORT_EXT;
        return reg->addr ? WH_ENG_OK : WH_ENG_E_MISSING;
    }
    uint8_t *p = 0;
    int rc = res_promote(tidx, t, &p);
    if (rc != WH_ENG_OK) return rc;
    reg->addr = (uint64_t)(uintptr_t)p;
    reg->port = WH_NPU_PORT_SRAM;
    return WH_ENG_OK;
}

const wh_graph_io *wh_eng_graph_io(const wh_graph_desc *g, int is_output, uint32_t sig_index)
{
    uint32_t gi = wh_model_graph_index(g);
    if (gi == WH_TENSOR_NONE || !s_io_tab) return 0;
    const wh_graph_io *hit = 0;
    for (uint32_t i = 0; i < s_io_n; i++) {
        const wh_graph_io *r = &s_io_tab[i];
        if (r->graph_index == (uint16_t)gi && r->is_output == (uint8_t)(is_output ? 1 : 0) &&
            r->io_index == sig_index) {
            if (hit) return 0;                 /* two rows for one IO: ambiguous, refuse */
            hit = r;
        }
    }
    return hit;
}

/* Every GRAPH_IO row of the bound graph into b->in[] / b->out[]. The whole contract of section 1
 * that concerns IO is checked here, once, so the per-invocation path never has to. */
static int io_resolve(wh_eng_bind *b, uint32_t need)
{
    const wh_graph_desc *g = b->g;
    uint32_t gi = wh_model_graph_index(g);
    if (gi == WH_TENSOR_NONE) return WH_ENG_E_MISSING;
    if (!s_io_tab) return WH_ENG_E_CONTRACT;          /* no table, no scales, no offsets: refuse */

    uint32_t seen[2] = { 0, 0 };
    for (uint32_t i = 0; i < s_io_n; i++) {
        const wh_graph_io *r = &s_io_tab[i];
        if (r->graph_index != (uint16_t)gi) continue;
        if (r->is_output > 1u) return WH_ENG_E_CONTRACT;
        uint32_t k = r->is_output;
        uint32_t s = r->io_index;
        if (s >= WH_ENG_MAX_IO) return WH_ENG_E_CONTRACT;
        if (seen[k] & (1u << s)) return WH_ENG_E_CONTRACT;           /* duplicate row */
        seen[k] |= 1u << s;

        uint32_t esz = wh_q_esz(r->dtype);
        if (r->region != g->arena_region) return WH_ENG_E_CONTRACT;
        if (esz == 0 || r->bytes == 0 || (r->bytes % esz) != 0u) return WH_ENG_E_CONTRACT;
        if (r->offset > need || r->bytes > need - r->offset) return WH_ENG_E_CONTRACT;
        if (!(r->scale > 0.0f)) return WH_ENG_E_CONTRACT;           /* no grid, no numbers */

        wh_eng_io *io = k ? &b->out[s] : &b->in[s];
        io->ptr    = b->arena + r->offset;
        io->offset = r->offset;
        io->bytes  = r->bytes;
        io->dtype  = r->dtype;
        io->scale  = r->scale;
        io->zp     = r->zero_point;
    }

    /* Dense: sig 0..n-1 and nothing else. A hole is a packer that dropped an IO, and binding the
     * rest would run the graph with one input left as whatever the arena held. */
    for (uint32_t k = 0; k < 2; k++) {
        uint32_t m = seen[k];
        if (m == 0 || (m & (m + 1u)) != 0u) return WH_ENG_E_CONTRACT;
    }
    b->n_in  = (uint8_t)__builtin_popcount(seen[0]);
    b->n_out = (uint8_t)__builtin_popcount(seen[1]);

    for (uint32_t a = 0; a < b->n_in; a++)
        for (uint32_t c = a + 1u; c < b->n_in; c++) {
            uint32_t a0 = b->in[a].offset, a1 = a0 + b->in[a].bytes;
            uint32_t c0 = b->in[c].offset, c1 = c0 + b->in[c].bytes;
            if (a0 < c1 && c0 < a1) return WH_ENG_E_CONTRACT;        /* inputs overlap */
        }
    return WH_ENG_OK;
}

int wh_eng_bind_graph(wh_eng_bind *b, uint16_t graph_id, uint16_t part,
                      uint8_t *arena, uint32_t arena_bytes)
{
    if (!b) return WH_ENG_E_ARG;
    memset(b, 0, sizeof *b);
    b->w_tensor = WH_TENSOR_NONE;

    const wh_graph_desc *g = wh_model_graph(graph_id, part);
    if (!g) return WH_ENG_E_MISSING;

    /* The region rule. Two regions: weights, then the arena. Anything else is an artifact this
     * dispatch model cannot drive, and a region nobody binds resolves against base 0. */
    if (g->n_regions != 2u || g->arena_region != 1u) return WH_ENG_E_CONTRACT;
    if (g->region_tensor[1] != WH_TENSOR_NONE) return WH_ENG_E_CONTRACT;
    if (g->region_tensor[0] == WH_TENSOR_NONE) return WH_ENG_E_CONTRACT;   /* a BOUND region */

    const wh_tensor_desc *cms = wh_model_tensor(g->cms_tensor);
    if (!cms || cms->kind != WH_KIND_CMS || cms->bytes == 0) return WH_ENG_E_CONTRACT;
    const wh_tensor_desc *wt = wh_model_tensor(g->region_tensor[0]);
    if (!wt) return WH_ENG_E_MISSING;
    if (wt->kind != WH_KIND_WEIGHTS) return WH_ENG_E_CONTRACT;

    /* The command stream has to be on-chip. wh_npu.c's ethosu_config_select() routes the command
     * stream to MEM_ATTR[0], the SRAM port, unconditionally. A PSRAM command stream would be
     * fetched through a port that does not map it, which arrives as STATUS bit 2 and looks like a
     * corrupt stream. So promote it, whatever tier it claims. */
    uint8_t *cms_p = res_lookup(g->cms_tensor);
    if (!cms_p) {
        wh_tensor_desc forced = *cms;
        if (forced.tier == WH_TIER_PSRAM || forced.tier == WH_TIER_STREAM)
            forced.tier = WH_TIER_SRAM;
        int rc = res_promote(g->cms_tensor, &forced, &cms_p);
        if (rc != WH_ENG_OK) return rc;
    }
    if (!wh_mem_is_onchip(cms_p)) return WH_ENG_E_RESIDENCY;

    b->g               = g;
    b->model.cms       = cms_p;
    b->model.cms_bytes = cms->bytes;
    b->model.nn_macs   = g->nn_macs;
    b->model.name      = 0;
    b->n_regions       = g->n_regions;

    /* Every input and output lives in the arena, so a graph without one is not a graph. */
    uint32_t need = g->arena_bytes;
    if (need == 0) return WH_ENG_E_CONTRACT;
    if (arena) {
        if (arena_bytes < need) return WH_ENG_E_MEM;
        if (!wh_mem_span_ok(arena, need)) return WH_ENG_E_MEM;
        if (arena != s_memo_arena || arena_bytes > s_memo_bytes) {
            wh_cache_clean_invalidate(arena, arena_bytes);
            s_memo_arena = arena;
            s_memo_bytes = arena_bytes;
        }
    } else {
        arena = wh_eng_arena_alloc(WH_BANK_SRAM0, need);
        if (!arena) return WH_ENG_E_MEM;
        arena_bytes = need;
    }
    b->arena       = arena;
    b->arena_bytes = arena_bytes;

    b->regions[1].addr  = (uint64_t)(uintptr_t)arena;
    b->regions[1].bytes = need;
    b->regions[1].port  = WH_NPU_PORT_SRAM;

    b->w_tensor = g->region_tensor[0];
    int rc = region_addr_for_const(b->w_tensor, &b->regions[0], g->flags);
    if (rc != WH_ENG_OK) return rc;

    return io_resolve(b, need);
}

int wh_eng_io_get(wh_eng_bind *b, int is_output, uint32_t sig_index, wh_eng_io *io)
{
    if (!io) return WH_ENG_E_ARG;
    if (!b || !b->g) { memset(io, 0, sizeof *io); return WH_ENG_E_ARG; }
    uint32_t n = is_output ? b->n_out : b->n_in;
    if (sig_index >= n) { memset(io, 0, sizeof *io); return WH_ENG_E_CONTRACT; }
    *io = is_output ? b->out[sig_index] : b->in[sig_index];
    return WH_ENG_OK;
}

int wh_eng_io_in(wh_eng_bind *b, uint32_t sig_index, wh_eng_io *io)
{
    int rc = wh_eng_io_get(b, 0, sig_index, io);
    if (rc != WH_ENG_OK) return rc;
    b->in_dirty |= 1u << sig_index;
    return WH_ENG_OK;
}

int wh_eng_copy_in(wh_eng_bind *b, uint32_t sig_index, const void *src, uint32_t bytes)
{
    wh_eng_io io;
    int rc = wh_eng_io_in(b, sig_index, &io);
    if (rc != WH_ENG_OK) return rc;
    if (!src) return WH_ENG_E_ARG;
    if (bytes != io.bytes) return WH_ENG_E_GEOMETRY;
    if (wh_mem_is_psram(src)) return psram_copy(io.ptr, (const uint8_t *)src, bytes, bytes);
    uint64_t t0 = wh_time_now();
    memcpy(io.ptr, src, bytes);
    s_t[WH_ENG_T_COPY] += (uint32_t)(wh_time_now() - t0);
    return WH_ENG_OK;
}

int wh_eng_copy_out(wh_eng_bind *b, uint32_t sig_index, void *dst, uint32_t bytes)
{
    wh_eng_io io;
    int rc = wh_eng_io_get(b, 1, sig_index, &io);
    if (rc != WH_ENG_OK) return rc;
    if (!dst) return WH_ENG_E_ARG;
    if (bytes != io.bytes) return WH_ENG_E_GEOMETRY;
    memcpy(dst, io.ptr, bytes);
    return WH_ENG_OK;
}

int wh_eng_bind_ring(wh_eng_bind *b, wh_wring *r)
{
    /* A NULL ring is legal: stu_kv and head_tier0 carry SRAM-resident blobs, already
     * promoted at bind time, and there is nothing for a ring to do. A NULL ring meeting a blob
     * that does need streaming is still a hard WH_ENG_E_RESIDENCY, below. */
    if (!b || !b->g) return WH_ENG_E_ARG;
    const wh_tensor_desc *t = wh_model_tensor(b->w_tensor);
    if (!t) return WH_ENG_E_MISSING;
    if (t->tier != WH_TIER_STREAM) { b->w_ring = 0; return WH_ENG_OK; }

    if (wh_engine_ctrl() & WH_ENG_C_NO_STREAM) {
        /* An A/B: the NPU reads the weights in place out of PSRAM over the EXT AXI port.
         * Unproven on this silicon. Off unless asked for. */
        const uint8_t *p = wh_model_blob(t);
        if (!p) return WH_ENG_E_MISSING;
        b->regions[0].addr  = (uint64_t)(uintptr_t)p;
        b->regions[0].bytes = t->bytes;
        b->regions[0].port  = WH_NPU_PORT_EXT;
        b->w_ring = 0;
        return WH_ENG_OK;
    }
    if (!r) return WH_ENG_E_RESIDENCY;
    void *p = wh_wring_claim(r, b->w_tensor);
    if (!p) return (r->rc == WH_ENG_E_STREAM) ? WH_ENG_E_STREAM : WH_ENG_E_RESIDENCY;
    b->regions[0].addr  = (uint64_t)(uintptr_t)p;
    b->regions[0].bytes = t->bytes;
    b->regions[0].port  = WH_NPU_PORT_SRAM;
    b->w_ring = r;
    return WH_ENG_OK;
}

void wh_eng_release_ring(wh_eng_bind *b)
{
    /* w_ring is kept: it is what makes a run after this release fail wring_holds() instead of
     * dispatching onto a slot that may already hold the next graph's weights. */
    if (b && b->w_ring) wh_wring_release(b->w_ring, b->w_tensor);
}

int wh_eng_bind_tensor(wh_eng_bind *b, uint32_t region_index, uint32_t tensor_index, wh_wring *r)
{
    if (!b || !b->g || region_index >= b->n_regions) return WH_ENG_E_ARG;
    if (region_index == b->g->arena_region) return WH_ENG_E_CONTRACT;
    const wh_tensor_desc *t = wh_model_tensor(tensor_index);
    if (!t) return WH_ENG_E_MISSING;
    b->w_tensor = tensor_index;
    if (t->tier == WH_TIER_STREAM) return wh_eng_bind_ring(b, r);
    b->w_ring = 0;
    return region_addr_for_const(tensor_index, &b->regions[region_index], b->g->flags);
}

/* Dispatch
 *
 * assemble_regions / record / maintain_after are NOINLINE on purpose: each is called from both
 * wh_eng_run and the begin/join pair, and keeping each a named function in the ELF lets the
 * per-invocation software path be counted by name. Without it -O2 inlines maintain_after
 * (MEASURED on this build).
  */
#define WH_ENG_NOINLINE __attribute__((noinline))

/* The idle hook (wh_engine.h). NULL on every one-shot run, and `if (s_idle) s_idle();` against a
 * static that no one-shot path ever writes is a predictable not-taken branch per invocation, and
 * the dispatch path does nothing else.
 *
 * Why it is called here and nowhere else. Dispatch is the only place in the pipeline that both
 * (a) recurs at millisecond granularity through a whole window and (b) is owned by the engine
 * rather than by a stage, so a hook here reaches the encoder, the cross-attention graphs and every
 * decoder step without any of those three files knowing it exists.
 *
 * What it costs the profile. The hook runs inside whichever wh_stage_ctx bucket is open, so in
 * live mode R_ENC_CYC and R_DEC_CYC include the mel frames pumped during them. Every cycle is
 * still counted exactly once, so the buckets stay exhaustive and non-overlapping; what changes is
 * that in live mode they are wall time inside the stage rather than the stage's own arithmetic.
 * wh_mel_cycles() is the mel kernel's own total and is unaffected either way. */
static wh_eng_idle_fn s_idle;

void wh_eng_set_idle(wh_eng_idle_fn fn) { s_idle = fn; }

static inline void eng_idle(void)
{
    if (!s_idle) return;
    uint64_t t0 = wh_time_now();
    s_idle();
    s_t[WH_ENG_T_IDLE] += (uint32_t)(wh_time_now() - t0);
}

static int  assemble_regions(wh_eng_bind *b, wh_npu_region_t *out) WH_ENG_NOINLINE;
static void record(wh_eng_bind *b, wh_npu_id_t dev, uint32_t tag,
                   const wh_npu_perf_t *perf) WH_ENG_NOINLINE;
static void maintain_after(wh_eng_bind *b) WH_ENG_NOINLINE;

static int assemble_regions(wh_eng_bind *b, wh_npu_region_t *out)
{
    for (uint32_t i = 0; i < b->n_regions; i++) out[i] = b->regions[i];

    /* The weights must still be where the bind put them. With a one-slot ring the slot is refilled
     * by the very next graph's request, so a stale bind would otherwise run on another layer's
     * weights -- no fault, just a different model. */
    if (b->w_ring && !wring_holds(b->w_ring, b->w_tensor, out[0].addr))
        return WH_ENG_E_RESIDENCY;

    for (uint32_t i = 0; i < b->n_regions; i++) {
        if (out[i].addr == 0) return (i == 0) ? WH_ENG_E_RESIDENCY : WH_ENG_E_CONTRACT;
        if (out[i].port == WH_NPU_PORT_SRAM) {
            /* A region base plus its length must lie inside one bank. Pointer validity one address
             * at a time does not catch a characterisation run's "past roughly 7 MB it faults". */
            if (!wh_mem_span_ok((const void *)(uintptr_t)out[i].addr, out[i].bytes))
                return WH_ENG_E_MEM;
        }
    }
    return WH_ENG_OK;
}

static void record(wh_eng_bind *b, wh_npu_id_t dev, uint32_t tag, const wh_npu_perf_t *perf)
{
    const wh_graph_desc *g = b->g;
    uint32_t slot = ((uint32_t)g->id < WH_ENG_AGG_SLOTS) ? (uint32_t)g->id : (WH_ENG_AGG_SLOTS - 1u);

    s_last_gid  = g->id;
    s_last_part = g->part;
    s_last_tile = tag;
    if (perf->status & WH_NPU_ST_FAULTS) { s_npu_status = perf->status; s_npu_faults++; }

    if (s_agg) {
        wh_eng_agg *a = &s_agg[slot];
        a->invocations++;
        uint64_t c = (uint64_t)a->npu_cyc_lo | ((uint64_t)a->npu_cyc_hi << 32);
        c += perf->cycles;      a->npu_cyc_lo = (uint32_t)c; a->npu_cyc_hi = (uint32_t)(c >> 32);
        uint64_t m = (uint64_t)a->mac_lo | ((uint64_t)a->mac_hi << 32);
        m += perf->mac_active;  a->mac_lo = (uint32_t)m;     a->mac_hi = (uint32_t)(m >> 32);
        uint64_t w = (uint64_t)a->wall_lo | ((uint64_t)a->wall_hi << 32);
        w += perf->wall_cycles; a->wall_lo = (uint32_t)w;    a->wall_hi = (uint32_t)(w >> 32);
        if (perf->status & WH_NPU_ST_FAULTS) a->faults++;
    }

    s_trace_seen++;
    if (s_trace && s_trace_used < s_trace_cap) {
        wh_eng_rec *rec = &s_trace[s_trace_used++];
        rec->graph_id   = g->id;
        rec->part       = g->part;
        rec->tile       = (uint16_t)tag;
        rec->dev        = (uint8_t)dev;
        rec->status_lo  = (uint8_t)(perf->status & 0xFFu);
        rec->npu_cycles = sat32(perf->cycles);
        rec->mac_active = perf->mac_active;
    }

    /* DISPATCH overhead. Only meaningful with the PMU on. */
    if (perf->cycles && perf->wall_cycles > perf->cycles) {
        uint32_t ovh = sat32(perf->wall_cycles - perf->cycles);
        if (ovh < s_ovh_min) s_ovh_min = ovh;
        if (ovh > s_ovh_max) s_ovh_max = ovh;
        s_ovh_sum += ovh;
        s_ovh_n++;
    }
}

/* Rule 1 of the cache contract: clean exactly the input slices the CPU was handed since the last
 * run. A slice copied in by DMA was already invalidated by wh_stream_wait(); cleaning it again is
 * harmless on write-through SRAM. */
static void maintain_before(wh_eng_bind *b)
{
    uint32_t m = b->in_dirty;
    while (m) {
        uint32_t s = (uint32_t)__builtin_ctz(m);
        m &= m - 1u;
        wh_npu_publish(b->in[s].ptr, b->in[s].bytes);
    }
    b->in_dirty = 0;
}

/* Rule 2: invalidate every output slice. Reading one back without this returns whatever L1 held
 * for that address -- for a graph run once per token, the previous token's value. */
static void maintain_after(wh_eng_bind *b)
{
    for (uint32_t j = 0; j < b->n_out; j++)
        wh_npu_consume(b->out[j].ptr, b->out[j].bytes);
}

int wh_eng_run(wh_eng_bind *b, wh_npu_id_t dev, uint32_t tag)
{
    if (!b || !b->g) return WH_ENG_E_ARG;
    /* Before the dispatch, not after: wh_npu_run() blocks, so draining the PCM ring here is what
     * bounds how full it can be when the core comes back. */
    eng_idle();
    wh_npu_region_t regs[WH_NPU_MAX_REGIONS];
    int rc = assemble_regions(b, regs);
    if (rc != WH_ENG_OK) { s_rc = rc; return rc; }

    uint64_t t0 = wh_time_now();
    maintain_before(b);
    uint64_t t1 = wh_time_now();

    wh_npu_perf_t perf;
    memset(&perf, 0, sizeof perf);
    int nrc = wh_npu_run(dev, &b->model, regs, b->n_regions, &perf);
    uint64_t t2 = wh_time_now();
    s_t[WH_ENG_T_CLEAN] += (uint32_t)(t1 - t0);
    s_t[WH_ENG_T_NPU]   += (uint32_t)(t2 - t1);
    record(b, dev, tag, &perf);
    if (nrc != WH_NPU_OK) {
        s_npu_status = perf.status;
        s_rc = WH_ENG_E_NPU;
        return WH_ENG_E_NPU;
    }
    maintain_after(b);
    s_t[WH_ENG_T_INVAL] += (uint32_t)(wh_time_now() - t2);
    return WH_ENG_OK;
}

/* The asynchronous pair. Same accounting. The regions are assembled into a per-device copy at
 * begin(), so the caller must not rebind between begin and join. */
static wh_npu_region_t s_async_regs[WH_NPU_COUNT][WH_NPU_MAX_REGIONS];

int wh_eng_begin(wh_eng_bind *b, wh_npu_id_t dev, uint32_t tag)
{
    if (!b || !b->g || (unsigned)dev >= WH_NPU_COUNT) return WH_ENG_E_ARG;
    eng_idle();
    (void)tag;
    int rc = assemble_regions(b, s_async_regs[dev]);
    if (rc != WH_ENG_OK) { s_rc = rc; return rc; }
    maintain_before(b);
    int nrc = wh_npu_begin(dev, &b->model, s_async_regs[dev], b->n_regions);
    if (nrc != WH_NPU_OK) { s_rc = WH_ENG_E_NPU; return WH_ENG_E_NPU; }
    return WH_ENG_OK;
}

int wh_eng_join(wh_eng_bind *b, wh_npu_id_t dev, uint32_t tag)
{
    if (!b || !b->g || (unsigned)dev >= WH_NPU_COUNT) return WH_ENG_E_ARG;
    /* The one call that genuinely overlaps: the NPU is running and wh_npu_end() is about to spin
     * on STATUS, so the frames pumped here are free. */
    eng_idle();
    wh_npu_perf_t perf;
    memset(&perf, 0, sizeof perf);
    int nrc = wh_npu_end(dev, &perf);
    record(b, dev, tag, &perf);
    if (nrc != WH_NPU_OK) { s_npu_status = perf.status; s_rc = WH_ENG_E_NPU; return WH_ENG_E_NPU; }
    maintain_after(b);
    return WH_ENG_OK;
}

/* argmax on the M55 -- the one decoder operator the U85 cannot take.
 *
 * Vela's verbatim rejection: aten.argmax is "Not included in BaseTOSASupportList or a registered
 * tosa_support_check" and has a "Non-constant int64 input". So it runs here, and it
 * runs with Helium: two passes, because extracting the lane index of a vector maximum is what MVE
 * does not do in one instruction. Pass 1 is vmaxvq_p, pass 2 is vcmpeqq_m against that maximum and
 * a count-trailing-zeros on the predicate.
 *
 * The scalar twin is not optional: a fast, subtly wrong hand-written MVE kernel produces entirely plausible token ids and only a same-silicon comparison
 * catches it. E_ARGMAX_BAD must be 0.
  */
uint32_t wh_argmax_i8_scalar(const int8_t *p, uint32_t n)
{
    if (!p || n == 0) return 0;
    int32_t best = p[0]; uint32_t bi = 0;
    for (uint32_t i = 1; i < n; i++) if (p[i] > best) { best = p[i]; bi = i; }
    return bi;
}

uint32_t wh_argmax_i16_scalar(const int16_t *p, uint32_t n)
{
    if (!p || n == 0) return 0;
    int32_t best = p[0]; uint32_t bi = 0;
    for (uint32_t i = 1; i < n; i++) if (p[i] > best) { best = p[i]; bi = i; }
    return bi;
}

#if WH_ENG_MVE
uint32_t wh_argmax_i8(const int8_t *p, uint32_t n)
{
    if (!p || n == 0) return 0;
    int8_t best = -128;
    uint32_t i = 0, k = n;
    while (k > 0) {
        mve_pred16_t pr = vctp8q(k);
        int8x16_t v = vldrbq_z_s8(p + i, pr);
        int8_t m = vmaxvq_p_s8(best, v, pr);
        if (m > best) best = m;
        uint32_t step = (k >= 16u) ? 16u : k;
        i += step; k -= step;
    }
    i = 0; k = n;
    while (k > 0) {
        mve_pred16_t pr = vctp8q(k);
        int8x16_t v = vldrbq_z_s8(p + i, pr);
        mve_pred16_t eq = vcmpeqq_m_n_s8(v, best, pr);
        if (eq) return i + (uint32_t)__builtin_ctz((unsigned)eq);   /* 1 predicate bit per byte */
        uint32_t step = (k >= 16u) ? 16u : k;
        i += step; k -= step;
    }
    return 0;
}

uint32_t wh_argmax_i16(const int16_t *p, uint32_t n)
{
    if (!p || n == 0) return 0;
    int16_t best = -32768;
    uint32_t i = 0, k = n;
    while (k > 0) {
        mve_pred16_t pr = vctp16q(k);
        int16x8_t v = vldrhq_z_s16(p + i, pr);
        int16_t m = vmaxvq_p_s16(best, v, pr);
        if (m > best) best = m;
        uint32_t step = (k >= 8u) ? 8u : k;
        i += step; k -= step;
    }
    i = 0; k = n;
    while (k > 0) {
        mve_pred16_t pr = vctp16q(k);
        int16x8_t v = vldrhq_z_s16(p + i, pr);
        mve_pred16_t eq = vcmpeqq_m_n_s16(v, best, pr);
        /* 16-bit lanes occupy two predicate bits each, so the lane is the bit index / 2. Getting
         * this wrong halves every index and still returns a valid-looking token id. */
        if (eq) return i + ((uint32_t)__builtin_ctz((unsigned)eq) >> 1);
        uint32_t step = (k >= 8u) ? 8u : k;
        i += step; k -= step;
    }
    return 0;
}
#else
uint32_t wh_argmax_i8 (const int8_t  *p, uint32_t n) { return wh_argmax_i8_scalar(p, n); }
uint32_t wh_argmax_i16(const int16_t *p, uint32_t n) { return wh_argmax_i16_scalar(p, n); }
#endif

/* Used by wh_decoder.c. Kept here so the twin counters live with the kernels they police. */
int wh_eng_argmax_checked(const void *logits, uint32_t n, uint8_t dtype,
                          int always_twin, uint32_t *out)
{
    uint32_t fast, slow;
    if (dtype == WH_DT_INT16) {
        fast = wh_argmax_i16((const int16_t *)logits, n);
        if (!always_twin && s_twin_cases) { *out = fast; return WH_ENG_OK; }
        slow = wh_argmax_i16_scalar((const int16_t *)logits, n);
    } else {
        fast = wh_argmax_i8((const int8_t *)logits, n);
        if (!always_twin && s_twin_cases) { *out = fast; return WH_ENG_OK; }
        slow = wh_argmax_i8_scalar((const int8_t *)logits, n);
    }
    s_twin_cases++;
    if (fast != slow) { s_twin_bad++; return WH_ENG_E_TWIN; }
    *out = fast;
    return WH_ENG_OK;
}
