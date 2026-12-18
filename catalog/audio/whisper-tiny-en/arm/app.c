/* whisper-tiny.en on the Alif Ensemble E8's Cortex-M55-HP: one recording in, its transcript's
 * token ids out.
 *
 * board_init -> request -> PSRAM (the board model, weights/whisper_tiny_en_e8.psram.bin) -> arenas
 * -> image -> the recording into PSRAM -> front end -> encoder -> decoder -> one record per window.
 * Single-threaded and polled. The Ethos-U85 runs the 39 programs the image carries, from their own
 * command streams, through the Arm Ethos-U core driver; the log-mel front end, the LayerNorms,
 * attention and the argmax run on the Cortex-M55.
 *
 * The request is 16 kHz mono int16 PCM behind a 16-byte header (wh_request_t). A recording of up
 * to one window of audio (10 s, WH_REQ_ONE_WINDOW, padded by the host to the 15 s encoder window)
 * is one window decoded once. A longer one is live mode's sliding window over the recording
 * (WH_BOOT_LIVE | WH_BOOT_LIVE_BLOB): 15 s windows carrying 10 s of audio each, a 7.5 s hop, and a
 * last window flush with the end. Either way the output is one 512-byte record per window, the
 * layout of arm/app/wh_live.h (LR_*), and the host merges overlapping windows on their token ids.
 *
 * Memory. The SRAM0 bank is a static arena in the image's bulk section, the DTCM bank a static
 * array, and the SRAM1 bank the input room behind the request: the recording is copied into the
 * PSRAM above the image first, so that room is free by the time anything is allocated from it.
 */
#include <stdint.h>
#include <stddef.h>
#include <string.h>

#include <RTE_Components.h>
#include CMSIS_device_header

#include "board_hal.h"
#include "e8fw_mailbox.h"
#include "e8fw_internal.h"
#include "e8fw_psram.h"
#include "e8fw_sample.h"

#include "wh_time.h"
#include "wh_mem.h"
#include "wh_cache.h"
#include "wh_npu.h"
#include "app/wh_result.h"
#include "app/wh_model.h"
#include "app/wh_audio.h"
#include "app/wh_stages.h"
#include "app/wh_engine.h"
#include "app/wh_live.h"

/* The request header. */
#define WH_REQ_MAGIC        0x31524857u   /* 'WHR1' */
#define WH_REQ_ONE_WINDOW   (1u << 0)     /* the recording fits one window: decode it once */
typedef struct {
    uint32_t magic;
    uint32_t samples;      /* int16 samples after the header */
    uint32_t audio;        /* of which the recording; the rest is the host's silence padding */
    uint32_t flags;        /* WH_REQ_* */
} wh_request_t;

/* E8FW_ERR_PTE_LOAD details: a setup step that failed. */
#define WH_ERR_ARENA        1u
#define WH_ERR_IMAGE        2u
#define WH_ERR_STREAM       3u
#define WH_ERR_PCM          4u
#define WH_ERR_AUDIO        5u

#ifndef WH_DEFAULT_WINDOW_S
#define WH_DEFAULT_WINDOW_S 15u        /* the encoder's window; at most 10 s of it is audio */
#endif
#ifndef WH_DEFAULT_MAX_TOKENS
#define WH_DEFAULT_MAX_TOKENS 128u
#endif
/* The arenas, cut to the measured high-water of a 30 s recording plus a margin. */
#ifndef WH_E8_SRAM0_BYTES
#define WH_E8_SRAM0_BYTES   6127616u
#endif
#ifndef WH_E8_DTCM_BYTES
#define WH_E8_DTCM_BYTES    704512u
#endif
/* Lent to e8fw_psram_load() out of the SRAM0 arena before anything is allocated from it. */
#define WH_E8_LANDING_BYTES (1u << 20)

/* The blocks wh_result.h lays out at fixed offsets: result, boot control, tokens, engine, live. */
uint32_t wh_host_area[WH_HOST_AREA_BYTES / 4u] __attribute__((aligned(32)));

static uint8_t s_sram0[WH_E8_SRAM0_BYTES] __attribute__((section(".e8_bulk"), aligned(64)));
static uint8_t s_dtcm[WH_E8_DTCM_BYTES] __attribute__((aligned(32)));

extern uint8_t __e8_input_start[], __e8_input_end[];

static volatile uint32_t *const RES  = (volatile uint32_t *)WH_RES_ADDR;
static volatile uint32_t *const BOOT = (volatile uint32_t *)WH_BOOT_CTRL_ADDR;

static wh_stage_ctx s_ctx;
static uint32_t s_windows;

static uint32_t ms(uint64_t cyc) { return (uint32_t)(cyc / (WH_CORE_HZ / 1000u)); }

/* Live mode publishes each window's record here as well as to its ring. */
void wh_live_record_out(const uint32_t *rec, uint32_t words)
{
    e8fw_output_append(rec, words * 4u, E8FW_OUT_BYTES);
    s_windows++;
}

static const int16_t *read_request(wh_request_t *rq)
{
    uint32_t n, fmt;
    const uint8_t *in = e8fw_input(&n, &fmt, NULL, NULL);
    if (fmt != E8FW_IN_BYTES || n < sizeof *rq) e8fw_fail(E8FW_ERR_INPUT, n, "input is not a request");
    memcpy(rq, in, sizeof *rq);
    if (rq->magic != WH_REQ_MAGIC) e8fw_fail(E8FW_ERR_INPUT, rq->magic, "bad request magic");
    if (rq->samples == 0u || rq->samples > (n - sizeof *rq) / 2u || rq->audio > rq->samples)
        e8fw_fail(E8FW_ERR_INPUT, rq->samples, "request sample count out of range");
    return (const int16_t *)(const void *)(in + sizeof *rq);
}

/* The engine's own return code is the detail, and the log names the last program it invoked. */
static void stage_fail(int rc, const char *what)
{
    board_uart_printf("%s: rc %d (status 0x%08lx), last graph %lu part %lu tile %lu\n", what, rc,
                      (unsigned long)wh_engine_stage_status(rc), (unsigned long)wh_engine_get(E_LAST_GID),
                      (unsigned long)wh_engine_get(E_LAST_PART), (unsigned long)wh_engine_get(E_LAST_TILE));
    e8fw_fail(E8FW_ERR_EXECUTE, (uint32_t)rc, what);
}

/* The one-window path's record: the window's ids in live mode's layout, so the host reads both
 * paths the same way. */
static void one_window_record(uint64_t cycles)
{
    static uint32_t rec[WH_LIVE_REC_WORDS];
    uint32_t n = s_ctx.tokens > WH_LIVE_REC_TOKENS ? WH_LIVE_REC_TOKENS : s_ctx.tokens;
    memset(rec, 0, sizeof rec);
    rec[LR_SEQ]    = 1u;
    rec[LR_FRAMES] = s_ctx.window_frames;
    rec[LR_SPEECH] = s_ctx.speech_frames;
    rec[LR_FLAGS]  = (s_ctx.tokens > WH_LIVE_REC_TOKENS) ? WH_LIVE_R_TRUNC : 0u;
    rec[LR_STOP]   = wh_engine_get(E_DEC_STOP_REASON);
    rec[LR_MS]     = ms(cycles);
    rec[LR_NTOK]   = s_ctx.tokens;
    for (uint32_t i = 0; i < n; i++) rec[LR_TOKENS + i] = s_ctx.token_ids[i];
    wh_live_record_out(rec, WH_LIVE_REC_WORDS);
}

int main(void)
{
    wh_request_t rq;

    board_init();                 /* waits for the host, starts the cycle counter, brings up the NPU */
    wh_time_init();
    wh_cache_enable();
    const int16_t *pcm = read_request(&rq);
    memset(wh_host_area, 0, sizeof wh_host_area);

    /* The board model. e8fw_psram_load() brings the PSRAM up, checks every file's CRC-32 and
     * stages what differs. */
    uint32_t staged = e8fw_psram_load(s_sram0, WH_E8_LANDING_BYTES);

    /* Arenas. SRAM1 is the whole input room, the request included: the recording moves to PSRAM
     * below before anything is allocated from it. */
    uint8_t *room = (uint8_t *)(((uintptr_t)__e8_input_start + 63u) & ~(uintptr_t)63u);
    wh_mem_bind(WH_BANK_SRAM0, s_sram0, s_sram0 + sizeof s_sram0);
    wh_mem_bind(WH_BANK_SRAM1, room, __e8_input_end);
    wh_mem_bind(WH_BANK_DTCM,  s_dtcm, s_dtcm + sizeof s_dtcm);
    {
        int rc = wh_mem_init();
        if (rc != 0) e8fw_fail(E8FW_ERR_PTE_LOAD, WH_ERR_ARENA, "arena layout");
    }

    /* The image. Its CRC is the board support's check, made above. */
    const wh_image_hdr *h;
    {
        int rc = wh_model_open((const void *)E8FW_PSRAM_BASE, E8FW_PSRAM_SIZE, 1, NULL);
        h = wh_model_header();
        if (rc != WH_MODEL_OK || !h) e8fw_fail(E8FW_ERR_PTE_LOAD, WH_ERR_IMAGE, "the PSRAM image is not usable");
        uint32_t used = (h->image_bytes + (WH_DMA_ALIGN - 1u)) & ~(WH_DMA_ALIGN - 1u);
        if (used >= E8FW_PSRAM_SIZE ||
            wh_psram_bank_open((void *)(uintptr_t)(E8FW_PSRAM_BASE + used), E8FW_PSRAM_SIZE - used) != 0)
            e8fw_fail(E8FW_ERR_PTE_LOAD, WH_ERR_PCM, "no PSRAM above the image");
    }

    /* The recording, into PSRAM above the image, where every reader of WH_T_AUDIO_PCM finds it. */
    {
        const uint32_t bytes = rq.samples * 2u;
        uint8_t *dst = (uint8_t *)wh_mem_alloc_aligned(WH_BANK_PSRAM, bytes, WH_DMA_ALIGN);
        if (!dst) e8fw_fail(E8FW_ERR_PTE_LOAD, WH_ERR_PCM, "the recording does not fit the PSRAM");
        memcpy(dst, pcm, bytes);
        wh_cache_clean(dst, bytes);
        wh_model_set_extern(WH_T_AUDIO_PCM, dst, bytes, rq.samples);
    }
    {
        int rc = wh_stream_init();
        if (rc != 0) e8fw_fail(E8FW_ERR_PTE_LOAD, WH_ERR_STREAM, "the weight streamer did not start");
    }

    /* What a host used to write into the boot-control block: the decoder's stop rules for every
     * run, and live mode over the recording for one longer than a window. */
    const int one = (rq.flags & WH_REQ_ONE_WINDOW) != 0u;
    uint32_t flags = one ? 0u : (WH_BOOT_LIVE | WH_BOOT_LIVE_BLOB);
    BOOT[B_FLAGS]       = flags;
    BOOT[B_MAX_TOK]     = WH_DEFAULT_MAX_TOKENS;
    BOOT[B_WINDOW_S]    = WH_DEFAULT_WINDOW_S;
    BOOT[WH_ENG_B_CTRL] = WH_ENG_C_STOP_RULES;
    BOOT[B_MAGIC]       = WH_BOOT_MAGIC;
    RES[R_BOOT_CTRL]    = flags;

    memset(&s_ctx, 0, sizeof s_ctx);
    s_ctx.window_frames = WH_DEFAULT_WINDOW_S * (WH_SAMPLE_RATE / WH_HOP);
    s_ctx.max_tokens    = WH_DEFAULT_MAX_TOKENS;
    s_ctx.boot_flags    = flags;
    s_ctx.npu           = WH_NPU_U85;
    s_ctx.token_ids     = (uint32_t *)WH_TOKENS_ADDR;
    s_ctx.token_cap     = WH_TOKEN_CAP;

    const uint64_t t0 = wh_time_now();
    if (one) {
        int rc = wh_audio_init(WH_BANK_SRAM1, 200, 1501, WH_MEL_CLAMP_WINDOW);
        if (rc != WH_AUDIO_OK) e8fw_fail(E8FW_ERR_PTE_LOAD, WH_ERR_AUDIO, "audio rings");
        if ((rc = wh_stage_frontend(&s_ctx)) != WH_STAGE_OK) stage_fail(rc, "front end");
        if ((rc = wh_stage_encoder(&s_ctx))  != WH_STAGE_OK) stage_fail(rc, "encoder");
        if ((rc = wh_stage_decoder(&s_ctx))  != WH_STAGE_OK) stage_fail(rc, "decoder");
        one_window_record(wh_time_now() - t0);
    } else {
        int rc = wh_live_capture_init();
        if (rc != WH_AUDIO_OK) e8fw_fail(E8FW_ERR_PTE_LOAD, WH_ERR_AUDIO, "audio rings");
        if ((rc = wh_live_run(&s_ctx)) != WH_STAGE_OK) stage_fail(rc, "sliding window");
    }
    const uint64_t t_run = wh_time_now() - t0;

    e8fw_result_printf("\"windows\":%lu,\"samples\":%lu,\"run_ms\":%lu,\"mel_ms\":%lu,\"stem_ms\":%lu,"
                       "\"encoder_ms\":%lu,\"decoder_ms\":%lu,\"head_ms\":%lu,\"sram0_hwm\":%lu,"
                       "\"sram1_hwm\":%lu,\"dtcm_hwm\":%lu,\"psram_staged\":%lu",
                       (unsigned long)s_windows, (unsigned long)rq.audio, (unsigned long)ms(t_run),
                       (unsigned long)ms(s_ctx.mel_cycles), (unsigned long)ms(s_ctx.stem_cycles),
                       (unsigned long)ms(s_ctx.enc_cycles), (unsigned long)ms(s_ctx.dec_cycles),
                       (unsigned long)ms(s_ctx.head_cycles),
                       (unsigned long)wh_mem_hwm(WH_BANK_SRAM0), (unsigned long)wh_mem_hwm(WH_BANK_SRAM1),
                       (unsigned long)wh_mem_hwm(WH_BANK_DTCM), (unsigned long)staged);
    e8fw_finish();
}
