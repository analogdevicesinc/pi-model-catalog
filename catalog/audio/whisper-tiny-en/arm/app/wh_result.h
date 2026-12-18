/* The device -> host result block, the host -> device boot-control block, and the token buffer.
 *
 * FROZEN INTERFACE. python/whisper_base_e8/link.py mirrors every index in this file, so change
 * both together. Add words at the end. Never renumber: a silent renumber does not crash, it
 * reinterprets every published number, which is the worst failure this kit can have.
 *
 * Why a raw SRAM block and not a UART protocol. The app is Secure-Enclave booted, so no host
 * process is attached when it starts; and entering OSPI0 XIP wedges the SWD debug link until the
 * traffic stops. The host resets the board, waits, then reads the block once. R_STATUS is written
 * Last, so a partially-filled block is never mistaken for a finished run.
 *
 * Where it lives. The 8 KiB at the bottom of SRAM0, by the platform layer's convention: results
 * go at 0x02001000 and the host tooling assumes it. whisper-e8 keeps that and adds one block:
 *
 *   0x02000000  256 B   NPU stager control block. Reserved, not used by the app. A host stager
 *                       driving a hijack-loaded runner writes its control block here, and leaving
 *                       the address free lets the app image and that path share one memory map.
 *   0x02001000  256 B   WH_RES_ADDR        64 words, device -> host
 *   0x02001100   64 B   WH_BOOT_CTRL_ADDR  16 words, host -> device. It does **not** survive a
 *                       reset, MEASURED: a block written before an nRESET pulse reads back as
 *                       noise afterwards (DD9E58CF 62844109 2383033C ... -- neither zero, nor the
 *                       self-test's address-seeded pattern, so something in the SE boot path owns
 *                       low SRAM across a reset). A block written before the reset is lost, and
 *                       the device runs on its compile-time defaults with R_BOOT_CTRL = 0.
 *                       The protocol is: pulse nRESET, then write this block, B_MAGIC LAST AND
 *                       ALONE, while read_boot_ctrl() waits BOOT_CTRL_WAIT_MS for that magic.
 *                       MEASURED on this silicon at 4 MHz SWD over 8 arms: the debug bus accepts
 *                       its first write at 107.8 to 118.4 ms after the nRESET rising edge, so
 *                       a single read of the block at about t+110.3 ms falls inside that range and
 *                       sees the flags 2 times in 8. A host read-back of the block passes even
 *                       then, because a write that arrives a moment late still reads back: that
 *                       check cannot see this failure and only R_BOOT_CTRL can, which is why the
 *                       caller verifies it against what it asked for rather than believing the
 *                       request. reset_and_arm() also zeroes the block first, so residue cannot
 *                       masquerade as a successful arm.
 *   0x02001200   64 B   WH_STAGE_CTRL_ADDR 16 words, PSRAM staging handshake (platform/stage_rx.c)
 *   0x02001300 2048 B   WH_TOKENS_ADDR     512 token ids, device -> host
 *   0x02002000          SRAM0 arena origin (platform/wh_mem.h)
 *
 * The token buffer is a separate block rather than a tail of the result block because Whisper
 * emits far more tokens than a 16-word array could hold, and because a result block past 64
 * words would collide with the boot-control block the host tooling agrees on.
 *
 * SRAM is mapped Normal Write-Through by the vendor MPU table, so stores reach the array without
 * an explicit clean and the debug AHB port sees them. wh_cache_publish() cleans anyway: relying on
 * an MPU attribute this image does not own is exactly the kind of assumption that fails silently.
 */
#ifndef WH_RESULT_H
#define WH_RESULT_H

#include <stdint.h>

/* ---- block offsets ------------------------------------------------------------------------- */
/* The blocks sit at fixed offsets from WH_HOST_BASE. In the DK-E8 image (E8_SAMPLE_MODE) the base
 * is wh_host_area, 8 KiB the app owns (app.c), and the host reads the run's answer from the board
 * support's output buffer instead; otherwise it is the bottom of SRAM0, as the table above lays
 * out. */
#define WH_STAGER_CTRL_OFF  0x0000u       /* reserved for a host stager; the app does not use it   */
#define WH_RES_OFF          0x1000u
#define WH_BOOT_CTRL_OFF    0x1100u
#define WH_STAGE_CTRL_OFF   0x1200u
#define WH_TOKENS_OFF       0x1300u
#define WH_HOST_AREA_BYTES  0x2000u

#ifdef E8_SAMPLE_MODE
extern uint32_t wh_host_area[WH_HOST_AREA_BYTES / 4u];
#define WH_HOST_BASE        ((uintptr_t)(void *)wh_host_area)
#else
#define WH_HOST_BASE        0x02000000u
#endif
#define WH_STAGER_CTRL_ADDR (WH_HOST_BASE + WH_STAGER_CTRL_OFF)
#define WH_RES_ADDR         (WH_HOST_BASE + WH_RES_OFF)
#define WH_BOOT_CTRL_ADDR   (WH_HOST_BASE + WH_BOOT_CTRL_OFF)
#define WH_STAGE_CTRL_ADDR  (WH_HOST_BASE + WH_STAGE_CTRL_OFF)
#define WH_TOKENS_ADDR      (WH_HOST_BASE + WH_TOKENS_OFF)

#define WH_RES_WORDS        64u
#define WH_TOKEN_CAP        512u          /* words at WH_TOKENS_ADDR                              */

#define WH_STATUS_DONE      0xD09ED09Eu

/* A run that cannot finish writes one of these to R_STATUS instead of WH_STATUS_DONE and
 * stops. The host must poll for "done or anything matching 0xBAD0____" -- polling for done alone
 * turns every abort into a timeout with no reason attached. The rest of the block is still valid
 * and says why. */
#define WH_STATUS_FAIL_MASK 0xFFFF0000u
#define WH_STATUS_FAIL_BASE 0xBAD00000u

#define WH_FAIL_ARENA       0xBAD00001u  /* a bank origin or bound is not what was linked         */
#define WH_FAIL_PSRAM       0xBAD00002u  /* psram_init() failed. JP7 on 1.8 V? SE-booted?         */
#define WH_FAIL_STAGE       0xBAD00003u  /* stage_rx handshake failed or timed out                */
#define WH_FAIL_IMAGE       0xBAD00004u  /* model image header/CRC rejected; see R_ERROR          */
#define WH_FAIL_RESIDENCY   0xBAD00005u  /* a tensor did not fit its tier. Never a silent fallback */
#define WH_FAIL_NPU_INIT    0xBAD00006u  /* ethosu_init() refused                                 */
#define WH_FAIL_NPU_RUN     0xBAD00007u  /* an invocation faulted; R_NPU_STATUS has the bits      */
/* Two producers, and the R_ERROR word is what tells them apart. Read it before you debug:
 *   R_ERROR tagged 0x53______  -> the platform self-test (wh_selftest.c). Decode it with
 *                                 WH_ST_ERR_CASE/reason/detail or python/whisper_base_e8/link.py's
 *                                 decode_selftest_error(); R_PHASE is WH_PHASE_SELFTEST (7).
 *   R_ERROR == -210 (WH_ENG_E_TWIN) -> an MVE kernel disagreed with its scalar twin
 *                                 (wh_engine.c's argmax twin); R_PHASE is 9 or 10.
 * Read the tag before suspecting a Helium kernel: 0x5314007A, for example, is the self-test's
 * T-ALLOC case on DTCM, a memory failure and not a kernel disagreement. */
#define WH_FAIL_SELFTEST    0xBAD00008u  /* a self-check failed; R_ERROR says WHICH -- see above  */
#define WH_FAIL_AUDIO       0xBAD00009u  /* no audio source, or the ring underran                 */
#define WH_FAIL_MEL         0xBAD0000Au  /* the front end could not produce a frame               */
#define WH_FAIL_STREAM      0xBAD0000Bu  /* the weight-stream DMA aborted or timed out            */
#define WH_FAIL_VERIFY      0xBAD0000Cu  /* A stage-verify request was SERVED and the
                                          * pipeline stopped on purpose: the engine block
                                          * at 0x02001B00 holds the address, length and CRC of the
                                          * published buffer, and R_ERROR holds the stage id. It is
                                          * a 0xBAD0____ code and not WH_STATUS_DONE because a
                                          * deliberately short run publishes zero tokens and zero
                                          * cycles in the later buckets, and a zero that is quoted
                                          * as a measurement is the failure this kit exists to
                                          * prevent.                                              */
#define WH_FAIL_UNIMPL      0xBAD000FFu  /* a phase with no implementation in this build ran    */
#define WH_FAIL_FAULT_BASE  0xBAD0F000u  /* fault handlers publish 0xBAD0F0tt, tt = IPSR exception */

/* R_CONFIG values, and the -DWH_CONFIG_ID the cproject sets. */
#define WH_CFG_SELFTEST  1u
#define WH_CFG_APP       2u

/* Result-block word indices. Explicitly numbered so a reordering edit is a visible conflict. */
enum {
    /* -- identity and outcome ------------------------------------------------------------- */
    R_STATUS          = 0,   /* WH_STATUS_DONE, or a 0xBAD0____ abort code. WRITTEN LAST.     */
    R_CONFIG          = 1,   /* WH_CFG_*                                                      */
    R_SCHEMA          = 2,   /* WH_RES_SCHEMA. The host refuses to decode a block it does not
                              * understand rather than mis-decoding it.                       */
    R_PHASE           = 3,   /* WH_PHASE_* reached; on an abort, the phase that aborted        */
    R_ERROR           = 4,   /* subsystem detail for the abort: driver rc, stage rc, etc.      */
    R_BOOT_CTRL       = 5,   /* the boot-control word actually in force (0 = compile defaults) */
    R_CORE_HZ         = 6,   /* 400000000                                                      */
    R_MPU_ATTR        = 7,   /* packed live MPU attributes, wh_cache.h                         */

    /* -- platform bring-up ---------------------------------------------------------------- */
    R_PSRAM_RC        = 8,   /* psram_init() return code (0 = ok)                              */
    R_PSRAM_ID        = 9,   /* mode-register-2; byte 0xDE identifies the APS512                */
    R_STAGE_RC        = 10,  /* stage_rx result: 0 = ok or not attempted, <0 = failure         */
    R_STAGE_CHUNKS    = 11,  /* chunks committed to PSRAM                                      */

    /* -- model image ---------------------------------------------------------------------- */
    R_IMAGE_MAGIC     = 12,  /* magic as read; must be WH_IMAGE_MAGIC                          */
    R_IMAGE_VERSION   = 13,
    R_IMAGE_BYTES     = 14,
    R_IMAGE_CRC       = 15,  /* CRC computed on device over the payload                        */
    R_IMAGE_TENSORS   = 16,
    R_IMAGE_GRAPHS    = 17,
    R_IMAGE_CRC_CYC   = 18,  /* cycles for the CRC pass -> effective PSRAM read bandwidth      */

    /* -- memory, per bank. wh_mem.h cuts the one contiguous 8 MiB SRAM aperture into SRAM0
       (6 MiB - 8 KiB @0x02002000) and SRAM1 (2 MiB @0x02600000); the seam is policy, not
       silicon, and wh_mem.h 1 has the measurement. R_SRAM0_HWM + R_SRAM1_HWM is what the
       WH_SRAM_COMBINED_LIMIT guard measures. */
    R_SRAM0_HWM       = 19,  /* high-water bytes, bank 0 (0x02000000)                          */
    R_SRAM1_HWM       = 20,  /* high-water bytes, bank 1 (0x02600000)                          */
    R_DTCM_HWM        = 21,
    R_SRAM0_CAP       = 22,  /* capacity, so the host never has to assume the linker's numbers  */
    R_SRAM1_CAP       = 23,
    R_DTCM_CAP        = 24,
    R_MEM_FAIL        = 25,  /* allocations that did not fit; reads 0 on a clean run.                        */
    R_PSRAM_USED      = 26,  /* bytes of the 64 MB window the staged image occupies            */

    /* -- NPU ------------------------------------------------------------------------------- */
    R_NPU_ID          = 27,  /* U85 ID register (MEASURED 0x20007001)                          */
    R_NPU_CONFIG      = 28,  /* U85 CONFIG register (MEASURED 0x20000118)                      */
    R_NPU2_ID         = 29,  /* ID register of the second NPU, at 0x400E1000                    */
    R_NPU_INVOCATIONS = 30,
    R_NPU_FAULTS      = 31,  /* reads 0 on a clean run                                                       */
    R_NPU_STATUS      = 32,  /* last STATUS. Bit 2 = ST_BUS = "the EXT port did not decode it"  */
    R_NPU_REGIONCFG   = 33,  /* as programmed; proves which port each region actually used      */
    R_NPU_CYC_LO      = 34,  /* 64-bit total NPU PMU cycles                                     */
    R_NPU_CYC_HI      = 35,
    R_NPU_MAC_LO      = 36,  /* 64-bit total MAC_ACTIVE -> array fill against nn_macs           */
    R_NPU_MAC_HI      = 37,
    R_NPU_WALL_LO     = 38,  /* 64-bit total M55 wall cycles across invocations. The difference
                              * from R_NPU_CYC is the per-invocation dispatch overhead.          */
    R_NPU_WALL_HI     = 39,

    /* -- per-stage cycles, 64-bit. Exhaustive and non-overlapping by construction so the sum
     *    is comparable across implementations. ---------------------------------------------- */
    R_MEL_CYC_LO      = 40,
    R_MEL_CYC_HI      = 41,
    R_STEM_CYC_LO     = 42,  /* conv stem (im2col + Linear), separated from the blocks because
                              * it is the MEASURED 99.7%-fill kernel and its own headline       */
    R_STEM_CYC_HI     = 43,
    R_ENC_CYC_LO      = 44,  /* the six encoder blocks                                          */
    R_ENC_CYC_HI      = 45,
    R_DEC_CYC_LO      = 46,  /* decoder body, all tokens                                        */
    R_DEC_CYC_HI      = 47,
    R_HEAD_CYC_LO     = 48,  /* bottleneck + tier-0 head + any tail read                        */
    R_HEAD_CYC_HI     = 49,
    R_TOTAL_CYC_LO    = 50,  /* the whole pipeline, boot-to-done                                */
    R_TOTAL_CYC_HI    = 51,

    /* -- weight streaming ------------------------------------------------------------------ */
    R_DMA_BYTES_LO    = 52,
    R_DMA_BYTES_HI    = 53,
    R_DMA_CYC_LO      = 54,  /* cycles inside transfers -> MB/s, computed by the host           */
    R_DMA_CYC_HI      = 55,
    R_DMA_STALL_CYC   = 56,  /* cycles compute actually waited on the stream                    */
    R_DMA_TRANSFERS   = 57,

    /* -- work done ------------------------------------------------------------------------- */
    R_AUDIO_SAMPLES   = 58,  /* int16 samples consumed                                          */
    R_MEL_FRAMES      = 59,  /* 80-bin columns produced                                         */
    R_ENC_WINDOWS     = 60,  /* encoder windows run                                             */
    R_TOKENS          = 61,  /* tokens emitted; ids are at WH_TOKENS_ADDR                        */
    R_SELFTEST_CASES  = 62,  /* on-device kernel-vs-scalar-twin comparisons run                  */
    R_SELFTEST_BAD    = 63,  /* comparisons that disagreed; reads 0 on a clean run.                           */
    /* 64 words exactly. A 65th word needs a second block, not a bigger one -- 0x02001100 is
     * the boot-control block and the whole repo agrees on that address. */
};

#define WH_RES_SCHEMA 1u

/* Phases, published in R_PHASE. Monotonic; on an abort the value names where it stopped. */
enum {
    WH_PHASE_BOOT     = 0,
    WH_PHASE_MEM      = 1,
    WH_PHASE_PSRAM    = 2,
    WH_PHASE_STAGE    = 3,
    WH_PHASE_IMAGE    = 4,
    WH_PHASE_RESIDENCY= 5,
    WH_PHASE_NPU_INIT = 6,
    WH_PHASE_SELFTEST = 7,
    WH_PHASE_MEL      = 8,
    WH_PHASE_ENCODER  = 9,
    WH_PHASE_DECODER  = 10,
    WH_PHASE_DONE     = 11
};

/* Boot-control block. Lets one flashed image answer several questions without a re-flash. SRAM is
 * APP_SRAM_NOINIT, so a word written over SWD survives the warm reset that makes the SE re-launch
 * the app. If the magic is absent (cold boot, or nobody wrote it) the compile-time defaults apply
 * and R_BOOT_CTRL publishes 0, so a result is never ambiguous about which policy produced it.
  */
#define WH_BOOT_MAGIC 0x48574243u   /* 'HWBC' */

enum {
    B_MAGIC    = 0,   /* WH_BOOT_MAGIC, else the whole block is ignored */
    B_FLAGS    = 1,   /* WH_BOOT_* below                                */
    B_MAX_TOK  = 2,   /* token cap; 0 = compile-time default            */
    B_WINDOW_S = 3,   /* encoder window in seconds; 0 = default (10)    */
    B_RESERVED = 4
};

#define WH_BOOT_SKIP_STAGE   (1u << 0)  /* PSRAM already holds a good image; do not re-stage    */
#define WH_BOOT_SKIP_CRC     (1u << 1)  /* skip the image CRC pass (bring-up only)              */
#define WH_BOOT_NO_SELFTEST  (1u << 2)  /* skip the DSP self-test -- for isolating a hang only  */
#define WH_BOOT_NPU_EXT      (1u << 3)  /* route weight regions to the EXT AXI port (an A/B).  
                                         * Unproven on this silicon. Off by default, always.    */
#define WH_BOOT_USE_U55      (1u << 4)  /* dispatch the offloadable graphs to the U55 instead   */
#define WH_BOOT_NO_STREAM    (1u << 5)  /* disable the DMA weight streamer (A/B for the stalls) */
#define WH_BOOT_PMU_OFF      (1u << 6)  /* stop resetting/reading the NPU PMU per invocation    */
#define WH_BOOT_ENC_30S      (1u << 7)  /* 30 s encoder window instead of 10 s  */
#define WH_BOOT_PLATFORM_ONLY (1u << 8) /* Stop after the platform self-test
                                         * and publish done with R_PHASE == WH_PHASE_SELFTEST.
                                         *
                                         * It exists so the self-test's MEASURED streaming rate has
                                         * somewhere unambiguous to go. R_DMA_BYTES / R_DMA_CYC are
                                         * fed by the streamer's own counters, which the encoder
                                         * also feeds; app.c resets them between the two. With
                                         * this flag the run ends before the reset, so those words
                                         * are the self-test's measurement and nothing else's.
                                         * Without it they are the pipeline's. Never both.        */
#define WH_BOOT_LIVE          (1u << 9) /* Live microphone mode. Capture from the
                                         * DevKit's own PDM microphones and decode a sliding mel
                                         * window over and over, publishing one record per window
                                         * into the live block (app/wh_live.h) for the host to poll
                                         * over SWD, instead of replaying WH_T_AUDIO_PCM once and
                                         * stopping. The run does not end on its own: it ends when
                                         * the host sets WH_LIVE_C_STOP, and only then does app.c
                                         * reach finish(). Every word of the result block still
                                         * means what it meant; the per-window numbers are in the
                                         * live block, because a result block that accumulated over
                                         * an unbounded number of windows would publish an average
                                         * nobody asked for next to a high-water nobody can place.
                                         *
                                         * The WH_BOOT_* bits are defined here and nowhere else,
                                         * and like the result block they are append-only: a new
                                         * flag takes the next free bit.                          */
#define WH_BOOT_LIVE_BLOB    (1u << 10) /* Replay in one boot. With WH_BOOT_LIVE, the
                                         * sliding window is fed from the staged WH_T_AUDIO_PCM
                                         * tensor instead of the PDM microphones, so a whole
                                         * recording decodes window after window in one run, with
                                         * one arm, one 336 KB stage and one whole-image CRC, where
                                         * replaying window by window pays all three per window. No PDM is initialised, probed or started,
                                         * which is also what lets it run on a board with no
                                         * working microphone.
                                         *
                                         * Unlike WH_BOOT_LIVE this run does end on its own, when
                                         * the tensor is exhausted and the last window it can fill
                                         * has been decoded. The host's stop bit and the liveness
                                         * deadline still work and still mean what they meant.
                                         *
                                         * Ignored unless WH_BOOT_LIVE is also set.                */

#endif /* WH_RESULT_H */
