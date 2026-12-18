/* SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 Analog Devices, Inc.
 */
/*
 * Host <-> firmware contract for E8 sample-mode images, version 2.
 *
 * The mailbox is the first 4 KiB of DTCM (0x20000000), fixed by
 * link/e8_hp_sample.ld. Every field is little-endian. The host zeroes the
 * mailbox, fills the "host" fields, writes `go` last and starts the core. The
 * firmware writes `state` last when it finishes.
 *
 * The warm-call fields (0x08C, 0x0C4-0x0E7) sit in bytes every host zeroes,
 * so a host that does not know them leaves warm_req at 0 (the image's
 * default), and an image that does not write them leaves them 0 (no warm
 * figure).
 *
 * e8link.py mirrors these offsets.
 */
#ifndef E8FW_MAILBOX_H
#define E8FW_MAILBOX_H

#include <stdint.h>

#define E8FW_MAGIC          0x57463845u  /* 'E8FW' */
#define E8FW_VERSION        2u
#define E8FW_GO             0xC0DE0001u

#define E8FW_STATE_BOOT     0u
#define E8FW_STATE_WAIT     1u
#define E8FW_STATE_RUNNING  2u
#define E8FW_STATE_DONE     3u
#define E8FW_STATE_ERROR    4u

#define E8FW_IN_PCM16       1u   /* int16 mono PCM, in_rate Hz */
#define E8FW_IN_RGB888      2u   /* in_h x in_w x 3 uint8 */
#define E8FW_IN_F32         3u   /* in_h rows x in_w channels, float32, row-major */
#define E8FW_IN_BYTES       4u   /* opaque bytes the app parses itself */

#define E8FW_OUT_NONE       0u
#define E8FW_OUT_PCM16      1u   /* int16 mono PCM at the input rate */
#define E8FW_OUT_F32        2u   /* float32 values (a vector, a map, a sequence) */
#define E8FW_OUT_TEXT       3u   /* UTF-8 text, for answers longer than the result line */
#define E8FW_OUT_BYTES      4u   /* opaque bytes */

/* error codes (mailbox.error) */
#define E8FW_ERR_NONE       0u
#define E8FW_ERR_NO_GO      1u
#define E8FW_ERR_INPUT      2u
#define E8FW_ERR_PTE_LOAD   3u
#define E8FW_ERR_METHOD     4u
#define E8FW_ERR_EXECUTE    5u
#define E8FW_ERR_NPU_INIT   6u
#define E8FW_ERR_FAULT      7u
#define E8FW_ERR_APP_EXIT   8u
#define E8FW_ERR_ABORT      9u

/* warm_req (host): 0 asks for the image's default number of warm calls
 * (E8FW_WARM_CALLS), E8FW_WARM_OFF for none, any other value for that many
 * (at most E8FW_WARM_MAX). */
#define E8FW_WARM_OFF       0xFFFFFFFFu

/* timing (firmware), bit flags */
#define E8FW_TIMING_WARM       (1u << 0)  /* the image repeated (or tried to repeat) the first call; unset with E8FW_WARM_OFF */
#define E8FW_TIMING_SAME_OUT   (1u << 1)  /* every warm call wrote the cold call's outputs, bit for bit */
#define E8FW_TIMING_NO_INPUT   (1u << 2)  /* not repeated: an input could not be restored as the app set it */
#define E8FW_TIMING_BUDGET     (1u << 3)  /* stopped early at the image's cycle budget */
#define E8FW_TIMING_OUT_DIFF   (1u << 4)  /* stopped: a warm call's outputs differed from the cold call's */
#define E8FW_TIMING_SATURATED  (1u << 5)  /* a call ran past 2^32 cycles; its count reads 0xFFFFFFFF */

#define E8FW_RESULT_CAP     512u
#define E8FW_LOG_CAP        3328u

typedef struct {
    /* 0x000 */ volatile uint32_t magic;          /* firmware */
    /* 0x004 */ volatile uint32_t version;        /* firmware */
    /* 0x008 */ volatile uint32_t state;          /* firmware, written last */
    /* 0x00C */ volatile uint32_t go;             /* host, written last */
    /* 0x010 */ volatile uint32_t pte_addr;       /* firmware: where the image put the program */
    /* 0x014 */ volatile uint32_t pte_len;        /* firmware */
    /* 0x018 */ volatile uint32_t in_addr;        /* host */
    /* 0x01C */ volatile uint32_t in_len;         /* host, bytes */
    /* 0x020 */ volatile uint32_t in_format;      /* host, E8FW_IN_* */
    /* 0x024 */ volatile uint32_t in_w;           /* host (RGB888) */
    /* 0x028 */ volatile uint32_t in_h;           /* host (RGB888) */
    /* 0x02C */ volatile uint32_t in_rate;        /* host (PCM16) */
    /* 0x030 */ volatile uint32_t out_addr;       /* firmware */
    /* 0x034 */ volatile uint32_t out_cap;        /* firmware, bytes */
    /* 0x038 */ volatile uint32_t out_len;        /* firmware, bytes */
    /* 0x03C */ volatile uint32_t out_format;     /* firmware, E8FW_OUT_* */
    /* 0x040 */ volatile uint32_t out_lead;       /* firmware: output samples before the first input-aligned one */
    /* 0x044 */ volatile uint32_t pte_crc32;      /* firmware, over pte_addr..+pte_len */
    /* 0x048 */ volatile uint32_t npu_invocations;
    /* 0x04C */ volatile uint32_t npu_cycles_last;
    /* 0x050 */ volatile uint64_t npu_cycles_total;
    /* 0x058 */ volatile uint32_t npu_cycles_min;
    /* 0x05C */ volatile uint32_t npu_cycles_max;
    /* 0x060 */ volatile uint32_t npu_active_last;
    /* 0x064 */ volatile uint32_t mac_active_last;
    /* 0x068 */ volatile uint32_t error;          /* E8FW_ERR_* */
    /* 0x06C */ volatile uint32_t et_error;       /* executorch Error code, or fault CFSR */
    /* 0x070 */ volatile uint64_t cpu_cycles_total; /* DWT CYCCNT, GO to done */
    /* 0x078 */ volatile uint32_t fault_pc;
    /* 0x07C */ volatile uint32_t log_len;        /* bytes written to log[] (wraps at E8FW_LOG_CAP) */
    /* 0x080 */ volatile uint32_t cycles_log_addr; /* firmware: uint32 NPU cycles per invocation */
    /* 0x084 */ volatile uint32_t cycles_log_n;    /* firmware: entries written (capped at cycles_log_cap) */
    /* 0x088 */ volatile uint32_t cycles_log_cap;  /* firmware */
    /* 0x08C */ volatile uint32_t warm_req;       /* host: warm calls wanted, see E8FW_WARM_OFF */
    /* 0x090 */ volatile uint64_t npu_active_total; /* firmware: NPU_ACTIVE summed over every call */
    /* 0x098 */ volatile uint64_t mac_active_total; /* firmware: MAC_ACTIVE summed over every call */
    /* 0x0A0 */ volatile uint32_t exec_calls;     /* firmware: method executions (one per inference) */
    /* 0x0A4 */ volatile uint32_t exec_cycles_last; /* firmware: CPU cycles of the last execute, start to end */
    /* 0x0A8 */ volatile uint64_t exec_cycles_total; /* firmware: CPU cycles summed over every execute */
    /* 0x0B0 */ volatile uint32_t exec_cycles_min;
    /* 0x0B4 */ volatile uint32_t exec_cycles_max;
    /* 0x0B8 */ volatile uint32_t exec_log_addr;  /* firmware: uint32 CPU cycles per execute */
    /* 0x0BC */ volatile uint32_t exec_log_n;     /* firmware: entries written (capped at exec_log_cap) */
    /* 0x0C0 */ volatile uint32_t exec_log_cap;   /* firmware */
    /* 0x0C4 */ volatile uint32_t timing;         /* firmware: E8FW_TIMING_* flags */
    /* 0x0C8 */ volatile uint32_t exec_cold_cycles; /* firmware: CPU cycles of the first execute of the run, on the
                                                   caches the app's set_input calls left (the runtime reads no
                                                   tensor before it) */
    /* 0x0CC */ volatile uint32_t warm_calls;     /* firmware: timed repeats of the first call (exec log 1..warm_calls) */
    /* 0x0D0 */ volatile uint32_t warm_cycles_p50; /* firmware: median CPU cycles of those repeats */
    /* 0x0D4 */ volatile uint32_t warm_cycles_min;
    /* 0x0D8 */ volatile uint32_t warm_cycles_max;
    /* 0x0DC */ volatile uint32_t warm_npu_calls;  /* firmware: Ethos-U jobs inside the repeats */
    /* 0x0E0 */ volatile uint64_t warm_npu_cycles_total; /* firmware: their NPU cycles, summed */
    /* 0x0E8 */ volatile uint32_t reserved0[6];
    /* 0x100 */ char result[E8FW_RESULT_CAP];    /* one JSON object, NUL-terminated */
    /* 0x300 */ char log[E8FW_LOG_CAP];          /* firmware log ring */
} e8fw_mailbox_t;

#ifdef __cplusplus
static_assert(sizeof(e8fw_mailbox_t) == 0x1000, "mailbox must be 4 KiB");
#else
_Static_assert(sizeof(e8fw_mailbox_t) == 0x1000, "mailbox must be 4 KiB");
#endif

#ifdef __cplusplus
extern "C" {
#endif
extern e8fw_mailbox_t e8fw_mailbox;
#ifdef __cplusplus
}
#endif

#endif
