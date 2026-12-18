/* SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 Analog Devices, Inc.
 */
/*
 * External PSRAM for sample-mode images whose sidecar lists `psram` files.
 *
 * The DK-E8 carries a 64 MB AP Memory APS512XXN octal PSRAM on OSPI0, mapped
 * for execute-in-place at 0xA0000000. The board's JP7 jumper must be at 1.8 V
 * (pins 1-2): at the 3.3 V default the PSRAM is held in reset and never answers.
 *
 * build.py places the sidecar's files one after another from the start of
 * PSRAM, each on a 4 KiB boundary, and compiles their offsets, sizes and
 * CRC-32s into e8fw_psram_regions[]. e8fw_psram_load() checks every region and,
 * when one differs, sets the mailbox state to E8FW_STATE_STAGING and receives
 * the files from the host through a landing buffer in SRAM (the protocol below);
 * e8link.py is the host side. The PSRAM keeps its contents across a core reset
 * and loses them at power-off, so a file is staged once per power cycle.
 *
 * Staging protocol, through e8fw_stage (DTCM; its address is the sidecar's
 * memory.stage). The device fills every device word and writes `magic` last.
 * For each chunk the host writes the bytes into the landing buffer, then
 * dst_off, len, fnv (FNV-1a 32 of the chunk), then seq (a new value), then
 * cmd = 1. The device range-checks it, copies it to PSRAM, reads it back and
 * writes ack_fnv, ack_rc and ack_seq (last). cmd = 2 ends the session and
 * cmd = 3 aborts it. The device then checks every region again.
 */
#ifndef E8FW_PSRAM_H
#define E8FW_PSRAM_H

#include <stdint.h>

#define E8FW_PSRAM_BASE       0xA0000000u
#define E8FW_PSRAM_SIZE       (64u * 1024u * 1024u)
#define E8FW_PSRAM_MAX_REGIONS 8u

/* Mailbox state while the image waits for the host to stage external memory. */
#define E8FW_STATE_STAGING    5u
/* Mailbox error codes beyond those in e8fw_mailbox.h. */
#define E8FW_ERR_PSRAM        10u   /* the PSRAM did not come up (detail: the init step) */
#define E8FW_ERR_STAGE        11u   /* staging failed or a region still differs (detail: rc or region mask) */

#define E8FW_STAGE_MAGIC      0x52533845u   /* 'E8SR' */
#define E8FW_STAGE_VERSION    1u
#define E8FW_STAGE_CMD_IDLE   0u
#define E8FW_STAGE_CMD_CHUNK  1u
#define E8FW_STAGE_CMD_DONE   2u
#define E8FW_STAGE_CMD_ABORT  3u
#define E8FW_STAGE_TIMEOUT_S  300u   /* the host may be silent this long between chunks */

#define E8FW_STAGE_E_TIMEOUT  (-1)
#define E8FW_STAGE_E_ABORT    (-2)
#define E8FW_STAGE_E_RANGE    (-3)
#define E8FW_STAGE_E_FNV      (-4)

typedef struct {
    uint32_t offset;   /* from E8FW_PSRAM_BASE */
    uint32_t bytes;
    uint32_t crc32;    /* zlib CRC-32 of the file */
} e8fw_psram_region_t;

/* Written by build.py from the sidecar's psram list, in that order. */
extern const e8fw_psram_region_t e8fw_psram_regions[];
extern const uint32_t e8fw_psram_region_count;

typedef struct {
    /* 0x00 */ volatile uint32_t magic;       /* device, written last */
    /* 0x04 */ volatile uint32_t version;     /* device */
    /* 0x08 */ volatile uint32_t need;        /* device: bit i = region i differs and must be staged */
    /* 0x0C */ volatile uint32_t buf;         /* device: landing buffer address */
    /* 0x10 */ volatile uint32_t buf_len;     /* device: landing buffer bytes */
    /* 0x14 */ volatile uint32_t dst_base;    /* device: E8FW_PSRAM_BASE */
    /* 0x18 */ volatile uint32_t timeout_s;   /* device */
    /* 0x1C */ volatile uint32_t ack_seq;     /* device, written last per chunk */
    /* 0x20 */ volatile uint32_t ack_rc;      /* device: 0 or E8FW_STAGE_E_* */
    /* 0x24 */ volatile uint32_t ack_fnv;     /* device: FNV-1a 32 of the chunk as read back from PSRAM */
    /* 0x28 */ volatile uint32_t bytes;       /* device: bytes committed so far */
    /* 0x2C */ volatile uint32_t staged;      /* device: bit i = region i was staged in this run */
    /* 0x30 */ volatile uint32_t cmd;         /* host */
    /* 0x34 */ volatile uint32_t seq;         /* host */
    /* 0x38 */ volatile uint32_t dst_off;     /* host: from dst_base */
    /* 0x3C */ volatile uint32_t len;         /* host */
    /* 0x40 */ volatile uint32_t fnv;         /* host */
    /* 0x44 */ volatile uint32_t device_id;   /* device: PSRAM mode register 2 (low byte 0xDE: APS512) */
    /* 0x48 */ volatile uint32_t crc[E8FW_PSRAM_MAX_REGIONS]; /* device: CRC-32 of each region as last checked */
} e8fw_stage_t;

extern e8fw_stage_t e8fw_stage;

/* Bring up OSPI0 and the PSRAM. Returns 0, or a negative step code. */
int e8fw_psram_init(void);

/* Bring up the PSRAM and make every region hold its file, staging through
 * `landing` (an SRAM buffer the app lends for the duration) when a region
 * differs. Ends the run with E8FW_ERR_PSRAM or E8FW_ERR_STAGE on failure.
 * Returns the mask of regions staged in this run, 0 when the PSRAM already
 * held every file. */
uint32_t e8fw_psram_load(uint8_t *landing, uint32_t landing_bytes);

/* The start of region i in the PSRAM window. */
const uint8_t *e8fw_psram_region(uint32_t i);

/* zlib CRC-32, table-driven (the table is built on first use). */
uint32_t e8fw_crc32_fast(uint32_t crc, const uint8_t *p, uint32_t n);

#endif
