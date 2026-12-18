/* SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 Analog Devices, Inc.
 */
/*
 * PSRAM regions: the check at every run and the host staging session
 * (protocol in e8fw_psram.h, host side in e8link.py).
 *
 * The host writes SRAM and DTCM through the debug port, behind the data cache:
 * the landing buffer is invalidated before the device reads it, and every PSRAM
 * write (write-back cacheable in the DFP's MPU table) is cleaned out and
 * invalidated before it is read back. e8fw_stage sits in DTCM, which the cache
 * does not cover.
 */
#include <stdint.h>
#include <string.h>

#include <RTE_Components.h>
#include CMSIS_device_header

#include "board_hal.h"
#include "e8fw_internal.h"
#include "e8fw_mailbox.h"
#include "e8fw_psram.h"
#include "e8fw_sample.h"

#define CORE_HZ 400000000ull

e8fw_stage_t e8fw_stage __attribute__((used, aligned(16)));

/* ---- CRC-32 (zlib), four bytes per step --------------------------------- */

static uint32_t crc_tab[4][256] __attribute__((section(".e8_bulk"), aligned(32)));
static uint8_t crc_ready;

static void crc_build(void)
{
    for (uint32_t i = 0; i < 256u; i++) {
        uint32_t c = i;
        for (int k = 0; k < 8; k++) c = (c >> 1) ^ (0xEDB88320u & (0u - (c & 1u)));
        crc_tab[0][i] = c;
    }
    for (uint32_t i = 0; i < 256u; i++)
        for (int t = 1; t < 4; t++)
            crc_tab[t][i] = (crc_tab[t - 1][i] >> 8) ^ crc_tab[0][crc_tab[t - 1][i] & 0xFFu];
    crc_ready = 1;
}

uint32_t e8fw_crc32_fast(uint32_t crc, const uint8_t *p, uint32_t n)
{
    if (!crc_ready) crc_build();
    uint32_t c = ~crc;
    while (n && ((uintptr_t)p & 3u)) { c = crc_tab[0][(c ^ *p++) & 0xFFu] ^ (c >> 8); n--; }
    for (; n >= 4u; n -= 4u, p += 4) {
        uint32_t w;
        memcpy(&w, p, 4);
        c ^= w;
        c = crc_tab[3][c & 0xFFu] ^ crc_tab[2][(c >> 8) & 0xFFu] ^
            crc_tab[1][(c >> 16) & 0xFFu] ^ crc_tab[0][c >> 24];
    }
    while (n--) c = crc_tab[0][(c ^ *p++) & 0xFFu] ^ (c >> 8);
    return ~c;
}

static uint32_t fnv1a(const uint8_t *p, uint32_t n)
{
    uint32_t h = 2166136261u;
    for (uint32_t i = 0; i < n; i++) { h ^= p[i]; h *= 16777619u; }
    return h;
}

/* ---- cache helpers ------------------------------------------------------ */

static void dc_invalidate(const void *p, uint32_t n)
{
    if (n) SCB_InvalidateDCache_by_Addr((void *)(uintptr_t)p, (int32_t)n);
    __DSB();
}

static void dc_clean(const void *p, uint32_t n)
{
    __DSB();
    if (n) SCB_CleanDCache_by_Addr((void *)(uintptr_t)p, (int32_t)n);
    __DSB();
}

/* ---- regions ------------------------------------------------------------ */

const uint8_t *e8fw_psram_region(uint32_t i)
{
    return (const uint8_t *)(uintptr_t)(E8FW_PSRAM_BASE + e8fw_psram_regions[i].offset);
}

/* CRC every region against the table; returns the mask of the ones that differ. */
static uint32_t check_regions(void)
{
    uint32_t bad = 0;
    for (uint32_t i = 0; i < e8fw_psram_region_count; i++) {
        const e8fw_psram_region_t *r = &e8fw_psram_regions[i];
        const uint8_t *p = e8fw_psram_region(i);
        uint32_t crc = 0;
        dc_invalidate(p, r->bytes);
        for (uint32_t off = 0; off < r->bytes; off += 0x100000u) {
            uint32_t n = r->bytes - off < 0x100000u ? r->bytes - off : 0x100000u;
            crc = e8fw_crc32_fast(crc, p + off, n);
            (void)e8fw_cycles();          /* keep the 64-bit cycle count across CYCCNT wraps */
        }
        e8fw_stage.crc[i] = crc;
        if (crc != r->crc32) bad |= 1u << i;
    }
    return bad;
}

/* ---- the staging session ------------------------------------------------ */

static int stage_session(uint8_t *landing, uint32_t landing_bytes, uint32_t need)
{
    e8fw_stage_t *s = &e8fw_stage;
    uint32_t last_seq = 0, bytes = 0;
    int rc;

    s->magic = 0;
    s->version = E8FW_STAGE_VERSION;
    s->need = need;
    s->buf = (uint32_t)(uintptr_t)landing;
    s->buf_len = landing_bytes;
    s->dst_base = E8FW_PSRAM_BASE;
    s->timeout_s = E8FW_STAGE_TIMEOUT_S;
    s->ack_seq = 0;
    s->ack_rc = 0;
    s->ack_fnv = 0;
    s->bytes = 0;
    s->cmd = E8FW_STAGE_CMD_IDLE;
    s->seq = 0;
    __DSB();
    s->magic = E8FW_STAGE_MAGIC;
    __DSB();
    e8fw_mailbox.state = E8FW_STATE_STAGING;
    __DSB();
    board_uart_printf("e8fw: psram regions 0x%lx differ; waiting for the host to stage them\r\n",
                      (unsigned long)need);

    const uint64_t timeout = (uint64_t)E8FW_STAGE_TIMEOUT_S * CORE_HZ;
    uint64_t last = e8fw_cycles();
    for (;;) {
        uint32_t cmd = s->cmd, seq = s->seq;
        if (cmd == E8FW_STAGE_CMD_DONE) { rc = 0; break; }
        if (cmd == E8FW_STAGE_CMD_ABORT) { rc = E8FW_STAGE_E_ABORT; break; }
        if (cmd == E8FW_STAGE_CMD_CHUNK && seq != last_seq) {
            uint32_t off = s->dst_off, len = s->len, want = s->fnv;
            if (len == 0u || len > landing_bytes || off > E8FW_PSRAM_SIZE || len > E8FW_PSRAM_SIZE - off) {
                rc = E8FW_STAGE_E_RANGE;
                s->ack_rc = (uint32_t)rc;
                s->ack_seq = seq;
                break;
            }
            uint8_t *dst = (uint8_t *)(uintptr_t)(E8FW_PSRAM_BASE + off);
            dc_invalidate(landing, len);          /* the host wrote it behind the cache */
            memcpy(dst, landing, len);
            dc_clean(dst, len);
            dc_invalidate(dst, len);
            uint32_t got = fnv1a(dst, len);
            s->ack_fnv = got;
            if (got != want) {
                rc = E8FW_STAGE_E_FNV;
                s->ack_rc = (uint32_t)rc;
                s->ack_seq = seq;
                break;
            }
            bytes += len;
            last_seq = seq;
            s->bytes = bytes;
            s->ack_rc = 0;
            __DSB();
            s->ack_seq = seq;
            __DSB();
            last = e8fw_cycles();
            continue;
        }
        for (volatile int d = 0; d < 2000; d++) { }
        if (e8fw_cycles() - last > timeout) { rc = E8FW_STAGE_E_TIMEOUT; break; }
    }
    s->magic = 0;
    e8fw_mailbox.state = E8FW_STATE_RUNNING;
    __DSB();
    board_uart_printf("e8fw: staging %s, %lu B\r\n", rc ? "failed" : "done", (unsigned long)bytes);
    return rc;
}

uint32_t e8fw_psram_load(uint8_t *landing, uint32_t landing_bytes)
{
    int rc = e8fw_psram_init();
    if (rc) e8fw_fail(E8FW_ERR_PSRAM, (uint32_t)-rc, "psram init failed");
    if (e8fw_psram_region_count > E8FW_PSRAM_MAX_REGIONS)
        e8fw_fail(E8FW_ERR_STAGE, e8fw_psram_region_count, "too many psram regions");
    uint32_t need = check_regions();
    uint32_t staged = 0;
    if (need) {
        rc = stage_session(landing, landing_bytes, need);
        if (rc) e8fw_fail(E8FW_ERR_STAGE, (uint32_t)rc, "psram staging failed");
        staged = need;
        need = check_regions();
        if (need) e8fw_fail(E8FW_ERR_STAGE, need, "psram differs from the staged files");
    }
    e8fw_stage.staged = staged;
    board_uart_printf("e8fw: psram id 0x%08lx, %lu region(s) ok, staged 0x%lx\r\n",
                      (unsigned long)e8fw_stage.device_id, (unsigned long)e8fw_psram_region_count,
                      (unsigned long)staged);
    return staged;
}
