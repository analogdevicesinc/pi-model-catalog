/* SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 Analog Devices, Inc.
 */
/*
 * External PSRAM for an ExecuTorch image whose program or input lives there
 * (sidecar pte_in_psram, input_in_psram). build.py links this file only into
 * such an image.
 *
 * Program. build.py lists the .pte as PSRAM file 0 and defines model_pte at its
 * PSRAM address, so the ExecuTorch loader and the Ethos-U85 read it in place.
 * board_init() computes the program's CRC-32 before main() reaches anything an
 * app calls, so the PSRAM has to answer before board_init() runs: the
 * constructor below brings it up and stages the files (the host side of the
 * session is unchanged; it stages whenever the mailbox state reads 5).
 *
 * Input (E8FW_PSRAM_INPUT). The host writes the input at the start of zone B,
 * which holds the ExecuTorch pools once the method is loaded and is unused
 * until then. The constructor copies it to the PSRAM at E8FW_PSRAM_INPUT_OFFSET,
 * past the files, so the app reads it from there for the whole run while the
 * pools take zone B. board_init() checks a host input against the zone A input
 * window, so the constructor clears in_len, and the wrapper around
 * e8fw_npu_init() (the next thing board_init() does, linked with
 * --wrap=e8fw_npu_init) points the mailbox at the PSRAM copy.
 *
 * The landing buffer for staging is the top E8FW_LANDING_BYTES of zone B,
 * above the input.
 *
 * The Ethos-U85 reads a PSRAM program's command stream and weights through
 * its external AXI port (ethosu_config_select below).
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

#ifndef E8FW_LANDING_BYTES
#error "E8FW_LANDING_BYTES comes from build.py"
#endif

extern uint8_t __e8_zone_b_start[];
extern uint8_t __e8_zone_b_end[];

#ifdef E8FW_PSRAM_INPUT
#ifndef E8FW_PSRAM_INPUT_OFFSET
#error "E8FW_PSRAM_INPUT_OFFSET comes from build.py"
#endif
static uint32_t psram_in_addr, psram_in_len;
#endif

__attribute__((constructor)) static void e8fw_psram_image_init(void)
{
    /* The host sets go before it starts the core; wait as board_init() does
     * for a host that has not yet. */
    while (e8fw_mailbox.go != E8FW_GO) { __NOP(); }
    e8fw_mailbox.magic = E8FW_MAGIC;
    e8fw_mailbox.version = E8FW_VERSION;
    e8fw_mailbox.state = E8FW_STATE_RUNNING;
    /* The cycle counter, for the staging session's timeout; board_init()
     * restarts it from zero. */
    CoreDebug->DEMCR |= CoreDebug_DEMCR_TRCENA_Msk;
    DWT->CYCCNT = 0;
    DWT->CTRL |= DWT_CTRL_CYCCNTENA_Msk;

    uint8_t *landing = __e8_zone_b_end - E8FW_LANDING_BYTES;
#ifdef E8FW_PSRAM_INPUT
    uintptr_t a = e8fw_mailbox.in_addr, n = e8fw_mailbox.in_len;
    if (n && (a < (uintptr_t)__e8_zone_b_start || a + n > (uintptr_t)landing || a + n < a))
        e8fw_fail(E8FW_ERR_INPUT, (uint32_t)a, "input outside the zone B input window");
#endif

    (void)e8fw_psram_load(landing, E8FW_LANDING_BYTES);

#ifdef E8FW_PSRAM_INPUT
    if (n) {
        if (n > E8FW_PSRAM_SIZE - E8FW_PSRAM_INPUT_OFFSET)
            e8fw_fail(E8FW_ERR_INPUT, (uint32_t)n, "input larger than the PSRAM past the files");
        uint8_t *dst = (uint8_t *)(uintptr_t)(E8FW_PSRAM_BASE + E8FW_PSRAM_INPUT_OFFSET);
        const uint8_t *src = (const uint8_t *)a;
        SCB_InvalidateDCache_by_Addr((void *)(uintptr_t)src, (int32_t)n);   /* the host wrote it behind the cache */
        __DSB();
        memcpy(dst, src, n);
        SCB_CleanDCache_by_Addr(dst, (int32_t)n);
        __DSB();
        psram_in_addr = (uint32_t)(uintptr_t)dst;
        psram_in_len = (uint32_t)n;
        e8fw_mailbox.in_len = 0;   /* restored by the e8fw_npu_init wrapper */
    }
#endif
}

/* The Ethos-U85 AXI port for each command stream and region base: the SRAM port
 * (MEM_ATTR 0) for on-chip SRAM and the external port (MEM_ATTR 2, the driver's
 * default for it) for the PSRAM, which the SRAM port does not reach. Replaces
 * the SRAM-only choice in runtime/ethosu_glue.c, whose definition build.py
 * makes weak in this image's copy of that object. */
unsigned int ethosu_config_select(uint64_t address, int index)
{
    (void)index;
    return (address >= E8FW_PSRAM_BASE && address < E8FW_PSRAM_BASE + E8FW_PSRAM_SIZE) ? 2u : 0u;
}

int __real_e8fw_npu_init(void);

int __wrap_e8fw_npu_init(void)
{
#ifdef E8FW_PSRAM_INPUT
    if (psram_in_len) {
        e8fw_mailbox.in_addr = psram_in_addr;
        e8fw_mailbox.in_len = psram_in_len;
    }
#endif
    return __real_e8fw_npu_init();
}
