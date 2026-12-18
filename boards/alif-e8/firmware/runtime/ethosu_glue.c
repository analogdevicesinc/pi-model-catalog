/* SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 Analog Devices, Inc.
 */
/*
 * Ethos-U driver glue for sample-mode images on the E8 M55-HP.
 *
 *   - the driver instance at the NPU's base from the device header: the
 *     global Ethos-U85-256 (NPU_HG_BASE), or with ETHOSU55 the M55-HP's
 *     core-local Ethos-U55-256 (NPU_HP_BASE); secure + privileged
 *   - every region and the command stream on the SRAM AXI port (config 0);
 *     the driver's defaults select the external port, which faults on SRAM
 *   - completion by polling the NPU STATUS register inside the semaphore wait,
 *     so no interrupt routing is needed
 *   - data cache maintenance around each job
 *   - PMU cycle, NPU-active and MAC-active counts for every job, recorded in
 *     the mailbox
 */
#include <stddef.h>
#include <stdint.h>

#include <RTE_Components.h>
#include CMSIS_device_header

#include "ethosu_driver.h"
#include "pmu_ethosu.h"

#include "e8fw_internal.h"

#ifndef E8FW_NPU_BASE
#if defined(ETHOSU55)
#define E8FW_NPU_BASE NPU_HP_BASE
#else
#define E8FW_NPU_BASE NPU_HG_BASE
#endif
#endif
#define NPU_STATUS (*(volatile uint32_t *)(E8FW_NPU_BASE + 0x04u))
#define ST_IRQ    (1u << 1)
#define ST_BUS    (1u << 2)
#define ST_CMDPE  (1u << 4)
#define ST_WD     (1u << 7)   /* U55 weight decoder fault; reserved (reads 0) on the U85 */
#define ST_ECC    (1u << 8)
#define ST_BRANCH (1u << 9)   /* U85 branch fault; reserved (reads 0) on the U55 */
#define ST_DONE   (ST_IRQ | ST_BUS | ST_CMDPE | ST_WD | ST_ECC | ST_BRANCH)

/* A job that has not finished after this many CPU cycles is reported as a
 * timeout by the driver (about 10 s at 400 MHz). */
#ifndef E8FW_NPU_TIMEOUT_CYCLES
#define E8FW_NPU_TIMEOUT_CYCLES 4000000000ull
#endif

static struct ethosu_driver npu;
/* PMU counts frozen the moment the job is seen to end, before the driver's
 * cache maintenance runs, so the cycle count covers the command stream the way
 * a bare register-level run measures it. */
static volatile uint8_t pmu_frozen;
static uint64_t frozen_ccnt;
static uint32_t frozen_act, frozen_mac;

int e8fw_npu_init(void) {
    return ethosu_init(&npu, (void *)E8FW_NPU_BASE, NULL, 0, 1, 1);
}

unsigned int ethosu_config_select(uint64_t address, int index) {
    (void)address;
    (void)index;
    return 0;
}

/* ---- cache ------------------------------------------------------------- */

void ethosu_flush_dcache(const uint64_t *base_addr, const size_t *base_addr_size, int num_base_addr) {
    (void)base_addr; (void)base_addr_size; (void)num_base_addr;
    SCB_CleanDCache();
}

void ethosu_invalidate_dcache(const uint64_t *base_addr, const size_t *base_addr_size, int num_base_addr) {
    (void)base_addr; (void)base_addr_size; (void)num_base_addr;
    SCB_CleanInvalidateDCache();
}

/* ---- semaphores: counting, and the driver's own one polls the NPU ------- */

typedef struct { volatile uint32_t count; } e8_sem_t;
static e8_sem_t sems[8];
static uint32_t n_sems;

void *ethosu_semaphore_create(void) {
    if (n_sems >= sizeof sems / sizeof sems[0]) return NULL;
    e8_sem_t *s = &sems[n_sems++];
    s->count = 0;
    return s;
}

void ethosu_semaphore_destroy(void *sem) { (void)sem; }

int ethosu_semaphore_give(void *sem) {
    ((e8_sem_t *)sem)->count++;
    return 0;
}

int ethosu_semaphore_take(void *sem, uint64_t timeout) {
    (void)timeout;
    e8_sem_t *s = (e8_sem_t *)sem;
    if (s->count == 0u && sem == npu.semaphore) {
        uint64_t t0 = e8fw_cycles();
        while (s->count == 0u) {
            if (NPU_STATUS & ST_DONE) {
                frozen_ccnt = ETHOSU_PMU_Get_CCNTR(&npu);
                frozen_act = ETHOSU_PMU_Get_EVCNTR(&npu, 0);
                frozen_mac = ETHOSU_PMU_Get_EVCNTR(&npu, 1);
                pmu_frozen = 1;
                ethosu_irq_handler(&npu);   /* clears the IRQ, gives the semaphore */
                break;
            }
            if (e8fw_cycles() - t0 > E8FW_NPU_TIMEOUT_CYCLES) return -1;
        }
    }
    while (s->count == 0u) { __NOP(); }
    s->count--;
    return 0;
}

/* ---- PMU per job ------------------------------------------------------- */

void ethosu_inference_begin(struct ethosu_driver *drv, void *user_arg) {
    (void)user_arg;
    pmu_frozen = 0;
    ETHOSU_PMU_Enable(drv);
    ETHOSU_PMU_Set_EVTYPER(drv, 0, ETHOSU_PMU_NPU_ACTIVE);
    ETHOSU_PMU_Set_EVTYPER(drv, 1, ETHOSU_PMU_MAC_ACTIVE);
    ETHOSU_PMU_CYCCNT_Reset(drv);
    ETHOSU_PMU_EVCNTR_ALL_Reset(drv);
    ETHOSU_PMU_CNTR_Enable(drv, ETHOSU_PMU_CCNT_Msk | ETHOSU_PMU_CNT1_Msk | ETHOSU_PMU_CNT2_Msk);
}

void ethosu_inference_end(struct ethosu_driver *drv, void *user_arg) {
    (void)user_arg;
    uint64_t cyc = pmu_frozen ? frozen_ccnt : ETHOSU_PMU_Get_CCNTR(drv);
    uint32_t act = pmu_frozen ? frozen_act : ETHOSU_PMU_Get_EVCNTR(drv, 0);
    uint32_t mac = pmu_frozen ? frozen_mac : ETHOSU_PMU_Get_EVCNTR(drv, 1);
    ETHOSU_PMU_CNTR_Disable(drv, ETHOSU_PMU_CCNT_Msk | ETHOSU_PMU_CNT1_Msk | ETHOSU_PMU_CNT2_Msk);
    e8fw_npu_record((uint32_t)cyc, act, mac);
}
