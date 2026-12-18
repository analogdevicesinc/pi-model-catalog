/* Copyright © 2026 Analog Devices, Inc. */
#include "npu.h"

#if SLM_HAVE_U85

#include <RTE_Components.h>
#include CMSIS_device_header

#include "ethosu_driver.h"
#include "pmu_ethosu.h"

#ifdef E8_SAMPLE_MODE
#include "e8fw_internal.h"
#endif

#define NPU_REG(off)        (*(volatile uint32_t *)(uintptr_t)(SLM_NPU_BASE + (off)))
#define NPU_OFF_ID          0x00u
#define NPU_OFF_STATUS      0x04u
#define NPU_OFF_CONFIG      0x28u
#define NPU_ST_IRQ          (1u << 1)
#define NPU_ST_BUS          (1u << 2)
#define NPU_ST_CMDPE        (1u << 4)
#define NPU_ST_CMDEND       (1u << 5)
#define NPU_ST_ECC          (1u << 8)
#define NPU_ST_BRANCH       (1u << 9)
#define NPU_ST_FAULTS       (NPU_ST_BUS | NPU_ST_CMDPE | NPU_ST_ECC | NPU_ST_BRANCH)
#define NPU_PRODUCT_U85     2u
#define NPU_POLL_LIMIT      100000000u
#define NPU_NOT_PROBED      1

static struct ethosu_driver s_drv;
static int s_init_rc = NPU_NOT_PROBED;
static uint32_t s_id, s_config;

/* The pack defaults route the command stream and region 0 to the EXT port, which bus-faults on
 * SRAM addresses. Everything here lives in SRAM, so every index maps to MEM_ATTR[0]. */
unsigned int ethosu_config_select(uint64_t address, int index)
{
    (void)address;
    (void)index;
    return 0;
}

int slm_npu_init(uint32_t *id_reg, uint32_t *config_reg)
{
    if (s_init_rc == NPU_NOT_PROBED) {
        s_id = NPU_REG(NPU_OFF_ID);
        s_config = NPU_REG(NPU_OFF_CONFIG);
        if (s_id == 0u || s_id == 0xFFFFFFFFu) {
            s_init_rc = SLM_NPU_E_ABSENT;
        } else if ((s_config >> 28) != NPU_PRODUCT_U85) {
            s_init_rc = SLM_NPU_E_PRODUCT;
        } else if (ethosu_init(&s_drv, (void *)(uintptr_t)SLM_NPU_BASE, NULL, 0, 1, 1) != 0) {
            s_init_rc = SLM_NPU_E_INIT;
        } else {
            ETHOSU_PMU_Enable(&s_drv);
            ETHOSU_PMU_CNTR_Enable(&s_drv, ETHOSU_PMU_CCNT_Msk);
            s_init_rc = SLM_NPU_OK;
        }
    }
    *id_reg = s_id;
    *config_reg = s_config;
    return s_init_rc;
}

#ifdef E8_SAMPLE_MODE
/* board_init() brings the NPU up through this hook before the app runs. */
int e8fw_npu_init(void)
{
    uint32_t id, config;
    return slm_npu_init(&id, &config);
}
#endif

int slm_npu_run(const void *cms, uint32_t cms_len, uint64_t base0, size_t size0,
                uint64_t base1, size_t size1, uint32_t *npu_cycles, uint32_t *status)
{
    uint64_t base[2] = { base0, base1 };
    size_t size[2] = { size0, size1 };

    *npu_cycles = 0;
    *status = 0;
    if (s_init_rc != SLM_NPU_OK) return SLM_NPU_E_INIT;

    ETHOSU_PMU_CYCCNT_Reset(&s_drv);
    __DSB();
    if (ethosu_invoke_async(&s_drv, cms, (int)cms_len, base, size, 2, NULL) != 0) {
        *status = NPU_REG(NPU_OFF_STATUS);
        return SLM_NPU_E_INVOKE;
    }

    /* The invoke wrote QBASE and QSIZE with the NPU stopped, which clears CMDEND. Should the first
     * read show it set anyway, it may be the previous job's: wait for the IRQ status instead, which
     * ethosu_irq_handler clears after every job. */
    uint32_t st = NPU_REG(NPU_OFF_STATUS);
    const uint32_t done = (st & NPU_ST_CMDEND) ? NPU_ST_IRQ : NPU_ST_CMDEND;
    uint32_t polls = 0;
    while (!(st & (done | NPU_ST_FAULTS)) && ++polls < NPU_POLL_LIMIT)
        st = NPU_REG(NPU_OFF_STATUS);
    *npu_cycles = (uint32_t)ETHOSU_PMU_Get_CCNTR(&s_drv);
    *status = st;
#ifdef E8_SAMPLE_MODE
    e8fw_npu_record(*npu_cycles, 0, 0);    /* the mailbox's NPU counters and per-job cycle log */
#endif

    /* No IRQ is wired: the handler moves the job to DONE and gives the semaphore, so the
     * non-blocking wait takes it at once and returns the job to IDLE for the next invoke. */
    ethosu_irq_handler(&s_drv);
    int wait_rc = ethosu_wait(&s_drv, false);

    if (st & NPU_ST_FAULTS) return SLM_NPU_E_FAULT;
    if (!(st & done)) return SLM_NPU_E_TIMEOUT;
    if (wait_rc != 0) return SLM_NPU_E_WAIT;
    return SLM_NPU_OK;
}

#endif
