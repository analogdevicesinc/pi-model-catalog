/* Copyright © 2026 Analog Devices, Inc. */
/* Ethos-U85 wrapper over the Arm core driver: one device, polled, no interrupt.
 * Region 0 carries the weights, region 1 the scratch arena with the IFM and OFM. Every region and
 * the command stream go through the on-chip SRAM AXI port. The caller owns D-cache maintenance of
 * the buffers it hands over. */
#ifndef SLM_NPU_H
#define SLM_NPU_H

#include <stddef.h>
#include <stdint.h>

/* The Alif Ensemble E8's Ethos-U85 register base; a build for another subsystem overrides it. */
#ifndef SLM_NPU_BASE
#define SLM_NPU_BASE 0x49042000u
#endif
#define SLM_NPU_OK 0
#define SLM_NPU_E_ABSENT  (-1)      /* ID register 0 or all ones */
#define SLM_NPU_E_PRODUCT (-2)      /* CONFIG[31:28] != 2 (not a U85) */
#define SLM_NPU_E_INIT    (-3)      /* ethosu_init failed */
#define SLM_NPU_E_INVOKE  (-4)      /* ethosu_invoke_async refused */
#define SLM_NPU_E_FAULT   (-5)      /* STATUS fault bit: BUS(2) CMDPE(4) ECC(8) BRANCH(9) */
#define SLM_NPU_E_TIMEOUT (-6)      /* 100,000,000 polls without the job ending */
#define SLM_NPU_E_WAIT    (-7)      /* ethosu_wait returned non-zero after CMDEND */
#define SLM_NPU_E_BLOB    (-8)      /* head blob absent, malformed or larger than the free arena */

/* Probe ID (+0x00) and CONFIG (+0x28), ethosu_init(&drv, base, NULL, 0, 1, 1), PMU on with CCNT.
 * Idempotent: a second call returns the first call's result without touching the driver, because
 * ethosu_init registers `drv` in a linked list and allocates a semaphore on every call. */
int slm_npu_init(uint32_t *id_reg, uint32_t *config_reg);

/* One blocking invocation of a COP1 command stream. `npu_cycles` is the PMU cycle count and
 * `status` the final STATUS register. Returns SLM_NPU_OK or SLM_NPU_E_*. */
int slm_npu_run(const void *cms, uint32_t cms_len, uint64_t base0, size_t size0,
                uint64_t base1, size_t size1, uint32_t *npu_cycles, uint32_t *status);

#endif
