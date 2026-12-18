/* SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 Analog Devices, Inc.
 */
/* Functions shared between the e8fw HAL, startup, runtime and NPU glue. */
#ifndef E8FW_INTERNAL_H
#define E8FW_INTERNAL_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

void     e8fw_log_write(const char *s, size_t n);
uint64_t e8fw_cycles(void);
uint32_t e8fw_crc32(const uint8_t *p, uint32_t n);
void     e8fw_pools(uint8_t **method, size_t *method_n, uint8_t **temp, size_t *temp_n);
void     e8fw_npu_record(uint32_t cycles, uint32_t npu_active, uint32_t mac_active);
void     e8fw_exec_record(uint32_t cycles);
int      e8fw_npu_init(void);

#ifdef __cplusplus
}
#endif

#endif
