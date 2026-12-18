/* Copyright © 2026 Analog Devices, Inc. */
/* Device-side diagnostics and the request limits.
 *
 * The firmware records what it found at setup (PSRAM, self-tests, the Ethos-U85
 * vector test, arena high-water marks) and per run (head engine, fallbacks) in
 * a small array of words. app.c reports the ones a reader needs in the result
 * line the host reads back; the rest stay in memory for a debugger.
 */
#ifndef SLM_STATUS_H
#define SLM_STATUS_H

#include <stdint.h>

#define SLM_MAX_CONTEXT   256
#define SLM_EOS_ID        0
#define SLM_TEMP_MAX_Q16  (4u * 65536u)
#define SLM_TOP_P_ONE_Q16 65536u
#define SLM_TOP_K_MAX     256u

enum {
    ST_GUARD_FLAGS = 0,
    ST_SELFTEST_ROWS,
    ST_SELFTEST_BAD,
    ST_SELFTEST_KERN,
    ST_NPU_ID,
    ST_NPU_RC,
    ST_NPU_TEST_OFF1,
    ST_NPU_TEST_CYC,
    ST_NPU_TEST_BAD,
    ST_MEM_SRAM,
    ST_MEM_DTCM,
    ST_HEAD_ENGINE,
    ST_HEAD_FALLBACKS,
    ST_HEAD_SET,
    SLM_STATUS_WORDS
};

enum {
    SLM_REASON_NONE = 0,
    SLM_REASON_EOS = 1,
    SLM_REASON_MAX_TOKENS = 2,
    SLM_REASON_CONTEXT = 3,
    SLM_REASON_ERROR = 5,
};

enum {
    SLM_ERR_NONE = 0,
    SLM_ERR_ARENA = 1,
    SLM_ERR_PSRAM = 2,
    SLM_ERR_LOAD = 3,
    SLM_ERR_GUARD = 4,
    SLM_ERR_MEM = 5,
    SLM_ERR_PARAM = 6,
};

void     slm_status_put(uint32_t idx, uint32_t v);
uint32_t slm_status_get(uint32_t idx);

#endif
