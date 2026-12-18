/* Copyright © 2026 Analog Devices, Inc. */
/* arm/llm_cfg.h: the one place the upstream core is configured. Include this, never llm.h. */
#ifndef SLM_LLM_CFG_H
#define SLM_LLM_CFG_H
#include <stdint.h>
#include <math.h>
#include "fastmath.h"

/* llm.h selects both paths with #ifdef (llm.h:251, :422), so a value of 0 must remove the macro. */
#ifndef LLM_INT8_ACT
#define LLM_INT8_ACT 1
#endif
#if !(LLM_INT8_ACT)
#undef LLM_INT8_ACT
#endif
#ifndef LLM_PROFILE
#define LLM_PROFILE 1
#endif
#if !(LLM_PROFILE)
#undef LLM_PROFILE
#endif
uint64_t slm_now(void);                 /* device: e8_time_now(); host reference: clock_gettime in ns */
#ifndef LLM_PROFILE_NOW
#define LLM_PROFILE_NOW() slm_now()
#endif
#if SLM_FAST_MATH
#define expf slm_expf                   /* llm.h calls expf/erff unqualified; math.h is already included */
#define erff slm_erff
#endif
#ifdef __GNUC__
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#endif
#include "runtime/llm.h"
#ifdef __GNUC__
#pragma GCC diagnostic pop
#endif
#endif
