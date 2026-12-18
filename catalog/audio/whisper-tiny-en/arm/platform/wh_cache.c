/* See wh_cache.h. Copied verbatim from the platform layer this kit was ported from; the only
 * change is
 * the e8_cache_ -> wh_cache_ symbol prefix. */
#include <RTE_Components.h>
#include CMSIS_device_header

#include "wh_cache.h"

void wh_cache_enable(void)
{
    SCB_EnableICache();
    SCB_EnableDCache();
}

/* CMSIS's by-address maintenance rounds the start down to a line and walks to addr+size, so a
 * sub-line or unaligned range is handled; the only thing worth guarding is a zero length, which
 * would otherwise clean nothing but still cost the DSB pair. */
void wh_cache_clean(const void *addr, size_t bytes)
{
    if (bytes) SCB_CleanDCache_by_Addr((uint32_t *)(uintptr_t)addr, (int32_t)bytes);
}

void wh_cache_invalidate(const void *addr, size_t bytes)
{
    if (bytes) SCB_InvalidateDCache_by_Addr((uint32_t *)(uintptr_t)addr, (int32_t)bytes);
}

void wh_cache_clean_invalidate(const void *addr, size_t bytes)
{
    if (bytes) SCB_CleanInvalidateDCache_by_Addr((uint32_t *)(uintptr_t)addr, (int32_t)bytes);
}

void wh_cache_publish(volatile uint32_t *addr, uint32_t words)
{
    __DSB();
    SCB_CleanDCache_by_Addr((uint32_t *)(uintptr_t)addr, (int32_t)(words * 4u));
    __DSB();
}

/* Walk the enabled MPU regions and return the one covering `addr`, or 0 for "none". */
static uint32_t mpu_probe(uint32_t addr)
{
    uint32_t n = (MPU->TYPE >> 8) & 0xFFu;
    uint32_t saved = MPU->RNR;
    uint32_t out = 0;
    for (uint32_t i = 0; i < n; i++) {
        MPU->RNR = i;
        uint32_t rbar = MPU->RBAR, rlar = MPU->RLAR;
        if (!(rlar & MPU_RLAR_EN_Msk)) continue;
        uint32_t base  = rbar & MPU_RBAR_BASE_Msk;
        uint32_t limit = (rlar & MPU_RLAR_LIMIT_Msk) | 0x1Fu;   /* LIMIT is the last byte */
        if (addr < base || addr > limit) continue;
        uint32_t xn   = (rbar & MPU_RBAR_XN_Msk) ? 1u : 0u;
        uint32_t ro   = (rbar >> (MPU_RBAR_AP_Pos + 1u)) & 1u;  /* CMSIS packs RO at AP_Pos+1 */
        uint32_t sh   = (rbar & MPU_RBAR_SH_Msk) >> MPU_RBAR_SH_Pos;
        uint32_t aidx = (rlar & MPU_RLAR_AttrIndx_Msk) >> MPU_RLAR_AttrIndx_Pos;
        out = 0x80u | (aidx << 4) | ((sh & 3u) << 2) | (ro << 1) | xn;
        break;
    }
    MPU->RNR = saved;
    return out;
}

uint32_t wh_cache_mpu_attrs(void)
{
    return  mpu_probe(0x02002000u)         /* SRAM arena  */
         | (mpu_probe(0x20000000u) << 8)   /* DTCM        */
         | (mpu_probe(0xA0000000u) << 16)  /* OSPI0 XIP   */
         | (mpu_probe(0xC0000000u) << 24); /* OSPI1 XIP   */
}

uint32_t wh_cache_fpscr_fz16(void)
{
    return (__get_FPSCR() >> 19) & 1u;   /* FPSCR.FZ16 */
}
