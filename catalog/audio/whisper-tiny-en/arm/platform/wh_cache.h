/* D-cache maintenance wrappers, and an MPU attribute readback published in every result.
 *
 * Two distinct jobs:
 *
 * 1. Cache maintenance. Only two places in this kit need it, and both are about a *second observer*
 *    of memory the CPU wrote through its cache:
 *      - PSRAM staging (stage_rx.c): OSPI0 XIP is mapped Normal write-back read/write-allocate
 *        (mpu.c:100-102), so a memcpy into 0xA0000000 leaves dirty lines in L1 and the device holds
 *        nothing. Clean, then invalidate, then the read-back checksum is actually a PSRAM read.
 *      - the result block, read by the host over the debug AHB port, which does not snoop L1.
 *    Promotion (XIP -> SRAM/DTCM) needs none of this: one master, one cache, ordinary loads.
 *
 * 2. MPU attribute readback. On M55 an unaligned access to a region mis-mapped as Device-nGnRE
 *    hard-faults, so every region this image reads through a cast pointer must be Normal. The
 *    vendor MPU_Load_Regions() maps what we need correctly, but this image does not own that table
 *    and a future RTE regeneration could change it. Publishing the live attributes costs one word
 *    and turns "is the map what we think" from a hardware experiment into a field in every result.
 *
 *    Expected on the vendor table (mpu.c:54-105), attr index -> meaning:
 *      0 Normal WT-RA transient   1 Device-nGnRE   2 Normal WB-RA-WA   3 Normal WT-RA
 *      SRAM   0x02000000  idx 0, RW, exec        DTCM  0x20000000  idx 2, RW, exec
 *      OSPI0  0xA0000000  idx 2, RW, exec        OSPI1 0xC0000000  idx 3, RO, exec
 */
#ifndef WH_CACHE_H
#define WH_CACHE_H

#include <stddef.h>
#include <stdint.h>

void wh_cache_enable(void);

void wh_cache_clean(const void *addr, size_t bytes);
void wh_cache_invalidate(const void *addr, size_t bytes);
void wh_cache_clean_invalidate(const void *addr, size_t bytes);

/* Make `words` uint32 at `addr` visible to the debug port. */
void wh_cache_publish(volatile uint32_t *addr, uint32_t words);

/* One byte per region, low byte = SRAM, then DTCM, OSPI0, OSPI1 (see the table above).
 *   bit0 XN   bit1 RO   bits[3:2] SH   bits[6:4] AttrIndx   bit7 region found and enabled
 * A zero byte means no enabled MPU region covers that address, i.e. it is running on the
 * PRIVDEFENA background map -- which is legal but is not what this design assumes. */
uint32_t wh_cache_mpu_attrs(void);

/* FPSCR.FZ16. Must be 0: an fp16 to fp32 conversion gives the same answer by an integer path, a
 * hardware VCVTB.F32.F16 or a __fp16 cast only while fp16 flush-to-zero is off. */
uint32_t wh_cache_fpscr_fz16(void);

#endif /* WH_CACHE_H */
