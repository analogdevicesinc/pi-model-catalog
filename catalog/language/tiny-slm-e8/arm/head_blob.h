/* Copyright © 2026 Analog Devices, Inc. */
/* The Ethos-U85 head blob, weights/head_u85.bin: a 0x60-byte SLMH header, the
 * command stream, the region 0 weights and the boot vector test (one int8 input
 * row and the int8 output the NPU must give for it, within 1 LSB). The image
 * links it into on-chip SRAM byte for byte, and the NPU reads it in place.
 */
#ifndef SLM_HEAD_BLOB_H
#define SLM_HEAD_BLOB_H

#include <stdint.h>

#define SLMH_MAGIC            0x484D4C53u   /* 'SLMH' */
#define SLMH_VERSION          1u
#define SLMH_HDR_BYTES        0x60u
#define SLMH_ALIGN_BYTES      32u

typedef struct {
    uint32_t magic, version, rows, cols;
    float    s_out;
    uint32_t cms_off, cms_len, w_off, w_len, arena_len, ifm_off, ofm_off;
    uint32_t test_xq_off, test_ofm_off, total_len, vela;
    uint8_t  model_sha256[32];                    /* 0x40: sha256 of weights/model.bin */
} slmh_hdr;

_Static_assert(sizeof(slmh_hdr) == SLMH_HDR_BYTES, "SLMH header layout");

#endif
