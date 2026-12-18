/* SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 Analog Devices, Inc.
 */
#ifndef EXECUTORCH_RUNTIME_H
#define EXECUTORCH_RUNTIME_H

#include <stdint.h>

/*
 * The small C surface over ExecuTorch that every catalog entry's arm/app.c
 * calls. The DK-E8 image implements it in firmware/runtime/executorch_runtime_e8.cpp.
 */

typedef struct et_program_t et_program_t;
typedef struct et_method_t  et_method_t;

typedef enum {
    ET_OK = 0,
    ET_FAIL = 1,
} et_status_t;

et_program_t *et_program_load(const uint8_t *buf, uint32_t size);
et_method_t  *et_program_method(et_program_t *program, const char *name);

/* Elements in the tensor behind input `idx`, or 0 where the runtime has no
 * program to ask. An application whose front end can produce
 * more than one block shape reads the shape from the program instead of being
 * told it at build time; ExecuTorch answers this from the method's own
 * metadata. Where one tensor carries several of the app's arguments, this is
 * the whole tensor. */
uint32_t et_method_input_numel(et_method_t *m, int idx);

/* Elements in the tensor behind output `idx`, or 0 where the runtime has no
 * program to ask. An application that reads a head back into
 * a buffer it sized at build time asks here first: a program whose head was cut
 * differently answers with a different number, and a read sized from a stale
 * assumption is refused rather than silently returning the wrong tensor. */
uint32_t et_method_output_numel(et_method_t *m, int idx);

et_status_t et_method_set_input_float(et_method_t *m, int idx, const float *data, uint32_t n);
et_status_t et_method_set_input_int64(et_method_t *m, int idx, const int64_t *data, uint32_t n);
et_status_t et_method_set_input_int8(et_method_t *m, int idx, const int8_t *data, uint32_t n);
et_status_t et_method_execute(et_method_t *m);
et_status_t et_method_get_output_float(et_method_t *m, int idx, float *out, uint32_t n);
et_status_t et_method_get_output_int8(et_method_t *m, int idx, int8_t *out, uint32_t n);

/* The runtime's own storage for float input `idx` and float output `idx`, for an
 * application with no room for a copy of its own. An app writes its n input
 * elements into et_method_input_float_buffer, then calls
 * et_method_commit_input_float in place of et_method_set_input_float (nothing is
 * copied), and reads et_method_output_float_data after execute and before the
 * next one. A memory-planned input shares its memory with the program's
 * intermediate tensors, so the buffer has to be written again before each
 * execute. Each refuses, with a failure, a dtype or an element count other than
 * the program's. */
float *et_method_input_float_buffer(et_method_t *m, int idx, uint32_t n);
et_status_t et_method_commit_input_float(et_method_t *m, int idx, uint32_t n);
const float *et_method_output_float_data(et_method_t *m, int idx, uint32_t n);

#endif
