/* SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 Analog Devices, Inc.
 */
/*
 * Sample-mode extras an entry's arm/app.c may call under E8_SAMPLE_MODE.
 * The board_hal.h functions keep their meaning; these add the one-line result
 * the host reads back and an explicit end of run.
 */
#ifndef E8FW_SAMPLE_H
#define E8FW_SAMPLE_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Set the entry-specific part of the result line: JSON members without the
 * surrounding braces, for example "\"answer\":\"yes\",\"conf\":0.97". The last
 * call before the run ends wins. */
void e8fw_result_printf(const char *fmt, ...) __attribute__((format(printf, 1, 2)));

/* End the run now: write the result line and counters, then park the core. */
void e8fw_finish(void) __attribute__((noreturn));

/* End the run with an error code (E8FW_ERR_*), an optional detail code and a
 * message for the log. */
void e8fw_fail(uint32_t code, uint32_t detail, const char *msg) __attribute__((noreturn));

/* Input samples not yet delivered by the audio reads. */
uint32_t e8fw_input_remaining(void);

/* The host-written input as it arrived: a pointer to its bytes, its length,
 * its E8FW_IN_* format and its width/height (RGB888: pixels; F32: channels per
 * row and rows). Any out-pointer may be NULL. Vision apps resize and normalise
 * from here in their own pre_post.c. */
const void *e8fw_input(uint32_t *bytes, uint32_t *format, uint32_t *w, uint32_t *h);

/* Append to the output buffer the host reads back (E8FW_OUT_* format; the
 * first call sets it, later calls must use the same one). Ends the run with an
 * error when the buffer is full. Returns the output length so far in bytes. */
uint32_t e8fw_output_append(const void *data, uint32_t bytes, uint32_t format);

#ifdef __cplusplus
}
#endif

#endif
