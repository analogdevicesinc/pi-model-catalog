/* SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 Analog Devices, Inc.
 */
/*
 * ExecuTorch platform layer (C++: platform.h is C++-only) for sample-mode images: ticks from the DWT cycle
 * counter, log lines into the mailbox log ring, abort ends the run.
 */
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include <executorch/runtime/platform/platform.h>

#include "e8fw_internal.h"
#include "e8fw_mailbox.h"
#include "e8fw_sample.h"

void et_pal_init(void) {}

void et_pal_abort(void) {
    e8fw_fail(E8FW_ERR_ABORT, 0, "executorch abort");
    for (;;) {}
}

et_timestamp_t et_pal_current_ticks(void) {
    return (et_timestamp_t)e8fw_cycles();
}

et_tick_ratio_t et_pal_ticks_to_ns_multiplier(void) {
    /* 400 MHz nominal: 5 ns per 2 ticks. Reported numbers use raw cycles. */
    et_tick_ratio_t r = {5u, 2u};
    return r;
}

void et_pal_emit_log_message(et_timestamp_t timestamp, et_pal_log_level_t level,
                             const char *filename, const char *function, size_t line,
                             const char *message, size_t length) {
    (void)timestamp; (void)function;
    const char *base = filename ? strrchr(filename, '/') : NULL;
    base = base ? base + 1 : (filename ? filename : "?");
    char head[64];
    int n = snprintf(head, sizeof head, "ET%c %s:%u ", (char)level, base, (unsigned)line);
    if (n > 0) e8fw_log_write(head, (size_t)n < sizeof head ? (size_t)n : sizeof head - 1);
    e8fw_log_write(message, length);
    e8fw_log_write("\r\n", 2);
}

void *et_pal_allocate(size_t size) { (void)size; return NULL; }
void et_pal_free(void *ptr) { (void)ptr; }
