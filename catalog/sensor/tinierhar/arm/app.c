/* Copyright © 2026 Analog Devices, Inc. */
/*
 * TinierHAR: IMU activity classifier on Alif Ensemble E4 / E6 / E8.
 * Polls the board IMU at 50 Hz, fills a 128-sample ring, runs the model
 * once per HOP, and emits a UART line whenever the top-1 label changes.
 */

#include <stdint.h>
#include <stdio.h>

#include "board_hal.h"
#include "executorch_runtime.h"
#include "pre_post.h"
#ifdef E8_SAMPLE_MODE
#include <string.h>
#include "e8fw_sample.h"

/* Sample mode: every window is reported, and the recording's answer is the
 * most frequent window label (ties go to the alphabetically first name), as
 * the laptop demo reports it. `win` holds each window's class index. */
#define E8_WIN_CAP 120u
static uint32_t e8_counts[THAR_CLASSES];
static char e8_win[E8_WIN_CAP + 1u];
static uint32_t e8_n;

static void e8_window(const thar_result_t *r) {
    if (e8_n < E8_WIN_CAP) e8_win[e8_n] = (char)('0' + r->label);
    e8_n++;
    e8_counts[r->label]++;
    const char *answer = NULL;
    uint32_t best = 0;
    for (uint32_t i = 0; i < THAR_CLASSES; i++) {
        if (!e8_counts[i]) continue;
        if (e8_counts[i] > best || (e8_counts[i] == best && strcmp(thar_class_names[i], answer) < 0)) {
            best = e8_counts[i];
            answer = thar_class_names[i];
        }
    }
    board_uart_printf("window=%lu activity=%s conf=%.4f\r\n", (unsigned long)(e8_n - 1u),
                      thar_class_names[r->label], (double)r->confidence);
    e8fw_result_printf("\"answer\":\"%s\",\"windows\":%lu,\"win\":\"%s\"",
                       answer, (unsigned long)e8_n, e8_win);
}
#endif

#define SMOOTHING_THRESHOLD 0.60f

extern const uint8_t  model_pte[];
extern const uint32_t model_pte_len;

int main(void) {
    board_init();
    board_uart_printf("tinierhar v1.0 app\r\n");
    board_imu_init(50);

    et_program_t *program = et_program_load(model_pte, model_pte_len);
    if (program == NULL) { board_uart_printf("pte load failed\r\n"); return 1; }
    et_method_t *method = et_program_method(program, "forward");

    thar_ring_t ring;
    thar_ring_init(&ring);
    board_uart_printf("ready\r\n");

    uint32_t since = 0;
    uint8_t last_label = 0xFF;

    while (1) {
        imu_sample_t s;
        if (board_imu_read(&s.ax, &s.ay, &s.az, &s.gx, &s.gy, &s.gz) != 0) continue;
        thar_ring_push(&ring, &s);
        since++;
        if (!thar_ring_ready(&ring) || since < THAR_HOP) continue;
        since = 0;

        thar_input_t frame;
        thar_prepare_frame(&ring, &frame);
        et_method_set_input_float(method, 0, (const float *)frame.frame,
                                  THAR_WINDOW * THAR_CHANNELS);
        if (et_method_execute(method) != ET_OK) continue;

        float logits[THAR_CLASSES];
        et_method_get_output_float(method, 0, logits, THAR_CLASSES);

        thar_result_t r;
        thar_postprocess(logits, &r);
#ifdef E8_SAMPLE_MODE
        e8_window(&r);
#endif
        if (r.confidence >= SMOOTHING_THRESHOLD && r.label != last_label) {
            last_label = r.label;
            board_uart_printf("activity=%s conf=%.2f\r\n",
                              thar_class_names[last_label], (double)r.confidence);
        }
    }
    return 0;
}
