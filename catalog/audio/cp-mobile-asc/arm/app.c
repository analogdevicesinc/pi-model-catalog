/* Copyright © 2026 Analog Devices, Inc. */
/*
 * CP-Mobile ASC -- environmental sound classifier on Alif Ensemble E4 / E6 / E8.
 * Records 1 s of audio from the PDM mic at 16 kHz, computes a log-mel
 * spectrogram on-device, runs the classifier, and prints the top-1 of 30
 * sound classes over UART.
 *
 * The CP-Mobile architecture comes from an acoustic-scene task, but the
 * checkpoint this firmware ships is a 30-class sound-event head, so the label
 * is a sound class ("engine") and not a scene ("airport").
 */

#include <stdint.h>
#include <stdio.h>

#include "board_hal.h"
#include "executorch_runtime.h"
#include "pre_post.h"
#ifdef E8_SAMPLE_MODE
#include "e8fw_sample.h"

/* Sample mode (input from a host-written buffer) scores the one window the
 * laptop demo scores: the first 100 mel columns of the clip, which take
 * (100 - 1) * hop + n_fft samples. A clip shorter than that fills fewer
 * columns and the rest stay at the log-mel floor, as on the laptop. */
#define E8_WINDOW_SAMPLES \
    ((CP_MOBILE_ASC_MEL_FRAMES - 1) * CP_MOBILE_ASC_HOP + CP_MOBILE_ASC_N_FFT)
#endif

#define CONFIDENCE_THRESHOLD 0.30f

extern const uint8_t  model_pte[];
extern const uint32_t model_pte_len;

int main(void) {
    board_init();
    board_uart_printf("cp_mobile_asc v0.1 app\r\n");
    board_audio_init(CP_MOBILE_ASC_SR, 1);

    et_program_t *program = et_program_load(model_pte, model_pte_len);
    if (program == NULL) { board_uart_printf("pte load failed\r\n"); return 1; }
    et_method_t *method = et_program_method(program, "forward");

    board_uart_printf("ready\r\n");

#ifdef E8_SAMPLE_MODE
    static float audio_buf[E8_WINDOW_SAMPLES];
    static float mel_buf[CP_MOBILE_ASC_MEL_BANDS * CP_MOBILE_ASC_MEL_FRAMES];
    uint32_t valid = e8fw_input_remaining();
    if (valid > E8_WINDOW_SAMPLES) valid = E8_WINDOW_SAMPLES;
#else
    float audio_buf[CP_MOBILE_ASC_SR];  /* 1 s at 16 kHz */
    float mel_buf[CP_MOBILE_ASC_MEL_BANDS * CP_MOBILE_ASC_MEL_FRAMES];
#endif

    while (1) {
        /* Record 1 second of audio. */
#ifdef E8_SAMPLE_MODE
        if (board_audio_read(audio_buf, E8_WINDOW_SAMPLES) != 0) continue;
        cp_mobile_asc_compute_mel(audio_buf, valid, mel_buf);
#else
        if (board_audio_read(audio_buf, CP_MOBILE_ASC_SR) != 0) continue;

        /* Compute log-mel spectrogram. */
        cp_mobile_asc_compute_mel(audio_buf, CP_MOBILE_ASC_SR, mel_buf);
#endif

        et_method_set_input_float(method, 0, mel_buf,
                                  CP_MOBILE_ASC_MEL_BANDS * CP_MOBILE_ASC_MEL_FRAMES);
        if (et_method_execute(method) != ET_OK) continue;

        float logits[CP_MOBILE_ASC_CLASSES];
        et_method_get_output_float(method, 0, logits, CP_MOBILE_ASC_CLASSES);

        {
            cp_mobile_asc_result_t r;
            cp_mobile_asc_postprocess(logits, &r);
#ifdef E8_SAMPLE_MODE
            board_uart_printf("sound=%s conf=%.4f\r\n",
                              cp_mobile_asc_class_names[r.label],
                              (double)r.confidence);
            e8fw_result_printf("\"answer\":\"%s\",\"conf\":%.4f",
                               cp_mobile_asc_class_names[r.label],
                               (double)r.confidence);
            e8fw_finish();
#endif
            if (r.confidence >= CONFIDENCE_THRESHOLD) {
                board_uart_printf("sound=%s conf=%.2f\r\n",
                                  cp_mobile_asc_class_names[r.label],
                                  (double)r.confidence);
            }
        }
    }
    return 0;
}
