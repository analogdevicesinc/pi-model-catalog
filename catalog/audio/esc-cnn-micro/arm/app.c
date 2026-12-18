/* Copyright © 2026 Analog Devices, Inc. */
/*
 * ESC-CNN-Micro -- environmental sound classifier on the Alif Ensemble E4 / E6 / E8.
 * Records 1 s of audio from the PDM mic at 16 kHz, computes a 30-band
 * mel spectrogram, runs the DS-CNN classifier, and prints the top-1
 * sound class over UART.
 */

#include <stdint.h>
#include <stdio.h>

#include "board_hal.h"
#include "executorch_runtime.h"
#include "pre_post.h"
#ifdef E8_SAMPLE_MODE
#include "e8fw_sample.h"
#endif

#define CONFIDENCE_THRESHOLD 0.30f

extern const uint8_t  model_pte[];
extern const uint32_t model_pte_len;

int main(void) {
    board_init();
    board_uart_printf("esc_cnn_micro v0.1 app\r\n");
    board_audio_init(ESC_CNN_SR, 1);

    et_program_t *program = et_program_load(model_pte, model_pte_len);
    if (program == NULL) { board_uart_printf("pte load failed\r\n"); return 1; }
    et_method_t *method = et_program_method(program, "forward");

    board_uart_printf("ready\r\n");

    float audio_buf[ESC_CNN_SR];  /* 1 s at 16 kHz */
    float mel_buf[ESC_CNN_MEL_BANDS * ESC_CNN_MEL_FRAMES];
#ifdef E8_SAMPLE_MODE
    /* Sample mode (input from a host-written buffer): every 1 s window is
     * reported, and the first window is the answer, the same second the
     * laptop demo classifies. */
    uint32_t window = 0;
    esc_cnn_result_t first = {0, 0.0f};
#endif

    while (1) {
        if (board_audio_read(audio_buf, ESC_CNN_SR) != 0) continue;

        esc_cnn_compute_mel(audio_buf, ESC_CNN_SR, mel_buf);

        et_method_set_input_float(method, 0, mel_buf,
                                  ESC_CNN_MEL_BANDS * ESC_CNN_MEL_FRAMES);
        if (et_method_execute(method) != ET_OK) continue;

        float logits[ESC_CNN_CLASSES];
        et_method_get_output_float(method, 0, logits, ESC_CNN_CLASSES);

        {
            esc_cnn_result_t r;
            esc_cnn_postprocess(logits, &r);
#ifdef E8_SAMPLE_MODE
            if (window == 0) first = r;
            ++window;
            board_uart_printf("window=%lu noise=%s conf=%.4f\r\n",
                              (unsigned long)(window - 1),
                              esc_cnn_class_names[r.label], (double)r.confidence);
            e8fw_result_printf("\"answer\":\"%s\",\"conf\":%.4f,\"windows\":%lu",
                               esc_cnn_class_names[first.label],
                               (double)first.confidence, (unsigned long)window);
#endif
            if (r.confidence >= CONFIDENCE_THRESHOLD) {
                board_uart_printf("noise=%s conf=%.2f\r\n",
                                  esc_cnn_class_names[r.label],
                                  (double)r.confidence);
            }
        }
    }
    return 0;
}
