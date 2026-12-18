/*
 * DS-CNN Small -- keyword spotter on the Alif Ensemble E4 / E6 / E8.
 * Records 1 s of audio from the PDM mic at 16 kHz, computes a 40-band
 * log-mel spectrogram, runs the classifier, and prints the top-1 keyword
 * over UART. Supports overlapping windows for continuous spotting.
 */

#include <stdint.h>
#include <stdio.h>

#include "board_hal.h"
#include "executorch_runtime.h"
#include "pre_post.h"
#ifdef E8_SAMPLE_MODE
#include "e8fw_sample.h"
#endif

#define CONFIDENCE_THRESHOLD 0.50f

extern const uint8_t  model_pte[];
extern const uint32_t model_pte_len;

int main(void) {
    board_init();
    board_uart_printf("ds-cnn-s v0.1 app\r\n");
    board_audio_init(DS_CNN_S_SR, 1);

    et_program_t *program = et_program_load(model_pte, model_pte_len);
    if (program == NULL) {
        board_uart_printf("pte load failed\r\n");
        return 1;
    }
    et_method_t *method = et_program_method(program, "forward");

    board_uart_printf("ready\r\n");

    float audio_buf[DS_CNN_S_SR];  /* 1 s at 16 kHz */
    float mel_buf[DS_CNN_S_MEL_BANDS * DS_CNN_S_MEL_FRAMES];
    uint8_t last_label = 0xFF;
#ifdef E8_SAMPLE_MODE
    /* Sample mode (input from a host-written buffer): every window is
     * reported, and the first window is the answer, the same second the
     * laptop demo scores. */
    uint32_t window = 0;
    ds_cnn_s_result_t first = {0, 0.0f};
#endif

    while (1) {
        if (board_audio_read(audio_buf, DS_CNN_S_SR) != 0) continue;

        ds_cnn_s_compute_mel(audio_buf, DS_CNN_S_SR, mel_buf);

        et_method_set_input_float(method, 0, mel_buf,
                                  DS_CNN_S_MEL_BANDS * DS_CNN_S_MEL_FRAMES);
        if (et_method_execute(method) != ET_OK) continue;

        float logits[DS_CNN_S_CLASSES];
        et_method_get_output_float(method, 0, logits, DS_CNN_S_CLASSES);

        {
            ds_cnn_s_result_t r;
            ds_cnn_s_postprocess(logits, &r);
#ifdef E8_SAMPLE_MODE
            if (window == 0) first = r;
            ++window;
            board_uart_printf("window=%lu kw=%s conf=%.4f\r\n",
                              (unsigned long)(window - 1),
                              ds_cnn_s_class_names[r.label],
                              (double)r.confidence);
            e8fw_result_printf("\"answer\":\"%s\",\"conf\":%.4f,"
                               "\"windows\":%lu",
                               ds_cnn_s_class_names[first.label],
                               (double)first.confidence,
                               (unsigned long)window);
#endif
            if (r.confidence >= CONFIDENCE_THRESHOLD
                    && r.label != last_label) {
                last_label = r.label;
                board_uart_printf("kw=%s conf=%.2f\r\n",
                                  ds_cnn_s_class_names[r.label],
                                  (double)r.confidence);
            }
        }
    }
    return 0;
}
