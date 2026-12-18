/* Copyright © 2026 Analog Devices, Inc. */
/*
 * Pitch-CNN -- ARM Cortex-M application.
 * Loads the ExecuTorch .pte and runs inference on sample input.
 */

#include <stdint.h>
#include <stdio.h>

#include "board_hal.h"
#include "executorch_runtime.h"
#include "pre_post.h"

#ifdef E8_SAMPLE_MODE
#include "e8fw_mailbox.h"
#include "e8fw_sample.h"
#include <string.h>

/* Sample mode: the host writes a whole 16 kHz PCM16 clip. Every 1024-sample
 * window at a 160-sample hop (the laptop demo's sliding trace) is normalised,
 * run and decoded here; the per-frame F0 (0 for an unvoiced frame) goes to the
 * output buffer and the result line carries the median F0 over the voiced frames. */
#define PITCH_CNN_HOP        160
#define PITCH_CNN_MAX_FRAMES 4096
static float voiced_f0[PITCH_CNN_MAX_FRAMES] __attribute__((section(".e8_bulk")));

static void sort_floats(float *v, int n)
{
    for (int i = 1; i < n; ++i) {
        float x = v[i];
        int j = i - 1;
        while (j >= 0 && v[j] > x) { v[j + 1] = v[j]; --j; }
        v[j + 1] = x;
    }
}

static void run_clip(et_method_t *method)
{
    uint32_t bytes = 0, fmt = 0;
    const int16_t *pcm = (const int16_t *)e8fw_input(&bytes, &fmt, NULL, NULL);
    if (fmt != E8FW_IN_PCM16)
        e8fw_fail(E8FW_ERR_INPUT, fmt, "input is not PCM16");
    const int n = (int)(bytes / 2u);
    const int span = n < PITCH_CNN_WINDOW ? PITCH_CNN_WINDOW : n;
    const int n_frames = (span - PITCH_CNN_WINDOW) / PITCH_CNN_HOP + 1;
    if (n_frames > PITCH_CNN_MAX_FRAMES)
        e8fw_fail(E8FW_ERR_INPUT, (uint32_t)n_frames, "clip longer than the frame cap");

    float window[PITCH_CNN_WINDOW];
    float act[PITCH_CNN_BINS];
    int n_voiced = 0;
    for (int f = 0; f < n_frames; ++f) {
        const int s0 = f * PITCH_CNN_HOP;
        for (int i = 0; i < PITCH_CNN_WINDOW; ++i) {
            const int k = s0 + i;
            window[i] = k < n ? (float)pcm[k] * (1.0f / 32768.0f) : 0.0f;
        }
        pitch_cnn_normalize_frame(window, PITCH_CNN_WINDOW);
        et_method_set_input_float(method, 0, window, PITCH_CNN_WINDOW);
        if (et_method_execute(method) != ET_OK)
            e8fw_fail(E8FW_ERR_EXECUTE, (uint32_t)f, "inference failed");
        if (et_method_get_output_float(method, 0, act, PITCH_CNN_BINS) != ET_OK)
            e8fw_fail(E8FW_ERR_EXECUTE, (uint32_t)f, "output read failed");
        float hz = 0.0f, conf = 0.0f;
        if (pitch_cnn_decode(act, PITCH_CNN_BINS, &hz, &conf))
            voiced_f0[n_voiced++] = hz;
        else
            hz = 0.0f;   /* unvoiced: no pitch */
        (void)e8fw_output_append(&hz, sizeof hz, E8FW_OUT_F32);
    }

    float median = 0.0f;
    if (n_voiced > 0) {
        sort_floats(voiced_f0, n_voiced);
        median = (n_voiced & 1) ? voiced_f0[n_voiced / 2]
                                : 0.5f * (voiced_f0[n_voiced / 2 - 1] + voiced_f0[n_voiced / 2]);
    }
    e8fw_result_printf("\"answer\":\"%.2f Hz\",\"score\":%.4f,\"voiced_frames\":%d,\"n_frames\":%d",
                       (double)median, (double)median, n_voiced, n_frames);
    e8fw_finish();
}
#endif

extern const uint8_t  model_pte[];
extern const uint32_t model_pte_len;

int main(void) {
    board_init();
    board_uart_printf("pitch_cnn v1.0 app\r\n");

    et_program_t *program = et_program_load(model_pte, model_pte_len);
    if (program == NULL) { board_uart_printf("pte load failed\r\n"); return 1; }
    et_method_t *method = et_program_method(program, "forward");
#ifdef E8_SAMPLE_MODE
    run_clip(method);
#endif

    /* 1024 float32 audio samples */
    float input[PITCH_CNN_WINDOW];
    preprocess_sample(input, sizeof(input) / sizeof(float));

    et_method_set_input_float(method, 0, input, sizeof(input) / sizeof(float));
    if (et_method_execute(method) != ET_OK) {
        board_uart_printf("inference failed\r\n");
        return 1;
    }

    /* 360 pitch-bin activations */
    float output[PITCH_CNN_BINS];
    int out_len = et_method_get_output_float(method, 0, output, PITCH_CNN_BINS);
    postprocess_result(output, out_len);

    return 0;
}
