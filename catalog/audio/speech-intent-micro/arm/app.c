/*
 * Speech-Intent-Micro -- intent classifier on Alif Ensemble E4 / E6 / E8.
 * Records 1.6 seconds of audio at 16 kHz, checks the window for speech, and on
 * speech extracts MFCCs, runs the model and prints the predicted
 * action/object/location intent triple. A window that carries no syllable-rate
 * modulation prints "no command detected" and the model is not run: the three
 * heads are closed sets with no reject class, so without the gate every window
 * would produce a triple whatever it held.
 */

#include <stdint.h>
#include <stdio.h>

#include "board_hal.h"
#include "executorch_runtime.h"
#include "pre_post.h"

#ifdef E8_SAMPLE_MODE
#include "e8fw_sample.h"
#endif

extern const uint8_t  model_pte[];
extern const uint32_t model_pte_len;

int main(void) {
    board_init();
    board_uart_printf("speech_intent_micro v0.1 app\r\n");
    board_audio_init(16000, 1);

    et_program_t *program = et_program_load(model_pte, model_pte_len);
    if (program == NULL) { board_uart_printf("pte load failed\r\n"); return 1; }
    et_method_t *method = et_program_method(program, "forward");

    board_uart_printf("ready -- recording 1.6 s\r\n");

    static float window[INTENT_MFCC_WINDOW];

    while (1) {
        float mfcc_input[INTENT_N_MFCC * INTENT_N_FRAMES];
        if (intent_capture_window(window) != 0) { continue; }

        /* Speech-presence gate, ahead of the model. The three heads are closed
           sets with no reject class, so a window holding no command still comes
           back as a triple, sometimes at probability 1.0. A window with no
           syllable-rate modulation is answered here and the model is skipped. */
        float modulation = intent_speech_modulation(window, INTENT_MFCC_WINDOW);
        if (modulation < INTENT_GATE_THRESHOLD) {
            board_uart_printf("no command detected (modulation %.2f < %.2f)\r\n",
                              (double)modulation, (double)INTENT_GATE_THRESHOLD);
#ifdef E8_SAMPLE_MODE
            /* Sample mode (input from a host-written buffer): the first
             * 1.6 s window is the answer, the window the laptop demo reads. */
            e8fw_result_printf("\"answer\":\"no command\",\"detected\":false,"
                               "\"modulation\":%.4f", (double)modulation);
            e8fw_finish();
#endif
            continue;
        }

        intent_compute_mfcc(window, INTENT_MFCC_WINDOW, mfcc_input);

        et_method_set_input_float(method, 0, mfcc_input,
                                  INTENT_N_MFCC * INTENT_N_FRAMES);
        if (et_method_execute(method) != ET_OK) {
            board_uart_printf("inference failed\r\n");
            continue;
        }

        float action_logits[INTENT_N_ACTIONS];
        float object_logits[INTENT_N_OBJECTS];
        float location_logits[INTENT_N_LOCATIONS];
        et_method_get_output_float(method, 0, action_logits, INTENT_N_ACTIONS);
        et_method_get_output_float(method, 1, object_logits, INTENT_N_OBJECTS);
        et_method_get_output_float(method, 2, location_logits, INTENT_N_LOCATIONS);

        intent_result_t r;
        intent_postprocess(action_logits, object_logits, location_logits, &r);
        board_uart_printf("action=%s p=%.3f object=%s p=%.3f location=%s p=%.3f\r\n",
                          intent_action_names[r.action], (double)r.action_conf,
                          intent_object_names[r.object], (double)r.object_conf,
                          intent_location_names[r.location], (double)r.location_conf);
#ifdef E8_SAMPLE_MODE
        e8fw_result_printf("\"answer\":\"%s %s %s\",\"detected\":true,"
                           "\"modulation\":%.4f,\"action_conf\":%.4f,"
                           "\"object_conf\":%.4f,\"location_conf\":%.4f",
                           intent_action_names[r.action], intent_object_names[r.object],
                           intent_location_names[r.location], (double)modulation,
                           (double)r.action_conf, (double)r.object_conf,
                           (double)r.location_conf);
        e8fw_finish();
#endif

        /* pause before next capture */
    }
    return 0;
}
