/*
 * EfficientAT MN04 -- 527-class audio tagger on the Alif Ensemble E4 / E6 / E8.
 * Scores a 2 s window of 32 kHz audio every EFFICIENTAT_HOP_SAMPLES (1 s by
 * default): computes the 128-band log-mel spectrogram (200 frames), runs the
 * MobileNetV3-w0.4 tagger, and prints the top-5 AudioSet tags over UART.
 *
 * The program returns two tensors: output 0 is the 527 class logits, which
 * is what the tagger needs, and output 1 is the 384-dim pooled embedding
 * for a downstream head. This loop reads output 0 and leaves the embedding
 * in the program's own buffer.
 */

#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "board_hal.h"
#include "executorch_runtime.h"
#include "pre_post.h"
#ifdef E8_SAMPLE_MODE
#include "e8fw_sample.h"
#endif

#define TOP_K 5

_Static_assert(EFFICIENTAT_HOP_SAMPLES % EFFICIENTAT_HOP == 0 &&
               EFFICIENTAT_HOP_SAMPLES <= EFFICIENTAT_WINDOW_SAMPLES,
               "the hop must be whole STFT frames and at most one window");

extern const uint8_t  model_pte[];
extern const uint32_t model_pte_len;

int main(void) {
    board_init();
    board_uart_printf("efficientat_mn04 v0.1 app\r\n");
    board_audio_init(EFFICIENTAT_SR, 1);

    et_program_t *program = et_program_load(model_pte, model_pte_len);
    if (program == NULL) { board_uart_printf("pte load failed\r\n"); return 1; }
    et_method_t *method = et_program_method(program, "forward");

    board_uart_printf("ready\r\n");

    /* Static: 256 KB of audio and 100 KB of features do not belong on the stack. */
    static float audio_buf[EFFICIENTAT_WINDOW_SAMPLES];  /* 2 s at 32 kHz */
    static float mel_buf[EFFICIENTAT_MEL_BANDS * EFFICIENTAT_MEL_FRAMES];
#ifdef E8_SAMPLE_MODE
    /* Sample mode (input from a host-written buffer): every window is
     * reported; the first window's top-1 tag is the answer. */
    uint32_t window = 0;
    efficientat_tag_t first[TOP_K];
#endif

    /* The first read fills the window; each later one shifts it by a hop and
     * reads the hop's new samples. */
    int primed = 0;
    int window_mel_valid = 0;     /* mel_buf holds the previous window's log-mel */
    while (1) {
        if (!primed) {
            if (board_audio_read(audio_buf, EFFICIENTAT_WINDOW_SAMPLES) != 0) continue;
            primed = 1;
        } else {
            memmove(audio_buf, audio_buf + EFFICIENTAT_HOP_SAMPLES,
                    (EFFICIENTAT_WINDOW_SAMPLES - EFFICIENTAT_HOP_SAMPLES) * sizeof(float));
            if (board_audio_read(audio_buf + EFFICIENTAT_WINDOW_SAMPLES - EFFICIENTAT_HOP_SAMPLES,
                                 EFFICIENTAT_HOP_SAMPLES) != 0) continue;
        }

        if (window_mel_valid)
            efficientat_compute_mel_shift(audio_buf, EFFICIENTAT_HOP_SAMPLES / EFFICIENTAT_HOP, mel_buf);
        else
            efficientat_compute_mel(audio_buf, EFFICIENTAT_WINDOW_SAMPLES, mel_buf);
        window_mel_valid = 1;

        et_method_set_input_float(method, 0, mel_buf,
                                  EFFICIENTAT_MEL_BANDS * EFFICIENTAT_MEL_FRAMES);
        if (et_method_execute(method) != ET_OK) continue;

        float logits[EFFICIENTAT_CLASSES];
        et_method_get_output_float(method, 0, logits, EFFICIENTAT_CLASSES);

        efficientat_tag_t tags[TOP_K];
        efficientat_postprocess(logits, tags, TOP_K);
#ifdef E8_SAMPLE_MODE
        if (window == 0)
            for (int i = 0; i < TOP_K; i++) first[i] = tags[i];
        ++window;
        e8fw_result_printf("\"answer\":%u,\"score\":%.4f,\"windows\":%lu,"
                           "\"top5\":[[%u,%.4f],[%u,%.4f],[%u,%.4f],[%u,%.4f],[%u,%.4f]]",
                           first[0].class_id, (double)first[0].score, (unsigned long)window,
                           first[0].class_id, (double)first[0].score,
                           first[1].class_id, (double)first[1].score,
                           first[2].class_id, (double)first[2].score,
                           first[3].class_id, (double)first[3].score,
                           first[4].class_id, (double)first[4].score);
#endif

        board_uart_printf("tags:");
        for (int i = 0; i < TOP_K; i++) {
            board_uart_printf(" [%u]=%.2f", tags[i].class_id,
                              (double)tags[i].score);
        }
        board_uart_printf("\r\n");
    }
    return 0;
}
