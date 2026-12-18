/*
 * EfficientSED: sound event detection on a microphone stream, one 10 s window at a time.
 *
 * Data flow, every 10 ms:
 *
 *    board_read_audio_hop(hop, 160)                  160 samples of 16 kHz mono
 *    efficientsed_push_hop(hop) -> one mel column    128 bands into column k of the IFM
 *
 * and every 1000th column, which closes a window:
 *
 *    et_method_set_input_float   (1, 1, 128, 1000)   128,000 floats
 *    et_method_execute
 *    et_method_get_output_float  (1, 250, 447)       111,750 class logits, 40 ms rows
 *    efficientsed_decode                             9-frame median, threshold, runs, sigmoid of each peak
 *    UART                                            one line per event, then the top 5 tags
 *
 * The window is bidirectional inside the network, so an event is reported once the
 * 10 s window holding it has been read.
 */

#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "board_hal.h"
#include "executorch_runtime.h"
#include "pre_post.h"

#ifdef E8_SAMPLE_MODE
#include <math.h>
#include <stdarg.h>
#include "e8fw_mailbox.h"
#include "e8fw_sample.h"
#endif

extern const uint8_t  model_pte[];
extern const uint32_t model_pte_len;

#define EFFICIENTSED_MAX_EVENTS 128
#define EFFICIENTSED_TOP_K      5

static float ifm[EFFICIENTSED_IFM_LEN];
static float ofm[EFFICIENTSED_OFM_LEN];
static efficientsed_event_t events[EFFICIENTSED_MAX_EVENTS];
static efficientsed_stream_t stream;

#ifdef E8_SAMPLE_MODE
/*
 * Sample mode (input from a host-written clip). The clip is read as python/demo.py
 * reads it: consecutive 10 s windows, the last one zero-filled past the end of the
 * clip (the image pads the stream with E8FW_AUDIO_TAIL zeros), and output rows past
 * the end of the clip dropped. The answer is the clip-level top tag, the class with
 * the highest logit in any kept 40 ms row, and its probability, the ranking
 * python/demo.py reports as top_k. The output text holds the top 5 and every event,
 * window by window, as JSON.
 */
static float clip_max[EFFICIENTSED_N_CLASSES];
static uint32_t sample_windows, sample_rows, sample_events;

static void sample_out(const char *fmt, ...) __attribute__((format(printf, 1, 2)));
static void sample_out(const char *fmt, ...) {
    char buf[160];
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(buf, sizeof buf, fmt, ap);
    va_end(ap);
    if (n > 0) e8fw_output_append(buf, (uint32_t)(n < (int)sizeof buf ? n : (int)sizeof buf - 1), E8FW_OUT_TEXT);
}

static float sample_sigmoid(float x) { return (float)(1.0 / (1.0 + exp(-(double)x))); }

static void sample_start(void) {
    uint32_t bytes = 0;
    (void)e8fw_input(&bytes, NULL, NULL, NULL);
    uint32_t samples = bytes / 2u;
    sample_windows = samples > (uint32_t)EFFICIENTSED_WINDOW_SAMPLES
        ? (samples + (uint32_t)EFFICIENTSED_WINDOW_SAMPLES - 1u) / (uint32_t)EFFICIENTSED_WINDOW_SAMPLES : 1u;
    uint64_t rows = ((uint64_t)samples * EFFICIENTSED_OUT_FRAMES + EFFICIENTSED_WINDOW_SAMPLES - 1u)
                    / EFFICIENTSED_WINDOW_SAMPLES;
    sample_rows = rows ? (uint32_t)rows : 1u;
    for (int c = 0; c < EFFICIENTSED_N_CLASSES; ++c) clip_max[c] = -HUGE_VALF;
    sample_out("{\"events\":[");
}

/* Fold one window's logits into the clip and list its events; after the last window,
 * report and end the run. */
static void sample_window(uint32_t window, uint32_t n_events) {
    uint32_t first = window * (uint32_t)EFFICIENTSED_OUT_FRAMES;
    for (int t = 0; t < EFFICIENTSED_OUT_FRAMES && first + (uint32_t)t < sample_rows; ++t) {
        const float *row = ofm + t * EFFICIENTSED_N_CLASSES;
        for (int c = 0; c < EFFICIENTSED_N_CLASSES; ++c) {
            if (row[c] > clip_max[c]) clip_max[c] = row[c];
        }
    }
    uint32_t base_ms = window * (uint32_t)(EFFICIENTSED_WINDOW_SAMPLES / 16);
    for (uint32_t i = 0; i < n_events; ++i) {
        sample_out("%s[%.2f,%.2f,\"%s\",%.4f]", sample_events++ ? "," : "",
                   (double)(base_ms + events[i].start_frame * EFFICIENTSED_FRAME_MS) / 1000.0,
                   (double)(base_ms + events[i].end_frame * EFFICIENTSED_FRAME_MS) / 1000.0,
                   efficientsed_labels[events[i].class_index], (double)events[i].peak);
    }
    if (window + 1u < sample_windows) return;

    uint16_t idx[EFFICIENTSED_TOP_K];
    float val[EFFICIENTSED_TOP_K];
    for (uint32_t i = 0; i < EFFICIENTSED_TOP_K; ++i) { idx[i] = 0; val[i] = -HUGE_VALF; }
    for (int c = 0; c < EFFICIENTSED_N_CLASSES; ++c) {
        for (uint32_t i = 0; i < EFFICIENTSED_TOP_K; ++i) {
            if (clip_max[c] > val[i]) {
                for (uint32_t j = EFFICIENTSED_TOP_K - 1u; j > i; --j) { idx[j] = idx[j - 1]; val[j] = val[j - 1]; }
                idx[i] = (uint16_t)c;
                val[i] = clip_max[c];
                break;
            }
        }
    }
    sample_out("],\"top\":[");
    for (uint32_t i = 0; i < EFFICIENTSED_TOP_K; ++i) {
        sample_out("%s[\"%s\",%.4f]", i ? "," : "", efficientsed_labels[idx[i]], (double)sample_sigmoid(val[i]));
    }
    sample_out("]}\n");
    e8fw_result_printf("\"answer\":\"%s\",\"score\":%.4f,\"windows\":%lu,\"rows\":%lu,\"events\":%lu",
                       efficientsed_labels[idx[0]], (double)sample_sigmoid(val[0]),
                       (unsigned long)sample_windows, (unsigned long)sample_rows, (unsigned long)sample_events);
    e8fw_finish();
}
#endif

int main(void) {
    board_init();
    board_uart_printf("efficientsed app\r\n");

    et_program_t *program = et_program_load(model_pte, model_pte_len);
    if (program == NULL) {
        board_uart_printf("pte load failed\r\n");
        return 1;
    }
    et_method_t *method = et_program_method(program, "forward");

    efficientsed_stream_init(&stream);
#ifdef E8_SAMPLE_MODE
    sample_start();
#endif
    board_uart_printf("ready sr=%d window_ms=%d frame_ms=%d classes=%d\r\n",
                      EFFICIENTSED_SR, EFFICIENTSED_WINDOW_SAMPLES / 16,
                      EFFICIENTSED_FRAME_MS, EFFICIENTSED_N_CLASSES);

    float hop[EFFICIENTSED_HOP];
    uint16_t top_index[EFFICIENTSED_TOP_K];
    float top_value[EFFICIENTSED_TOP_K];
    uint32_t window = 0;

    while (1) {
        if (board_read_audio_hop(hop, EFFICIENTSED_HOP) != 0) {
            continue;
        }
        if (efficientsed_push_hop(&stream, hop, ifm) != 1) {
            continue;
        }

        et_method_set_input_float(method, 0, ifm, EFFICIENTSED_IFM_LEN);
        if (et_method_execute(method) != ET_OK) {
            board_uart_printf("window %lu exec err\r\n", (unsigned long)window);
            ++window;
            continue;
        }
        et_method_get_output_float(method, 0, ofm, EFFICIENTSED_OFM_LEN);

        uint32_t base_ms = window * (uint32_t)(EFFICIENTSED_WINDOW_SAMPLES / 16);
        uint32_t n = efficientsed_decode(ofm, EFFICIENTSED_THRESHOLD, events,
                                         EFFICIENTSED_MAX_EVENTS);
        board_uart_printf("window %lu events=%lu\r\n", (unsigned long)window, (unsigned long)n);
        for (uint32_t i = 0; i < n; ++i) {
            board_uart_printf("  %lu-%lu ms %s peak=%d/1000\r\n",
                              (unsigned long)(base_ms + events[i].start_frame * EFFICIENTSED_FRAME_MS),
                              (unsigned long)(base_ms + events[i].end_frame * EFFICIENTSED_FRAME_MS),
                              efficientsed_labels[events[i].class_index],
                              (int)(events[i].peak * 1000.0f));
        }
        efficientsed_clip_top_k(ofm, EFFICIENTSED_TOP_K, top_index, top_value);
        for (uint32_t i = 0; i < EFFICIENTSED_TOP_K; ++i) {
            board_uart_printf("  tag %s %d/1000\r\n", efficientsed_labels[top_index[i]],
                              (int)(top_value[i] * 1000.0f));
        }
#ifdef E8_SAMPLE_MODE
        sample_window(window, n);
#endif
        ++window;
    }
    return 0;
}
