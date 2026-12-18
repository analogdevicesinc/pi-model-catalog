#ifndef EFFICIENTSED_PRE_POST_H
#define EFFICIENTSED_PRE_POST_H

#include <stdint.h>

/*
 * EfficientSED: frame-level sound event detection over 447 AudioSet Strong classes.
 *
 * Front end, the same arithmetic as python/model.py compute_features:
 *
 *   x, n samples of 16 kHz mono
 *   y[i] = x[i + 1] - 0.97 x[i]                    pre-emphasis, n - 1 samples
 *   frame f = y[160 f .. 160 f + 511]              no centring, no padding
 *   400-sample symmetric Hann centred in the 512-sample frame (56 zeros either side)
 *   power spectrum, 257 bins
 *   128 Kaldi mel triangles from 0 to 7000 Hz      efficientsed_mel.bin, row-major (128, 257)
 *   log(max(mel, 1e-7)), then (x + 4.5) / 5
 *
 * A buffer of n samples gives (n - 1 - 512) / 160 + 1 frames. The network reads
 * EFFICIENTSED_BUFFER_SAMPLES, one 10 s window plus 256 samples of the neighbouring
 * audio either side, which gives exactly EFFICIENTSED_N_FRAMES frames: the
 * (1, 1, 128, 1000) input tensor, row-major (mel band, frame).
 *
 * The program returns (1, 250, 447) class logits, one row per 40 ms frame. A class
 * is active in a frame when its 9-frame median logit is above the logit of
 * EFFICIENTSED_THRESHOLD, which is the median probability above the threshold since
 * the sigmoid is monotone; the sigmoid itself runs only for the values printed.
 */

#define EFFICIENTSED_SR              16000
#define EFFICIENTSED_N_FFT           512
#define EFFICIENTSED_HOP             160
#define EFFICIENTSED_WIN_LENGTH      400
#define EFFICIENTSED_N_FREQ          (EFFICIENTSED_N_FFT / 2 + 1)
#define EFFICIENTSED_N_MELS          128
#define EFFICIENTSED_PREEMPHASIS     0.97f
#define EFFICIENTSED_LOG_EPS         1e-7f
#define EFFICIENTSED_NORM_OFFSET     4.5f
#define EFFICIENTSED_NORM_SCALE      5.0f
#define EFFICIENTSED_WINDOW_SAMPLES  160000
#define EFFICIENTSED_WINDOW_HOP      160000
#define EFFICIENTSED_CONTEXT         256
#define EFFICIENTSED_BUFFER_SAMPLES  (EFFICIENTSED_WINDOW_SAMPLES + 2 * EFFICIENTSED_CONTEXT)
#define EFFICIENTSED_N_FRAMES        1000
#define EFFICIENTSED_OUT_FRAMES      250
#define EFFICIENTSED_N_CLASSES       447
#define EFFICIENTSED_FRAME_MS        40
#define EFFICIENTSED_MEDIAN_WIDTH  9
#define EFFICIENTSED_THRESHOLD       0.30f

#define EFFICIENTSED_IFM_LEN         (EFFICIENTSED_N_MELS * EFFICIENTSED_N_FRAMES)
#define EFFICIENTSED_OFM_LEN         (EFFICIENTSED_OUT_FRAMES * EFFICIENTSED_N_CLASSES)

/* Samples of history the streaming front end keeps: one frame, its pre-emphasis
 * lead sample and one hop. */
#define EFFICIENTSED_STREAM_HIST     (EFFICIENTSED_N_FFT + 1 + EFFICIENTSED_HOP)

/*
 * One-shot front end. n samples in; out receives row-major (N_MELS, frames) with
 * frames = (n - 1 - N_FFT) / HOP + 1. Given EFFICIENTSED_BUFFER_SAMPLES samples it
 * writes the whole network input. Returns 0, or -1 when n < N_FFT + 1.
 */
int efficientsed_compute_features(const float *audio, uint32_t n, float *out);

/*
 * Streaming front end, what the firmware loop calls. Every EFFICIENTSED_HOP samples
 * pushed completes one mel frame, written into column (frame % N_FRAMES) of ifm.
 * Frame g reads audio samples 160 g - 256 .. 160 g + 256, with zeros before the
 * stream starts, so window w of the stream holds exactly the tensor the one-shot
 * call computes from the buffer starting 256 samples before sample 160000 w.
 * Returns 1 when the column just written completes a window, 0 otherwise.
 */
typedef struct {
    float    hist[EFFICIENTSED_STREAM_HIST];
    uint32_t hops;
} efficientsed_stream_t;

void efficientsed_stream_init(efficientsed_stream_t *s);
int  efficientsed_push_hop(efficientsed_stream_t *s, const float *hop, float *ifm);

/*
 * Post-processing of one window. logits is the program output, row-major
 * (OUT_FRAMES, N_CLASSES). Each class is median filtered over 9 frames with the
 * edge frames reflected, frames whose median probability is above threshold (a
 * probability) are active, and each run of active frames is one event. Events are
 * sorted by first frame, then by falling peak. Returns the number written, at most
 * max_events.
 */
typedef struct {
    uint16_t class_index;
    uint16_t start_frame;   /* first active 40 ms frame in the window */
    uint16_t end_frame;     /* one past the last active frame */
    float    peak;          /* sigmoid of the highest unfiltered logit inside the run */
} efficientsed_event_t;

uint32_t efficientsed_decode(const float *logits, float threshold,
                             efficientsed_event_t *events, uint32_t max_events);

/* The k classes with the highest logit in any frame of the window, highest first, with
 * value[i] the probability of that frame. */
void efficientsed_clip_top_k(const float *logits, uint32_t k, uint16_t *index, float *value);

/* Display names in output order, as in weights/efficientsed_classes.csv. */
extern const char *const efficientsed_labels[EFFICIENTSED_N_CLASSES];

#endif
