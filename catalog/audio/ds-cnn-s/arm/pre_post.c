#include "pre_post.h"

#include <math.h>
#include <string.h>

#include "audio_stft.h"
#include "audio_mel.h"
#include "audio_ringbuf.h"

/* Baked Slaney mel filterbank, row-major (DS_CNN_S_MEL_BANDS, DS_CNN_S_N_FREQ).
 * Generated from audio_pipelines.python.mel_filterbank() at export time --
 * see ds_cnn_s_mel.c. Keeping the matrix as opaque data means the device and
 * the Python reference ship exactly one mel formula. */
extern const float ds_cnn_s_mel_weights[DS_CNN_S_MEL_BANDS * DS_CNN_S_N_FREQ];

const char *const ds_cnn_s_class_names[DS_CNN_S_CLASSES] = {
    "yes", "no", "up", "down", "left", "right",
    "on", "off", "stop", "go", "unknown", "silence"
};

/* Log-mel front-end. Streams the 1 s window through the shared STFT / mel
 * primitives one hop at a time -- identical math to mel_spec() in
 * the shared Python audio front end so the C feature matches the training-time
 * Python feature to within float noise (verified < 1e-3 * peak by the
 * audio_pipelines host runner). Output is (DS_CNN_S_MEL_FRAMES, DS_CNN_S_MEL_BANDS),
 * row-major, matching the model's (1, 1, 49, 40) input. */
void ds_cnn_s_compute_mel(const float *audio, uint32_t n_samples,
                          float *mel_out) {
    static audio_stft_ctx_t stft;
    static audio_ringbuf_t rb;
    static float frame[DS_CNN_S_N_FFT];
    static float real[DS_CNN_S_N_FREQ];
    static float imag[DS_CNN_S_N_FREQ];
    static float power[DS_CNN_S_N_FREQ];

    audio_stft_init(&stft, DS_CNN_S_N_FFT, STFT_WIN_HANN_PERIODIC);
    audio_ringbuf_init(&rb);

    /* Zero the feature so trailing frames are well-defined if the input is
     * shorter than expected (the caller passes a full 16000-sample window). */
    memset(mel_out, 0,
           (size_t)DS_CNN_S_MEL_BANDS * DS_CNN_S_MEL_FRAMES * sizeof(float));

    uint32_t fed = 0;       /* samples already pushed into the ring buffer */
    int32_t f = 0;          /* current output frame index */
    while (f < DS_CNN_S_MEL_FRAMES) {
        /* Top the ring buffer up to one analysis frame. */
        while (audio_ringbuf_available(&rb) < DS_CNN_S_N_FFT
               && fed < n_samples) {
            int32_t want = DS_CNN_S_HOP;
            if (fed + (uint32_t)want > n_samples) {
                want = (int32_t)(n_samples - fed);
            }
            audio_ringbuf_push(&rb, &audio[fed], want);
            fed += (uint32_t)want;
        }
        if (audio_ringbuf_available(&rb) < DS_CNN_S_N_FFT) {
            break;  /* not enough samples left for another full frame */
        }

        audio_ringbuf_peek(&rb, frame, DS_CNN_S_N_FFT);
        audio_ringbuf_advance(&rb, DS_CNN_S_HOP);

        audio_stft_frame(&stft, frame, real, imag);
        for (int32_t k = 0; k < DS_CNN_S_N_FREQ; ++k) {
            power[k] = real[k] * real[k] + imag[k] * imag[k];
        }
        float *out = &mel_out[(size_t)f * DS_CNN_S_MEL_BANDS];
        audio_mel_apply_power(power, ds_cnn_s_mel_weights,
                              DS_CNN_S_N_FREQ, DS_CNN_S_MEL_BANDS, out);
        audio_mel_log(out, DS_CNN_S_MEL_BANDS, DS_CNN_S_LOG_EPS);
        ++f;
    }
}

void ds_cnn_s_postprocess(const float *logits, ds_cnn_s_result_t *out) {
    float maxv = logits[0];
    for (uint32_t i = 1; i < DS_CNN_S_CLASSES; i++)
        if (logits[i] > maxv) maxv = logits[i];
    float sum = 0.0f, p[DS_CNN_S_CLASSES];
    for (uint32_t i = 0; i < DS_CNN_S_CLASSES; i++) {
        p[i] = expf(logits[i] - maxv);
        sum += p[i];
    }
    uint8_t best = 0;
    float best_p = p[0] / sum;
    for (uint32_t i = 1; i < DS_CNN_S_CLASSES; i++) {
        float pi = p[i] / sum;
        if (pi > best_p) { best_p = pi; best = (uint8_t)i; }
    }
    out->label = best;
    out->confidence = best_p;
}
