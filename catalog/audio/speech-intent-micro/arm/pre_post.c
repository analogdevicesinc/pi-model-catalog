#include "pre_post.h"

#include <math.h>
#include <string.h>

#include "audio_stft.h"
#include "audio_mel.h"
#include "audio_ringbuf.h"
#include "board_hal.h"

/* Baked Slaney mel filterbank, row-major (INTENT_N_MELS, INTENT_N_FREQ), and
 * the orthonormal DCT-II matrix, row-major (INTENT_N_MFCC, INTENT_N_MELS).
 * Both are generated from the shared audio_pipelines Python reference at
 * export time so the device and the
 * Python demo ship exactly one MFCC definition. */
extern const float speech_intent_micro_mel_weights[INTENT_N_MELS * INTENT_N_FREQ];
extern const float speech_intent_micro_dct_weights[INTENT_N_MFCC * INTENT_N_MELS];

const char *const intent_action_names[INTENT_N_ACTIONS] = {
    "on", "off", "up", "down"
};
const char *const intent_object_names[INTENT_N_OBJECTS] = {
    "bed", "bird", "cat", "dog", "house"
};
const char *const intent_location_names[INTENT_N_LOCATIONS] = {
    "left", "right", "forward", "backward"
};

/* MFCC front-end. Streams the window through the shared STFT / mel primitives
 * one hop at a time -- identical math to mel_spec() in
 * the shared Python audio front end -- then projects each log-mel frame with the
 * baked orthonormal DCT-II matrix. Writes into the model's
 * (INTENT_N_MFCC, INTENT_N_FRAMES) row-major layout: mfcc_out[c*N_FRAMES + t]. */
void intent_compute_mfcc(const float *audio, uint32_t n_samples, float *mfcc_out) {
    static audio_stft_ctx_t stft;
    static audio_ringbuf_t rb;
    static float window[INTENT_MFCC_WINDOW];
    static float frame[INTENT_N_FFT];
    static float real[INTENT_N_FREQ];
    static float imag[INTENT_N_FREQ];
    static float power[INTENT_N_FREQ];
    static float logmel[INTENT_N_MELS];

    /* Crop / zero-pad the input to exactly INTENT_MFCC_WINDOW samples so we
       always emit INTENT_N_FRAMES frames, matching the Python demo. */
    memset(window, 0, sizeof(window));
    uint32_t copy = n_samples < (uint32_t)INTENT_MFCC_WINDOW
                  ? n_samples : (uint32_t)INTENT_MFCC_WINDOW;
    memcpy(window, audio, copy * sizeof(float));

    memset(mfcc_out, 0,
           (size_t)INTENT_N_MFCC * INTENT_N_FRAMES * sizeof(float));

    audio_stft_init(&stft, INTENT_N_FFT, STFT_WIN_HANN_PERIODIC);
    audio_ringbuf_init(&rb);

    uint32_t fed = 0;
    int32_t t = 0;          /* current output frame (time) index */
    while (t < INTENT_N_FRAMES) {
        while (audio_ringbuf_available(&rb) < INTENT_N_FFT
               && fed < (uint32_t)INTENT_MFCC_WINDOW) {
            int32_t want = INTENT_HOP;
            if (fed + (uint32_t)want > (uint32_t)INTENT_MFCC_WINDOW) {
                want = (int32_t)((uint32_t)INTENT_MFCC_WINDOW - fed);
            }
            audio_ringbuf_push(&rb, &window[fed], want);
            fed += (uint32_t)want;
        }
        if (audio_ringbuf_available(&rb) < INTENT_N_FFT) {
            break;
        }

        audio_ringbuf_peek(&rb, frame, INTENT_N_FFT);
        audio_ringbuf_advance(&rb, INTENT_HOP);

        audio_stft_frame(&stft, frame, real, imag);
        for (int32_t k = 0; k < INTENT_N_FREQ; ++k) {
            power[k] = real[k] * real[k] + imag[k] * imag[k];
        }
        audio_mel_apply_power(power, speech_intent_micro_mel_weights,
                              INTENT_N_FREQ, INTENT_N_MELS, logmel);
        audio_mel_log(logmel, INTENT_N_MELS, INTENT_LOG_EPS);

        /* DCT-II projection into the transposed (coeff, frame) layout. */
        for (int32_t c = 0; c < INTENT_N_MFCC; ++c) {
            const float *row =
                &speech_intent_micro_dct_weights[(size_t)c * INTENT_N_MELS];
            float acc = 0.0f;
            for (int32_t m = 0; m < INTENT_N_MELS; ++m) {
                acc += row[m] * logmel[m];
            }
            mfcc_out[(size_t)c * INTENT_N_FRAMES + t] = acc;
        }
        ++t;
    }
}

/* Speech-presence gate, ahead of the model. See pre_post.h for the definition
   and python/speech_gate.py for the same arithmetic on the laptop side. */
float intent_speech_modulation(const float *audio, uint32_t n_samples) {
    static float trig[INTENT_GATE_N_BLOCKS][2];   /* cos, sin at 2*pi*m/N */
    static float hann[INTENT_GATE_N_BLOCKS];
    static int tables_ready = 0;
    static float env[INTENT_GATE_N_BLOCKS];

    if (!tables_ready) {
        for (int32_t m = 0; m < INTENT_GATE_N_BLOCKS; ++m) {
            float a = 2.0f * 3.14159265358979323846f * (float)m / (float)INTENT_GATE_N_BLOCKS;
            trig[m][0] = cosf(a);
            trig[m][1] = sinf(a);
            hann[m] = 0.5f * (1.0f - cosf(2.0f * 3.14159265358979323846f
                                          * (float)m / (float)(INTENT_GATE_N_BLOCKS - 1)));
        }
        tables_ready = 1;
    }

    /* Mean square per block, with samples past the end of the clip read as 0. */
    float ms_max = 0.0f;
    for (int32_t b = 0; b < INTENT_GATE_N_BLOCKS; ++b) {
        float acc = 0.0f;
        for (int32_t i = 0; i < INTENT_GATE_BLOCK; ++i) {
            uint32_t n = (uint32_t)(b * INTENT_GATE_BLOCK + i);
            float s = n < n_samples ? audio[n] : 0.0f;
            acc += s * s;
        }
        env[b] = acc / (float)INTENT_GATE_BLOCK;
        if (env[b] > ms_max) { ms_max = env[b]; }
    }

    /* Log envelope, floored relative to this window's own loudest block, then
       mean-subtracted and Hann-windowed. Both steps are what makes the score
       independent of recording level. */
    const float floor_ms = INTENT_GATE_FLOOR_REL * ms_max;
    float mean = 0.0f;
    for (int32_t b = 0; b < INTENT_GATE_N_BLOCKS; ++b) {
        float v = env[b] > floor_ms ? env[b] : floor_ms;
        env[b] = 0.5f * logf(v + 1e-30f);
        mean += env[b];
    }
    mean /= (float)INTENT_GATE_N_BLOCKS;
    for (int32_t b = 0; b < INTENT_GATE_N_BLOCKS; ++b) {
        env[b] = (env[b] - mean) * hann[b];
    }

    /* Band power over the modulation bins only: 16 bins, so a direct DFT over
       those bins is cheaper than a transform of the whole envelope. */
    float power = 0.0f;
    for (int32_t k = INTENT_GATE_BIN_LO; k <= INTENT_GATE_BIN_HI; ++k) {
        float re = 0.0f, im = 0.0f;
        for (int32_t b = 0; b < INTENT_GATE_N_BLOCKS; ++b) {
            int32_t m = (k * b) % INTENT_GATE_N_BLOCKS;
            re += env[b] * trig[m][0];
            im += env[b] * trig[m][1];
        }
        power += (re * re + im * im) / (float)INTENT_GATE_N_BLOCKS;
    }
    return sqrtf(power);
}

int intent_speech_present(const float *audio, uint32_t n_samples) {
    return intent_speech_modulation(audio, n_samples) >= INTENT_GATE_THRESHOLD;
}

int intent_capture_window(float *window_out) {
    /* board_audio_read() fills the window with microphone samples on a board
       with a microphone, and with the host's clip in the DK-E8 image. */
    return board_audio_read(window_out, INTENT_MFCC_WINDOW);
}

void intent_capture_and_extract_mfcc(float *mfcc_out) {
    /* Read a window of audio from the codec, then run the real MFCC front-end
       over it. intent_compute_mfcc crops / zero-pads to INTENT_MFCC_WINDOW
       internally. */
    static float window[INTENT_MFCC_WINDOW];
    if (intent_capture_window(window) != 0) {
        return;
    }
    intent_compute_mfcc(window, INTENT_MFCC_WINDOW, mfcc_out);
}

static uint8_t argmax(const float *v, int n) {
    uint8_t best = 0;
    float best_v = v[0];
    for (int i = 1; i < n; i++) {
        if (v[i] > best_v) { best_v = v[i]; best = (uint8_t)i; }
    }
    return best;
}

static float softmax_max(const float *v, int n, uint8_t idx) {
    float maxv = v[0];
    for (int i = 1; i < n; i++) if (v[i] > maxv) maxv = v[i];
    float sum = 0.0f;
    for (int i = 0; i < n; i++) sum += expf(v[i] - maxv);
    return expf(v[idx] - maxv) / sum;
}

void intent_postprocess(const float *action_logits,
                        const float *object_logits,
                        const float *location_logits,
                        intent_result_t *out) {
    out->action = argmax(action_logits, INTENT_N_ACTIONS);
    out->object = argmax(object_logits, INTENT_N_OBJECTS);
    out->location = argmax(location_logits, INTENT_N_LOCATIONS);
    out->action_conf = softmax_max(action_logits, INTENT_N_ACTIONS, out->action);
    out->object_conf = softmax_max(object_logits, INTENT_N_OBJECTS, out->object);
    out->location_conf = softmax_max(location_logits, INTENT_N_LOCATIONS, out->location);
}
