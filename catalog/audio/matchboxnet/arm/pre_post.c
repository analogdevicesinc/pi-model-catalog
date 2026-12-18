#include "pre_post.h"

#include <math.h>
#include <string.h>

#include "audio_stft.h"
#include "audio_mel.h"
#include "audio_ringbuf.h"

/* Baked Slaney mel matrix, row-major (n_mels, n_freq) float32, produced by
 * audio_pipelines.python.mel_filterbank(16000, 512, 64, fmax=8000) -> tofile,
 * committed as a C array in matchboxnet_mel.c. Stored as bytes; reinterpreted as float below. */
extern const uint8_t matchboxnet_mel_weights[];

const char *const matchboxnet_class_names[MATCHBOXNET_CLASSES] = {
    "yes", "no", "up", "down", "left", "right", "on", "off", "stop", "go",
    "unknown", "silence"
};

/*
 * Real log-mel feature extraction, wired to the shared, golden-tested DSP lib.
 *
 * Streaming ring-buffer -> per-hop audio_stft_frame -> power spectrum ->
 * audio_mel_apply_power(baked Slaney matrix) -> audio_mel_log. Mirrors the
 * Python reference audio_pipelines.python.mel_spec(..., log=True) that
 * python/demo.py is standardized on, frame convention and all (no centering,
 * (L - n_fft) / hop + 1 frames).
 *
 * Output layout matches what the .pte consumes: a (n_mels, n_frames) =
 * (64, 128) tensor flattened row-major (band-major: all frames of band 0,
 * then band 1, ...). Frames beyond what the audio yields are left at the
 * empty-energy floor log(eps) so the buffer is always fully defined.
 */
void matchboxnet_compute_mel(const float *audio, uint32_t n_samples, float *mel_out) {
    const float *mel_w = (const float *)(const void *)matchboxnet_mel_weights;

    static audio_stft_ctx_t stft;
    static audio_ringbuf_t rb;
    audio_stft_init(&stft, MATCHBOXNET_N_FFT, STFT_WIN_HANN_PERIODIC);
    audio_ringbuf_init(&rb);

    /* Pre-fill every cell with the empty-energy floor: log(0 + eps). The model
     * always sees a fully-defined (64, 128) feature even for short audio. */
    const float floor_val = logf(MATCHBOXNET_LOG_EPS);
    for (int i = 0; i < MATCHBOXNET_MEL_BANDS * MATCHBOXNET_MEL_FRAMES; ++i) {
        mel_out[i] = floor_val;
    }

    static float frame[MATCHBOXNET_N_FFT];
    static float real[MATCHBOXNET_N_FREQ];
    static float imag[MATCHBOXNET_N_FREQ];
    static float power[MATCHBOXNET_N_FREQ];
    static float mel_col[MATCHBOXNET_MEL_BANDS];

    uint32_t pos = 0;
    int frame_idx = 0;
    while (frame_idx < MATCHBOXNET_MEL_FRAMES) {
        /* Top the ring buffer up to one analysis frame. */
        while (audio_ringbuf_available(&rb) < MATCHBOXNET_N_FFT && pos < n_samples) {
            uint32_t remaining = n_samples - pos;
            int chunk = remaining < (uint32_t)MATCHBOXNET_HOP
                            ? (int)remaining : MATCHBOXNET_HOP;
            audio_ringbuf_push(&rb, &audio[pos], chunk);
            pos += (uint32_t)chunk;
        }
        if (audio_ringbuf_available(&rb) < MATCHBOXNET_N_FFT) {
            break;  /* not enough audio left for another full frame */
        }

        audio_ringbuf_peek(&rb, frame, MATCHBOXNET_N_FFT);
        audio_ringbuf_advance(&rb, MATCHBOXNET_HOP);

        audio_stft_frame(&stft, frame, real, imag);
        for (int k = 0; k < MATCHBOXNET_N_FREQ; ++k) {
            power[k] = real[k] * real[k] + imag[k] * imag[k];
        }
        audio_mel_apply_power(power, mel_w, MATCHBOXNET_N_FREQ,
                              MATCHBOXNET_MEL_BANDS, mel_col);
        audio_mel_log(mel_col, MATCHBOXNET_MEL_BANDS, MATCHBOXNET_LOG_EPS);

        /* Scatter this frame into the band-major (n_mels, n_frames) buffer. */
        for (int m = 0; m < MATCHBOXNET_MEL_BANDS; ++m) {
            mel_out[m * MATCHBOXNET_MEL_FRAMES + frame_idx] = mel_col[m];
        }
        ++frame_idx;
    }
}

void matchboxnet_postprocess(const float *logits, matchboxnet_result_t *out) {
    float maxv = logits[0];
    for (uint32_t i = 1; i < MATCHBOXNET_CLASSES; i++)
        if (logits[i] > maxv) maxv = logits[i];
    float sum = 0.0f, p[MATCHBOXNET_CLASSES];
    for (uint32_t i = 0; i < MATCHBOXNET_CLASSES; i++) {
        p[i] = expf(logits[i] - maxv);
        sum += p[i];
    }
    uint8_t best = 0;
    float best_p = p[0] / sum;
    for (uint32_t i = 1; i < MATCHBOXNET_CLASSES; i++) {
        float pi = p[i] / sum;
        if (pi > best_p) { best_p = pi; best = (uint8_t)i; }
    }
    out->label = best;
    out->confidence = best_p;
}
