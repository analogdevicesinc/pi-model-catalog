#ifndef MATCHBOXNET_PRE_POST_H
#define MATCHBOXNET_PRE_POST_H

#include <stdint.h>

#define MATCHBOXNET_SR         16000
#define MATCHBOXNET_MEL_BANDS  64
#define MATCHBOXNET_MEL_FRAMES 128
#define MATCHBOXNET_CLASSES    12

/* Log-mel front-end parameters. These match the shared reference
 * audio_pipelines.python.mel_spec(sr=16000, n_fft=512, hop=320, n_mels=64,
 * fmin=0, fmax=8000, log=True) that python/demo.py is standardized on.
 * The native demo n_fft was 480 (30 ms); standardized to 512 because the
 * radix-2 FFT in audio_stft.c needs a power of two. Synthetic weights, so
 * only C<->Python consistency matters. */
#define MATCHBOXNET_N_FFT      512
#define MATCHBOXNET_HOP        320
#define MATCHBOXNET_N_FREQ     (MATCHBOXNET_N_FFT / 2 + 1)   /* 257 */
#define MATCHBOXNET_FMIN       0.0f
#define MATCHBOXNET_FMAX       8000.0f
#define MATCHBOXNET_LOG_EPS    1e-10f

typedef struct { uint8_t label; float confidence; } matchboxnet_result_t;

extern const char *const matchboxnet_class_names[MATCHBOXNET_CLASSES];

void matchboxnet_compute_mel(const float *audio, uint32_t n_samples, float *mel_out);
void matchboxnet_postprocess(const float *logits, matchboxnet_result_t *out);

#endif
