#ifndef DS_CNN_S_PRE_POST_H
#define DS_CNN_S_PRE_POST_H

#include <stdint.h>

#define DS_CNN_S_SR         16000
#define DS_CNN_S_MEL_BANDS  40
#define DS_CNN_S_MEL_FRAMES 49
#define DS_CNN_S_CLASSES    12

/* Log-mel front-end parameters. Standardised on the shared audio_pipelines
 * DSP library (power-of-two n_fft, no centering, Slaney mel) so the firmware
 * feature is bit-for-bit the same definition the Python demo/export use.
 *   sr=16000, n_fft=512, hop=320, n_mels=40, fmin=0, fmax=8000, log(.+1e-8).
 * (16000 - 512) / 320 + 1 = 49 frames, matching the model's (1,1,49,40) input. */
#define DS_CNN_S_N_FFT      512
#define DS_CNN_S_HOP        320
#define DS_CNN_S_N_FREQ     (DS_CNN_S_N_FFT / 2 + 1)   /* 257 */
#define DS_CNN_S_LOG_EPS    1e-8f

typedef struct { uint8_t label; float confidence; } ds_cnn_s_result_t;

extern const char *const ds_cnn_s_class_names[DS_CNN_S_CLASSES];

void ds_cnn_s_compute_mel(const float *audio, uint32_t n_samples,
                          float *mel_out);
void ds_cnn_s_postprocess(const float *logits, ds_cnn_s_result_t *out);

#endif
