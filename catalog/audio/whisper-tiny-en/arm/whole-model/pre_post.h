#ifndef WHISPER_TINY_EN_PRE_POST_H
#define WHISPER_TINY_EN_PRE_POST_H

/*
 * Whisper-tiny.en -- pre/post helpers for the on-device pipeline.
 *
 * Preprocessing: 480000 samples of 16 kHz mono float32 -> (80, 3000) log-mel
 * spectrogram. Frames are 400 samples with a 160-sample hop, centred on the
 * hop position exactly as the reference feature extractor centres them, and
 * windowed with a 400-point periodic Hann. The FFT that follows is radix-2 at
 * 512 points, so the windowed frame is zero-padded from 400 to 512 and the
 * mel bank is built on the 257-bin grid that produces. Mel projection and log
 * are in this file; the FFT is the shared audio pipeline (Helium/CMSIS-DSP backend
 * on M55).
 *
 * Postprocessing: BPE token ids -> UTF-8 text. Whisper's vocabulary is
 * byte-level, so a token id maps straight to a span of bytes and the device
 * needs no merge table: the decoder indexes a flat table built from
 * `weights/hf/` and emits UTF-8 over UART as soon as each token commits.
 */

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "audio_mel.h"
#include "audio_stft.h"

#define WHISPER_SR              16000
#define WHISPER_WINDOW_SEC      30
#define WHISPER_AUDIO_SAMPLES   (WHISPER_SR * WHISPER_WINDOW_SEC)   /* 480000 */
#define WHISPER_N_FFT           400    /* analysis window, in samples   */
#define WHISPER_STFT_N_FFT      512    /* radix-2 FFT the window pads to */
#define WHISPER_N_FREQ          (WHISPER_STFT_N_FFT / 2 + 1)   /* 257 */
#define WHISPER_HOP             160
#define WHISPER_N_MELS          80
#define WHISPER_N_FRAMES        3000
#define WHISPER_ENC_SEQ         1500
#define WHISPER_D_MODEL         384
#define WHISPER_VOCAB           51864
#define WHISPER_N_LAYERS        4
#define WHISPER_N_HEADS         6
#define WHISPER_HEAD_DIM        (WHISPER_D_MODEL / WHISPER_N_HEADS)    /* 64 */
#define WHISPER_MAX_DEC_LEN     224                                   /* soft cap */

/* Whisper English-only special tokens (tiny.en vocab). */
#define WHISPER_TOK_STARTOFTRANSCRIPT  50257
#define WHISPER_TOK_NOTIMESTAMPS       50362
#define WHISPER_TOK_ENDOFTEXT          50256

typedef struct {
    audio_stft_ctx_t stft;          /* initialised at boot, n_fft = 512 */
    float            window[WHISPER_N_FFT];  /* 400-point periodic Hann */
    const float      *mel_weights;  /* (80, 257) row-major */
    float             mel[WHISPER_N_MELS * WHISPER_N_FRAMES];
    float             log_mel[WHISPER_N_MELS * WHISPER_N_FRAMES];
} whisper_pre_ctx_t;

int  whisper_pre_init(whisper_pre_ctx_t *ctx, const float *mel_weights);

/* Compute (80, 3000) log-mel from 480000 float32 samples. Output laid out
 * as row-major (n_mels, n_frames) to match the PyTorch feature extractor. */
int  whisper_pre_run(whisper_pre_ctx_t *ctx, const float *audio_in);

/* Convert one decoded token id to UTF-8 bytes and emit over UART.
 * Returns non-zero if the token ends the transcription. */
bool whisper_post_emit_token(int32_t token_id);

#endif /* WHISPER_TINY_EN_PRE_POST_H */
