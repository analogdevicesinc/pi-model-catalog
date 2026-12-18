/*
 * Whisper-tiny.en -- pre/post pipeline on Cortex-M55 + Helium / Ethos-U85.
 *
 * Preprocessing layout mirrors the HF Whisper feature extractor:
 *   1. Pad/truncate 16 kHz mono audio to 480000 samples (30 s).
 *   2. Frame with a 400-sample window and a 160-sample hop, each frame
 *      centred on its hop position, windowed with a 400-point periodic Hann,
 *      then zero-padded to 512 for the radix-2 FFT. The reference extractor
 *      reflects the signal at the two clip boundaries where this pads with
 *      zeros, which moves the first and last frame and nothing between them.
 *   3. Apply the 80x257 mel filterbank built for that 512-point grid from the
 *      feature extractor's own band edges, so the device and the Python demo
 *      integrate the same mel triangles.
 *   4. log10(clamp(mel, 1e-10)) then (log_spec - log_spec.max()) + 4 / 4 to
 *      match the Whisper feature extractor's per-clip normalisation.
 *
 * The 80x3000 float32 output is handed to the encoder .pte as input 0.
 *
 * Post: Whisper tokens are emitted over UART as soon as each token commits.
 * Whisper's tokenizer is byte-level, so decoding is a lookup into a flat byte
 * table built from the vocabulary in `weights/hf/` and linked in as
 * `whisper_token_bytes`. No merge table is needed on the device.
 */

#include "pre_post.h"

#include <math.h>
#include <stdio.h>
#include <string.h>

#include "board_hal.h"

/* The byte-level BPE vocabulary, flattened: token id `t` owns the bytes from
 * whisper_token_offsets[t] up to whisper_token_offsets[t + 1]. Defined in
 * whisper_tiny_en_tokenizer.c. */
extern const uint8_t  whisper_token_bytes[];
extern const uint32_t whisper_token_bytes_len;
extern const uint32_t whisper_token_offsets[WHISPER_VOCAB + 1];

int whisper_pre_init(whisper_pre_ctx_t *ctx, const float *mel_weights)
{
    if (ctx == NULL || mel_weights == NULL) {
        return -1;
    }
    memset(ctx, 0, sizeof(*ctx));
    ctx->mel_weights = mel_weights;

    /* The window is 400 points and the FFT is 512, so the window is applied
     * here and the FFT is asked for none of its own. */
    for (int32_t k = 0; k < WHISPER_N_FFT; ++k) {
        ctx->window[k] = 0.5f - 0.5f * cosf(2.0f * 3.14159265358979323846f
                                            * (float)k / (float)WHISPER_N_FFT);
    }
    if (audio_stft_init(&ctx->stft, WHISPER_STFT_N_FFT, STFT_WIN_RECT) != 0) {
        return -2;
    }
    return 0;
}

static void apply_log_and_normalise(float *log_mel, int32_t n)
{
    /* Whisper's feature extractor clamps at 1e-10, takes log10, then
     * normalises: (log_spec - log_spec.max()) clamped at -8, then
     * (x + 4) / 4. Vectorise with Helium intrinsics in a later pass. */
    const float floor_log = -10.0f;
    float max_val = floor_log;
    for (int32_t i = 0; i < n; ++i) {
        float v = log_mel[i];
        if (v < 1e-10f) v = 1e-10f;
        v = log10f(v);
        log_mel[i] = v;
        if (v > max_val) max_val = v;
    }
    const float min_after = max_val - 8.0f;
    for (int32_t i = 0; i < n; ++i) {
        float v = log_mel[i];
        if (v < min_after) v = min_after;
        log_mel[i] = (v + 4.0f) * 0.25f;
    }
}

int whisper_pre_run(whisper_pre_ctx_t *ctx, const float *audio_in)
{
    if (ctx == NULL || audio_in == NULL) {
        return -1;
    }

    float frame[WHISPER_STFT_N_FFT];
    float real[WHISPER_N_FREQ];
    float imag[WHISPER_N_FREQ];

    for (int32_t f = 0; f < WHISPER_N_FRAMES; ++f) {
        /* Centred framing: frame f spans WHISPER_N_FFT samples around
         * f * WHISPER_HOP. Positions outside the clip read zero. */
        const int32_t start = f * WHISPER_HOP - WHISPER_N_FFT / 2;
        for (int32_t i = 0; i < WHISPER_N_FFT; ++i) {
            const int32_t idx = start + i;
            const float sample = (idx >= 0 && idx < WHISPER_AUDIO_SAMPLES)
                               ? audio_in[idx] : 0.0f;
            frame[i] = sample * ctx->window[i];
        }
        for (int32_t i = WHISPER_N_FFT; i < WHISPER_STFT_N_FFT; ++i) {
            frame[i] = 0.0f;
        }
        if (audio_stft_frame(&ctx->stft, frame, real, imag) != 0) {
            return -3;
        }
        float *mel_col = &ctx->mel[f * WHISPER_N_MELS];
        audio_mel_apply(real, imag, ctx->mel_weights,
                        WHISPER_N_FREQ, WHISPER_N_MELS, mel_col);
    }

    /* The model expects (n_mels, n_frames). Above we wrote (n_frames, n_mels).
     * Transpose into log_mel; log + normalise happen in place afterwards. */
    for (int32_t m = 0; m < WHISPER_N_MELS; ++m) {
        for (int32_t f = 0; f < WHISPER_N_FRAMES; ++f) {
            ctx->log_mel[m * WHISPER_N_FRAMES + f] =
                ctx->mel[f * WHISPER_N_MELS + m];
        }
    }
    apply_log_and_normalise(ctx->log_mel, WHISPER_N_MELS * WHISPER_N_FRAMES);
    return 0;
}

bool whisper_post_emit_token(int32_t token_id)
{
    if (token_id == WHISPER_TOK_ENDOFTEXT) {
        board_uart_printf("\r\n");
        return true;
    }
    if (token_id == WHISPER_TOK_STARTOFTRANSCRIPT ||
        token_id == WHISPER_TOK_NOTIMESTAMPS) {
        return false;
    }
    if (token_id < 0 || (uint32_t)token_id >= WHISPER_VOCAB) {
        board_uart_printf("[?]");
        return false;
    }
    const uint32_t start = whisper_token_offsets[token_id];
    const uint32_t end   = whisper_token_offsets[token_id + 1];
    const int32_t  n     = (int32_t)(end - start);
    board_uart_printf("%.*s", n, &whisper_token_bytes[start]);
    return false;
}
