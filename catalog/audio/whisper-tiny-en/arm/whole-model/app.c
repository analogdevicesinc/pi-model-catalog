/*
 * Whisper-tiny.en -- ARM application.
 *
 * Pipeline per 30-s window:
 *   1. Fill a 480000-sample float32 buffer from the PDM mic (30 s at 16 kHz).
 *   2. Pre: log-mel -> (80, 3000) float32.
 *   3. Encoder .pte: mel -> (1500, 384) hidden states.
 *   4. Decoder loop: a stateless token step. Each call takes the last token
 *      and the encoder hidden states only; no KV cache is carried between
 *      steps. Emit each committed token over UART as soon as it arrives.
 *
 * Target: Alif Ensemble E4 / E6 / E8 (DK-E8 build). The fp32 XNNPACK .pte pair is
 * ~151 MB total and needs external RAM plus NPU acceleration for real-time.
 * The firmware consumes two .pte blobs linked in as `encoder_pte` and
 * `decoder_pte`.
 */

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "board_hal.h"
#include "executorch_runtime.h"
#include "pre_post.h"

/* The two programs as byte arrays, supplied by the firmware that links this app. */
extern const uint8_t  encoder_pte[];
extern const uint32_t encoder_pte_len;
extern const uint8_t  decoder_pte[];
extern const uint32_t decoder_pte_len;
extern const float    whisper_mel_weights[];  /* (80, 257) row-major */

/* Static buffers. Placed in external RAM by the linker script. */
static float audio_buf[WHISPER_AUDIO_SAMPLES];
static whisper_pre_ctx_t pre_ctx;
static float encoder_hidden[WHISPER_ENC_SEQ * WHISPER_D_MODEL];

static float logits[WHISPER_VOCAB];

static int32_t greedy_argmax(const float *x, int32_t n)
{
    int32_t best = 0;
    float   top  = x[0];
    for (int32_t i = 1; i < n; ++i) {
        if (x[i] > top) {
            top  = x[i];
            best = i;
        }
    }
    return best;
}

int main(void)
{
    board_init();
    board_uart_printf("whisper-tiny-en v1.0 app\r\n");

    /* Load both ExecuTorch programs. */
    et_program_t *enc_prog = et_program_load(encoder_pte, encoder_pte_len);
    et_program_t *dec_prog = et_program_load(decoder_pte, decoder_pte_len);
    if (enc_prog == NULL || dec_prog == NULL) {
        board_uart_printf("pte load failed\r\n");
        return 1;
    }
    et_method_t *enc_forward = et_program_method(enc_prog, "forward");
    et_method_t *dec_forward = et_program_method(dec_prog, "forward");

    if (whisper_pre_init(&pre_ctx, whisper_mel_weights) != 0) {
        board_uart_printf("pre init failed\r\n");
        return 2;
    }
    board_uart_printf("ready\r\n");

    if (board_audio_init(WHISPER_SR, 1) != 0) {
        board_uart_printf("mic init failed\r\n");
        return 3;
    }

    while (1) {
        /* 1. Capture 30 s of audio. */
        if (board_audio_read(audio_buf, WHISPER_AUDIO_SAMPLES) != 0) {
            board_uart_printf("mic read failed\r\n");
            continue;
        }

        /* 2. Pre: log-mel. */
        if (whisper_pre_run(&pre_ctx, audio_buf) != 0) {
            board_uart_printf("pre run failed\r\n");
            continue;
        }

        /* 3. Encoder. */
        et_method_set_input_float(enc_forward, 0, pre_ctx.log_mel,
                                  WHISPER_N_MELS * WHISPER_N_FRAMES);
        if (et_method_execute(enc_forward) != ET_OK) {
            board_uart_printf("enc exec err\r\n");
            continue;
        }
        et_method_get_output_float(enc_forward, 0, encoder_hidden,
                                   WHISPER_ENC_SEQ * WHISPER_D_MODEL);

        /* 4. Decoder loop, one stateless step per token. */
        int64_t token_id = WHISPER_TOK_STARTOFTRANSCRIPT;
        /* tiny.en convention: start of transcript, then no-timestamps sentinel
         * primes the decoder to emit plain text. */
        whisper_post_emit_token((int32_t)token_id);
        token_id = WHISPER_TOK_NOTIMESTAMPS;

        for (int32_t step = 0; step < WHISPER_MAX_DEC_LEN; ++step) {
            et_method_set_input_int64 (dec_forward, 0, &token_id, 1);
            et_method_set_input_float (dec_forward, 1, encoder_hidden,
                                       WHISPER_ENC_SEQ * WHISPER_D_MODEL);
            if (et_method_execute(dec_forward) != ET_OK) {
                board_uart_printf("dec exec err\r\n");
                break;
            }
            et_method_get_output_float(dec_forward, 0, logits, WHISPER_VOCAB);

            const int32_t next = greedy_argmax(logits, WHISPER_VOCAB);
            if (whisper_post_emit_token(next)) {
                break;                              /* <|endoftext|> */
            }
            token_id = next;
        }
        board_uart_printf("---\r\n");
    }
    return 0;
}
