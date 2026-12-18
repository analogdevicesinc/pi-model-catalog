/*
 * YAMNet audio-tagging firmware.
 *
 * Reads 16 kHz mono microphone PCM in 10 ms blocks, builds 96 x 64 log-mel patches on
 * the Cortex-M55 (frontend.c), and runs the MobileNetV1 classifier once per 0.48 s on
 * the program in arm/npu/yamnet_ethosu85.pte (the Ethos-U85 program on the Alif Ensemble E4/E6/E8). Per patch it
 * prints the top-3 AudioSet tags and the head of the 1024-D embedding.
 */

#include <stdint.h>
#include <stdio.h>
#include "board_hal.h"
#include "executorch_runtime.h"
#include "pre_post.h"

#ifdef E8_SAMPLE_MODE
#include <string.h>
#include "e8fw_mailbox.h"
#include "e8fw_sample.h"
#endif

extern const uint8_t  model_pte[];
extern const uint32_t model_pte_len;

#define TOPK 3

int main(void) {
    board_init();
    board_uart_printf("yamnet v1.1 audio tagger\r\n");
    board_audio_init(YM_SR, 1);

    static ym_frontend_t fe;
    if (ym_frontend_init(&fe) != 0) {
        board_uart_printf("front end init failed\r\n");
        return 1;
    }

    et_program_t *program = et_program_load(model_pte, model_pte_len);
    if (!program) {
        board_uart_printf("pte load failed\r\n");
        return 1;
    }
    et_method_t *method = et_program_method(program, "forward");
    if (!method) {
        board_uart_printf("method 'forward' missing\r\n");
        return 1;
    }

    board_uart_printf("ready (sr=%d, patch=%dx%d, classes=%d, emb=%d)\r\n",
                      YM_SR, YM_MEL_FRAMES, YM_MEL_BINS, YM_NUM_CLASSES, YM_EMBED_DIM);

    static int16_t pcm[YM_BLOCK_SAMP];
    static float   block[YM_BLOCK_SAMP];
    static float   scores[YM_NUM_CLASSES];
    static float   embed[YM_EMBED_DIM];
    ym_topk_t      top[TOPK];
    uint32_t       patch = 0;
#ifdef E8_SAMPLE_MODE
    /* Sample mode (input from a host-written buffer): the clip is zero-padded
     * at the end to whole patch hops, as python/model.py pads it, so the board
     * scores the same patches. The answer is the clip-level top class (sigmoid
     * scores summed over patches, the ranking python/demo.py reports as top_k);
     * the output buffer holds the mean 1024-D embedding. */
    static float agg[YM_NUM_CLASSES];
    static float emb_sum[YM_EMBED_DIM];
    const uint32_t n_in = e8fw_input_remaining();
    const uint32_t want = 1u + (n_in > YM_PATCH_SAMP
                                ? (n_in - YM_PATCH_SAMP + YM_HOP_SAMP - 1u) / YM_HOP_SAMP : 0u);
#endif

    while (1) {
#ifdef E8_SAMPLE_MODE
        if (patch >= want) {
            for (int i = 0; i < YM_EMBED_DIM; i++) emb_sum[i] /= (float)patch;
            e8fw_output_append(emb_sum, sizeof(emb_sum), E8FW_OUT_F32);
            e8fw_finish();
        }
        if (e8fw_input_remaining() == 0u) memset(pcm, 0, sizeof(pcm));
        else
#endif
        if (board_read_audio_frame(pcm, YM_BLOCK_SAMP) != 0) continue;
        ym_pcm_to_float(pcm, block, YM_BLOCK_SAMP);
        if (!ym_frontend_push(&fe, block)) continue;

        /* input 0: patch[1, 1, 96, 64]; outputs: logits[1, 521], embedding[1, 1024] */
        et_method_set_input_float(method, 0, fe.patch, YM_MEL_FRAMES * YM_MEL_BINS);
        if (et_method_execute(method) != ET_OK) {
            board_uart_printf("infer fail patch=%u\r\n", (unsigned)patch);
            continue;
        }
        et_method_get_output_float(method, 0, scores, YM_NUM_CLASSES);
        et_method_get_output_float(method, 1, embed, YM_EMBED_DIM);
        ym_sigmoid(scores, YM_NUM_CLASSES);

        ym_topk(scores, TOPK, top);
        board_uart_printf("patch=%u top: [%d]=%.3f [%d]=%.3f [%d]=%.3f emb0=%.3f\r\n",
                          (unsigned)patch,
                          top[0].cls, (double)top[0].score,
                          top[1].cls, (double)top[1].score,
                          top[2].cls, (double)top[2].score,
                          (double)embed[0]);
        patch++;
#ifdef E8_SAMPLE_MODE
        for (int i = 0; i < YM_NUM_CLASSES; i++) agg[i] += scores[i];
        for (int i = 0; i < YM_EMBED_DIM; i++) emb_sum[i] += embed[i];
        {
            ym_topk_t clip[TOPK];
            float total = 0.0f;
            for (int i = 0; i < YM_NUM_CLASSES; i++) total += agg[i];
            ym_topk(agg, TOPK, clip);
            e8fw_result_printf("\"answer\":%d,\"score\":%.6f,\"top3\":[[%d,%.6f],[%d,%.6f],[%d,%.6f]],"
                               "\"patches\":%lu",
                               clip[0].cls, (double)(clip[0].score / total),
                               clip[0].cls, (double)(clip[0].score / total),
                               clip[1].cls, (double)(clip[1].score / total),
                               clip[2].cls, (double)(clip[2].score / total),
                               (unsigned long)patch);
        }
#endif
    }
    return 0;
}
