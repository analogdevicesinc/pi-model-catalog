/* The pipeline seam: where the three stages plug into app.c.
 *
 * This header is not frozen. The frozen set is wh_mem.h, wh_time.h, wh_npu.h, wh_model.h,
 * wh_audio.h and wh_result.h. This one is a seam and may grow arguments, so that a stage can be
 * added without editing app.c or another stage's files.
 *
 * Every stage is a weak symbol with a stub definition in wh_stages.c. A strong definition in its
 * own translation unit displaces the stub at link time: no #ifdef, no registration table, no edit
 * to a shared file. A stage that is not there returns WH_STAGE_UNIMPL and app.c publishes
 * WH_FAIL_UNIMPL with R_PHASE naming which stage was missing. There is no configuration in which a
 * missing stage produces a number.
 *
 * Who defines what:
 *   wh_stage_frontend   pre_post.c   (calls wh_mel_frame(); see app/wh_audio.h)
 *   wh_stage_encoder    app/wh_encoder.c
 *   wh_stage_decoder    app/wh_decoder.c, plus the M55 argmax, gate and gather path
 *
 * Each returns 0 on success or a negative code; a negative return aborts the run and is published
 * verbatim in R_ERROR next to the WH_FAIL_* status. Each also accumulates its own cycles into the
 * wh_stage_ctx counters, because the result block's per-stage buckets are documented as exhaustive
 * and non-overlapping and the only way to keep that true is for the stage that spends the cycles to
 * be the thing that counts them.
 */
#ifndef WH_STAGES_H
#define WH_STAGES_H

#include <stdint.h>

#define WH_STAGE_OK       0
#define WH_STAGE_UNIMPL (-100)   /* the weak stub is still in force */

typedef struct {
    /* inputs, set by app.c before the first stage runs */
    uint32_t window_frames;   /* encoder window, in 10 ms mel frames (1000 = 10 s, 3000 = 30 s) */
    /* Speech length in the window, in mel frames: 1 + the index of the last frame whose mean over
     * the 80 int8 mel bins is > -76 (normalised log-mel > -0.6; digital silence is -127). 0 means
     * "not reported", and the decoder's speech-length cap (D3, WH_ENG_C_STOP_RULES) is
     * then skipped rather than derived from a zero. The front end fills it from the int8 mel
     * window. */
    uint32_t speech_frames;
    uint32_t max_tokens;
    uint32_t boot_flags;      /* the WH_BOOT_* word actually in force                            */
    int      npu;             /* wh_npu_id_t to dispatch to                                      */
    /* Which mel frame the encoder's window ends at, as a free-running frame index on the same
     * clock as wh_mel_frames_ready() and wh_mel_ring.produced. The window is then the `frames`
     * columns [window_end - window_frames, window_end), which is exactly the run wh_mel_window()
     * takes a first index and a length for.
     *
     * 0 means "use wh_mel_frames_ready()", i.e. the latest frames, which is what wh_encoder.c's
     * mel_source() reads:
     *     E.mel = wh_mel_window(wh_mel_frames_ready() - E.F, E.F).
     * A replay run gets 0, because app.c leaves the field zeroed by its memset.
     *
     * It exists for live mode, where the capture side keeps producing frames while the encoder
     * runs. Without it a window is defined by when the encoder happened to ask, so two stages of
     * the same window (the front end's speech gate, the encoder, a re-run after a verify) can each
     * read a different set of columns and the published frame range would describe none of them.
     * Pinning the end index is the whole of the sliding-window mechanism: the mel ring and
     * wh_mel_window() are the same for replay and live runs.
     *
     * A value whose run has already been overwritten, or that straddles the ring wrap, is a
     * wh_mel_window() NULL and therefore WH_ENG_E_AUDIO. It is never stitched and never rounded to
     * the nearest run that does exist. */
    uint64_t window_end;

    /* A [window_frames][80] int8 mel window to encode instead of the ring's [window_end -
     * window_frames, window_end), or NULL. Live mode sets it for a window shorter than the encoder
     * takes, built by wh_mel_window_padded() with the speech first and the silence after it, which
     * the ring cannot hold in that order. Every other run leaves it NULL. */
    const int8_t *mel_override;

    /* outputs, accumulated by the stages */
    uint64_t mel_cycles, stem_cycles, enc_cycles, dec_cycles, head_cycles;
    uint32_t mel_frames, enc_windows, tokens;
    uint32_t *token_ids;      /* WH_TOKENS_ADDR, WH_TOKEN_CAP words                              */
    uint32_t  token_cap;
} wh_stage_ctx;

int wh_stage_frontend(wh_stage_ctx *ctx);
int wh_stage_encoder(wh_stage_ctx *ctx);
int wh_stage_decoder(wh_stage_ctx *ctx);

#endif /* WH_STAGES_H */
