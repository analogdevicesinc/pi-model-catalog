#ifndef GTCRN_PRE_POST_H
#define GTCRN_PRE_POST_H

#include "stft.h"

/*
 * The Ethos-U program's boundary: one flat input tensor and one flat output
 * tensor, offsets in elements.
 *
 *   IFM = feat[3 x 257] | state[GTCRN_STATE_LEN]
 *         feat = |X| (257), Re X (257), Im X (257) of the current frame
 *   OFM = mask[2 x 257] | state[GTCRN_STATE_LEN]
 *         mask = real (257), imaginary (257) complex ratio mask
 *
 * state is, in order: three encoder and three decoder temporal-conv caches
 * (16 channels x 2d frames x 33 bands, d = 1, 2, 5 and 5, 2, 1), six TRA GRU
 * states (16 each) and two inter-frame GRU states (33 x 16 each). The OFM's
 * state block has the IFM's layout, so carrying the recurrence from one hop
 * to the next is one copy.
 */
#define GTCRN_FEAT_LEN   (3 * GTCRN_BINS)
#define GTCRN_MASK_LEN   (2 * GTCRN_BINS)
#define GTCRN_STATE_LEN  18048
#define GTCRN_IFM_STATE  GTCRN_FEAT_LEN
#define GTCRN_IFM_LEN    (GTCRN_FEAT_LEN + GTCRN_STATE_LEN)   /* 18819 */
#define GTCRN_OFM_STATE  GTCRN_MASK_LEN
#define GTCRN_OFM_LEN    (GTCRN_MASK_LEN + GTCRN_STATE_LEN)   /* 18562 */

typedef struct {
    stft_ctx_t stft;
    float real[GTCRN_BINS];
    float imag[GTCRN_BINS];
} gtcrn_ctx_t;

void gtcrn_pre_init(gtcrn_ctx_t *ctx, float *ifm);
/* STFT one hop and write the feature slice of the IFM. */
void gtcrn_pre_step(gtcrn_ctx_t *ctx, const float *audio_in_hop, float *ifm);
/* Carry the OFM's state block into the next IFM. */
void gtcrn_carry_state(const float *ofm, float *ifm);
/* Apply the OFM's mask to the current frame and inverse-STFT one hop. */
void gtcrn_post_step(gtcrn_ctx_t *ctx, const float *ofm, float *audio_out_hop);

#endif
