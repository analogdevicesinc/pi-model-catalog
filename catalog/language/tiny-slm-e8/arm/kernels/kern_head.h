/* Copyright © 2026 Analog Devices, Inc. */
/* Candidate selection over the int8 coarse logits the Ethos-U85 output head writes.
 *
 * The output is one int8 value per vocabulary row, 25,353 bytes, which does not stay in the
 * D-cache, so it is read once: e8_head_block_max finds the overall maximum and records the
 * maximum of every E8_HEAD_BLOCK-row block on the way, and every later step visits only the
 * blocks whose maximum can hold a row it wants. Greedy therefore never makes a second full pass.
 *
 * Nothing here touches the model, the NPU or the mailbox, so the whole selection runs on a host
 * through kern_mve_shim.h. The Helium routines have scalar twins with the same result, which
 * tests/test_head_select.py and the boot self-test in head.c both compare them against. */
#ifndef E8_KERN_HEAD_H
#define E8_KERN_HEAD_H

#include <stdint.h>

#define E8_HEAD_BLOCK 128
#define E8_HEAD_BLOCKS(rows) (((rows) + E8_HEAD_BLOCK - 1) / E8_HEAD_BLOCK)
#define E8_HEAD_FLOOR_SLACK 4   /* next floor sits this far below the last accepted one */

/* Maximum of c[0, n), with the maximum of block b left in bmax[b]. n >= 1. */
int e8_head_block_max(const int8_t *c, int n, int8_t *bmax);
int e8_ref_head_block_max(const int8_t *c, int n, int8_t *bmax);

/* Ascending row indices with c[r] >= thr, skipping the blocks that cannot hold one. Returns the
 * count, or cap + 1 as soon as more than cap rows qualify. thr is in [-128, 127]. */
int e8_head_collect(const int8_t *c, int n, const int8_t *bmax, int thr, uint16_t *idx, int cap);
int e8_ref_head_collect(const int8_t *c, int n, const int8_t *bmax, int thr, uint16_t *idx,
                        int cap);

/* The number of rows with c[r] >= thr, visiting only the blocks that can hold one and stopping at
 * the first block boundary where the count has reached `stop`, so a result >= stop means "at
 * least stop". thr is in [-128, 127]. */
int e8_head_count(const int8_t *c, int n, const int8_t *bmax, int thr, int stop);
int e8_ref_head_count(const int8_t *c, int n, const int8_t *bmax, int thr, int stop);

/* Largest value of c[0, n) other than c[skip], or -129 when n == 1. Scalar in both builds: it
 * reads the block maxima and one block, not the whole array. */
int e8_head_second(const int8_t *c, int n, const int8_t *bmax, int skip);

/* Greedy: the rows whose exact logit can beat every other row's, which is every row within
 * `margin` coarse LSB of `cmax`, and the runner-up as well when the maximum stands alone so the
 * caller can report an exact gap. When more than cap - 1 rows share the runner-up value, the
 * maximum is kept with the first cap - 1 of them in row order, so the gap the caller derives can
 * only overstate the exact one. Writes ascending row indices to idx and returns the count, or -1
 * when more than `cap` rows are within the margin or `cap` leaves no room for a runner-up. */
int e8_head_greedy(const int8_t *c, int n, const int8_t *bmax, int cmax, int margin,
                   uint16_t *idx, int cap);

/* Sampling with top-k: the rows whose exact logit can be among the `want` highest, which is every
 * row within `margin` coarse LSB of the want-th largest coarse value, the same argument as greedy
 * with that value in place of the maximum. The value is found by bisection over e8_head_count.
 * Writes the rows to idx in descending coarse order, ties in ascending row order, and returns the
 * count, which is at least `want`, or -1 when more than `cap` rows qualify or want is outside
 * [1, n]. `tmp` is cap uint16 and `hist` 256 uint16 of scratch. */
int e8_head_topk(const int8_t *c, int n, const int8_t *bmax, int cmax, int margin, int want,
                 uint16_t *idx, uint16_t *tmp, int cap, uint16_t *hist);

/* Sampling: the `want` highest rows by coarse value, ties broken by lower row index, except that
 * when more than `want` rows sit within `margin` LSB of `cmax` all of those are taken. Writes the
 * ascending row indices to idx and returns the count, or -1 when no cut-off selects between
 * `want` and `cap` rows. `hist` is 256 uint16 of scratch. `floor_io` carries the previous call's
 * cut-off in, which is a closer first guess than one derived from this token's maximum, and the
 * next guess out. */
int e8_head_topn(const int8_t *c, int n, const int8_t *bmax, int cmax, int margin, int want,
                 uint16_t *idx, int cap, uint16_t *hist, int *floor_io);

#endif
