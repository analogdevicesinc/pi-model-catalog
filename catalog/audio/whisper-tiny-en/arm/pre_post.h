/* The front-end stage's own diagnostics. Not a frozen interface.
 *
 * wh_stage_frontend() is reached through the weak-symbol seam in wh_stages.h and returns only an
 * int, which is enough to abort a run but not enough to describe one. These five numbers are the
 * ones a bring-up run wants and the stage return cannot carry:
 *
 *   gmax        the log10-domain window max that produced this tensor. Two windows over the same
 *               audio with different strides get different gmax and therefore different int8
 *               bytes; without this published, a mel tensor is ambiguous about its own
 *               normalization.
 *   saturated   int8 rail hits. Expected non-zero on real speech and that is not a bug -- see
 *               wh_mel.h's note on WH_MEL_SCALE_NUM. It is a calibration input, not an error.
 *   twin_diff   worst |dlog10| between the Helium kernel and the double-precision direct-DFT twin
 *               on frame 0. The one number that says Helium is doing the right arithmetic on
 *               Silicon rather than under emulation.
 *   twin cycles Helium against scalar for the identical frame, from DWT. This is the way to
 *               price the Helium win; every speedup figure in this phase is otherwise [PROJ] from
 *               a functional emulator.
 *   golden      bytes differing from the staged WH_T_GOLDEN_MEL, and the worst difference in LSBs.
 *
 * None of them is in a published block: wh_result.h's 64 words are full and wh_engine.h's block has
 * one free word. They are reachable from C, and the failures are loud: a twin disagreement aborts
 * the run with -110 and a golden mismatch with -111, both of which land in R_ERROR.
 */
#ifndef WH_PRE_POST_H
#define WH_PRE_POST_H

#include <stdint.h>

float    wh_frontend_gmax(void);
uint32_t wh_frontend_saturated(void);
float    wh_frontend_twin_diff(void);
uint64_t wh_frontend_twin_cyc_mve(void);
uint64_t wh_frontend_twin_cyc_scalar(void);
uint32_t wh_frontend_golden_diff(void);
uint32_t wh_frontend_golden_worst(void);

#endif /* WH_PRE_POST_H */
