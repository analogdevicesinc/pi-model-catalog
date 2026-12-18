/* The Cortex-M55 arithmetic between whisper-tiny.en's decoder programs, in float32.
 *
 * Each function is the exporter's host reference operation of the same name, in the same order of
 * operations where the order changes the result:
 *   wh_tk_store8   int16 rows on one grid -> int8 codes with one scale per (row, head):
 *                  m = max |q| over the head's dh codes, code = rint(q * 127 / m), scale = m * s / 127
 *   wh_tk_ln       LayerNorm with gamma and beta, eps 1e-5, two-pass mean and variance
 *   wh_tk_q16      float -> int16 at one scale: rint(x / s), clamped to +-32767 (the quantizer's
 *                  rule; zero points are all 0)
 *   wh_tk_attend   softmax attention of one query over int8 K/V rows, per head
 *   wh_tk_top_k    indices of the K largest int16 values, ties to the lower index
 * rint is round to nearest even, the default FPU mode.
 */
#ifndef WH_TK_H
#define WH_TK_H

#include <stdint.h>

void  wh_tk_store8(const int16_t *x, float s, uint32_t rows, uint32_t d, uint32_t dh,
                   int8_t *codes, float *scales);
void  wh_tk_store8_f32(const float *x, uint32_t d, uint32_t dh, int8_t *codes, float *scales);

void  wh_tk_ln(const float *x, const float *gamma, const float *beta, float *out, uint32_t n);
void  wh_tk_q16(const float *x, float s, int16_t *out, uint32_t n);
void  wh_tk_deq16(const int16_t *x, float s, float *out, uint32_t n);
void  wh_tk_acc16(float *acc, const int16_t *x, float s, uint32_t n);

/* q [heads * dh] float; K, V [rows][heads * dh] int8 with scales [rows][heads]; s [rows] scratch.
 * ctx[h] = sum_t softmax_t((q_h . k_t,h) * ks[t][h]) * vs[t][h] * v_t,h. */
void  wh_tk_attend(const float *q, const int8_t *K, const float *ks, const int8_t *V,
                   const float *vs, uint32_t rows, uint32_t heads, uint32_t dh, float *s,
                   float *ctx);

/* The same over cross-attention V stored transposed, Vt [heads][dh][S8] (S8 >= rows, a multiple of
 * 8, zero padded); s needs heads * S8 floats and then S8 int16. The value weights
 * p[t] * vs[t][h] enter as int16 codes with one scale per head (max |w| / 32767), so each context
 * value is one integer dot product over the positions:
 * ctx[h][j] = ws_h * sum_t rint(w_t / ws_h) * Vt[h][j][t]. */
void  wh_tk_attend_vt(const float *q, const int8_t *K, const float *ks, const int8_t *Vt,
                      const float *vs, uint32_t rows, uint32_t S8, uint32_t heads, uint32_t dh,
                      float *s, float *ctx);

/* out = R x, R [n][n] row-major. */
void  wh_tk_matvec(const float *R, const float *x, float *out, uint32_t n);

/* The k largest of x[0..n), into idx (in no particular order). k <= 256. */
void  wh_tk_top_k(const int16_t *x, uint32_t n, uint32_t k, uint32_t *idx);

/* sum_j codes[j] * x[j] * scale, over n values. */
float wh_tk_dot8(const int8_t *codes, float scale, const float *x, uint32_t n);

#endif
