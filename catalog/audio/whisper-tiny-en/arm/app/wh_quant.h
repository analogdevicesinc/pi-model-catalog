/* wh_quant -- the M55 kernels that sit on the seams between NPU graphs: requantisation, LayerNorm,
 * the int4 token-row unpack, the two stem im2col lowerings, and a strided column scatter.
 *
 * Not FROZEN. Owned by the engine (wh_engine.c). Consumed by wh_encoder.c and wh_decoder.c. It
 * compiles unchanged for a host, and a numpy reference can mirror it bit for bit, because every
 * floating-point step below is spelled out, including evaluation order. A numpy twin of this
 * file has to change in step with any change to that contract.
 *
 * Every exported graph is internally consistent and the tensors that cross between them are not:
 * the mel ring is int8 @ 1/127 while enc_stem.0 was calibrated elsewhere; enc_stem.0 emits int16
 * while enc_stem.1 reads int8; stu_xattn_kv reads int16 @ ~0.0145 while the encoder residual is
 * int16 @ 2^-12; LayerNorm runs here, not on the NPU, for enc_qkvo and enc_mlp. A raw byte
 * copy across any of those seams does not fault. It runs the rest of the pipeline on
 * the wrong numbers. So every seam goes through wh_requant() with both grids read from the image's
 * WH_T_GRAPH_IO table, and when the grids happen to be equal it degenerates to a memcpy -- which is
 * also exactly what the arithmetic would have produced, so the fast path is not an approximation.
 *
 * The arithmetic contract (the numpy twin implements exactly this)
 * All "f32" arithmetic is IEEE binary32, round-to-nearest-even, no fused multiply-add. GCC at
 * gnu11 -O2 contracts `a*b + c` into VFMA on the M55 by default (MEASURED on
 * arm-none-eabi-gcc 14.2.1), and Apple clang contracts within a statement by default; either one
 * moves the last bit and breaks equality with numpy. wh_quant.c turns contraction off with a
 * pragma, and the cproject also passes -ffp-contract=off. rint() below is round-half-to-even,
 * which is lrintf() in the default rounding mode, np.rint(), and torch.round() (wh_quant.c spells
 * it as truncate-and-compare, exact over the pre-clamped range, to avoid a libm call per element).
 *
 *   clampT(v)  = min(max(v, T_MIN), T_MAX)     T = the destination dtype (int8 / uint8 / int16)
 *
 *   wh_requant, per element (q = source integer):
 *     x   = f32(q - szp)                          exact: |q - szp| < 2^17
 *     y   = (x * f32(ss)) / f32(ds)               f32 multiply, then f32 divide
 *     out = clampT(rint(y) + dzp)
 *   Fast path, bit-identical by construction: if sdt == ddt and szp == dzp and ss == ds (exact
 *   float equality), it is a memcpy.
 *
 *   wh_layernorm_rows, per row (q[0..d-1] int16, source zero point 0):
 *     S1  = sum q[i]                              int64, exact
 *     S2  = sum q[i]^2                            int64, exact
 *     N   = d*S2 - S1*S1                          int64, exact, >= 0
 *     ss2 = f64(ss) * f64(ss)                     f64 (exact: 24-bit * 24-bit mantissas)
 *     mu  = f32( (f64(S1) * f64(ss)) / f64(d) )           f64 multiply, f64 divide, round to f32
 *     var = f32( (f64(N) * ss2) / (f64(d) * f64(d)) )     f64, round to f32
 *     inv = f32(1) / sqrt32(var + f32(1e-5))              f32 add, f32 sqrt, f32 divide
 *   per element:
 *     x   = f32(q[i]) * f32(ss)
 *     t   = ((x - mu) * inv) * gamma[i]            f32, left to right
 *     y   = t + beta[i]                            f32, not fused with the multiply above
 *     out = clampT(rint(y * rds) + dzp)            rds = f32(1) / f32(ds), once per call
 *   a multiply by the reciprocal, not a divide per element: the divide was 24.45 of the Helium
 *   kernel's 38.91 cycles per element, and the reciprocal build runs at 14.46 (MEASURED).
 *   The result can differ from the divide by a fraction of an LSB before rounding, so this is the
 *   contract and not an optimisation behind it; a host reference has to multiply the same way.
 *   The mean and variance come from exact integer sums, so they do not depend on summation order
 *   (numpy's pairwise sum and a Helium loop would otherwise each give different last bits). The
 *   variance is the biased one (divide by d), which is what nn.LayerNorm uses; eps is 1e-5, which
 *   is Whisper's. Reference: E[(x-mu)^2] == (d*S2 - S1^2) / d^2 in units of ss^2.
 *
 *   wh_unpack_int4_row, per element (v = the signed nibble, -8..7, element i in byte i/2, the
 *   even element in the low nibble):
 *     y   = (f32(v) * f32(rowscale)) / f32(ds)
 *     out = clamp16(rint(y))                      destination zero point is 0 by contract
 *
 * The im2col and column-scatter helpers are pure byte movement and have no arithmetic.
 */
#ifndef WH_QUANT_H
#define WH_QUANT_H

#include <stdint.h>

#include "wh_model.h"   /* wh_dtype_t */

#define WH_Q_OK       0
#define WH_Q_E_ARG  (-1)   /* NULL pointer, zero size, or a range past the source         */
#define WH_Q_E_DTYPE (-2)  /* a dtype this kernel does not implement, never silently skipped  */

/* Quantisation grid of one tensor, as the image records it (wh_graph_io.dtype/scale/zero_point). */
typedef struct {
    uint8_t dtype;      /* wh_dtype_t */
    uint8_t _pad[3];
    float   scale;
    int32_t zp;
} wh_qgrid;

/* Element size of a dtype the kernels move, or 0 if it is not one (int4/fp are not "elements"
 * here: they are unpacked or produced by the dedicated kernels). */
uint32_t wh_q_esz(uint8_t dtype);

/* Non-zero if (dtype, zp) is a destination wh_requant / wh_layernorm_rows can write:
 * int8 / uint8 / int16 with a zero point inside that type's range. */
int wh_q_dst_ok(uint8_t dtype, int32_t zp);

/* dst = clamp(rint((src - szp) * ss / ds) + dzp) over n elements (not bytes). int8, uint8 or int16
 * on either side; memcpy when the two grids are identical. src and dst must not overlap unless
 * they are the same pointer on identical grids (then it is a no-op). Returns WH_Q_OK, or
 * WH_Q_E_DTYPE / WH_Q_E_ARG and leaves dst untouched. */
int wh_requant(const void *src, uint8_t sdt, float ss, int32_t szp,
               void *dst, uint8_t ddt, float ds, int32_t dzp, uint32_t n);

/* rows x d LayerNorm. src is int16 on (ss, zp 0) -- the residual stream -- and dst is `rows*d`
 * elements of `ddt` on (ds, dzp). gamma/beta are d fp32 values each. Returns WH_Q_OK or an error
 * (dst untouched). src and dst must not overlap. */
int wh_layernorm_rows(const int16_t *src, float ss, const float *gamma, const float *beta,
                      uint32_t rows, uint32_t d, void *dst, uint8_t ddt, float ds, int32_t dzp);

/* One int4 row: n signed nibbles (low nibble = even element, two's complement -8..7) times
 * `rowscale`, onto the int16 grid (ds, zp 0). `packed` holds (n+1)/2 bytes. */
void wh_unpack_int4_row(const uint8_t *packed, float rowscale, uint32_t n, int16_t *dst, float ds);

/* The scalar twins. Always compiled, whatever the target: they are the reference the Helium paths
 * are checked against (both run over the same bytes must give 0 differing elements), and they
 * are what a numpy reference mirrors. The public kernels above call these directly on a
 * build without Helium, so on the host they are the kernels. */
int wh_requant_scalar(const void *src, uint8_t sdt, float ss, int32_t szp,
                      void *dst, uint8_t ddt, float ds, int32_t dzp, uint32_t n);
int wh_layernorm_rows_scalar(const int16_t *src, float ss, const float *gamma, const float *beta,
                             uint32_t rows, uint32_t d, void *dst, uint8_t ddt, float ds,
                             int32_t dzp);
void wh_unpack_int4_row_scalar(const uint8_t *packed, float rowscale, uint32_t n, int16_t *dst,
                               float ds);

/* im2col3 (wh_graphs.im2col3): the k=3, stride-1, pad-1 lowering of m[T][C] int8. Writes rows
 * [r0, r0+nr) of the [T][3C] result into dst: row t = [m[t-1], m[t], m[t+1]], with the rows
 * outside [0, T) filled with `pad` (the consuming graph's input zero point). Tiles do not pad at
 * their own edges -- only the window's first and last rows see padding. */
int wh_im2col3_rows(const int8_t *m, uint32_t T, uint32_t C, uint32_t r0, uint32_t nr,
                    int8_t pad, int8_t *dst);

/* im2col3s2 (wh_graphs.im2col3s2): the k=3, stride-2, pad-1 lowering of h[T][C] int8, T even.
 * Writes rows [r0, r0+nr) of the [T/2][3C] result: row r = [h[2r-1], h[2r], h[2r+1]], with
 * h[-1] = `pad`. (h[2r+1] is always inside the window because T is even.) */
int wh_im2col3s2_rows(const int8_t *h, uint32_t T, uint32_t C, uint32_t r0, uint32_t nr,
                      int8_t pad, int8_t *dst);

/* The strided scatter every transposed K cache needs. dst is [rows][dst_cols] cells and src is
 * [rows][src_cols] cells, each cell `cell` bytes; copies src row i into dst row i at columns
 * [col0, col0+src_cols). With rows == 1 it is a plain contiguous copy at an offset, which is how
 * a V tile ([Sp][dh], cell = dh) is written. */
int wh_put_cols(uint8_t *dst, uint32_t rows, uint32_t dst_cols, uint32_t col0,
                const uint8_t *src, uint32_t src_cols, uint32_t cell);

#endif /* WH_QUANT_H */
