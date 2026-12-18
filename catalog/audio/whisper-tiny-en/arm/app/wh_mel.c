/* The whisper log-mel front end, Cortex-M55 with Helium.
 *
 * Implements the frozen app/wh_audio.h entry points wh_mel_frame(), wh_mel_frame_scalar(),
 * wh_mel_frames_ready(), wh_mel_window(), wh_mel_frames(), wh_mel_cycles(), plus the non-frozen
 * app/wh_mel.h additions the two-pass clamp forces to exist.
 *
 * 1. The chain, and why each step is the step it is
 *   int16 -> float/32768           arm_q15_to_float. whisper/audio.py load_audio divides by
 *                                  32768.0 exactly; q15->f32 is that division and nothing else.
 *   periodic Hann(400)             0.5 - 0.5*cos(2*pi*n/400), not the symmetric hann(400) that
 *                                  numpy's np.hanning gives: torch.hann_window defaults to
 *                                  periodic=True and whisper takes the default.
 *   400-point DFT                  Bluestein chirp-z over arm_cfft_f32(1024). 400 = 2^4 * 5^2 is
 *                                  not a power of two and CMSIS-DSP has no mixed-radix f32 path.
 *                                  Zero-padding to 512 is the obvious shortcut and it is wrong by
 *                                  up to 1.31 in normalized log-mel (65% of full scale), because
 *                                  whisper's lowest mel triangles are ~37 Hz wide against a 40 Hz
 *                                  bin grid and a 31.25 Hz grid un-aliases them into different
 *                                  numbers. MEASURED over 8 files from 4 corpora.
 *   |X|^2                          arm_cmplx_mag_squared_f32 over bins 1..199 only. The mel matrix
 *                                  never touches bin 0 or bin 200 (Nyquist), so they are left at
 *                                  the zero written once at init.
 *   80x201 slaney mel              banded CSR, 391 MAC, rather than a dense
 *                                  [80,201]x[201,1] = 16,080 MAC matmul for a bit-identical
 *                                  answer. See section 3.
 *   log10                          arm_vlog_f32 (natural) * log10(e).
 *   clamp to (globalmax - 8)       pass 2, and not causal (section 2). The one place the
 *                                  streaming structure and whisper's definition fight.
 *   (x + 4) / 4, int8              fused into pass 2's single MVE sweep.
 *
 * The post-chirp twiddle X[k] = c[k] * e^{-i*pi*k^2/400} is skipped. |e^{i.}| == 1 and only |X|^2
 * is ever consumed, so the multiply cannot change the result and dropping it removes a 201-point
 * complex multiply per frame. It is not an approximation, and the fidelity numbers below were
 * taken with it in place.
 *
 * 2. The global-max clamp is a two-pass dependency
 *
 * whisper: log_spec = maximum(log_spec, log_spec.max() - 8.0), where .max() is over all 80 x N
 * values of the window. Frame 0's output is therefore not defined until frame N-1 exists. There is
 * no causal reformulation of that, and anything claiming one has changed the model's input.
 *
 * Pass 1 (wh_mel_frame, per 10 ms hop): everything up to and including log10, written to a float32
 * shadow ring, then a provisional int8 column using the running max, so the int8 ring is never
 * uninitialised and WH_MEL_CLAMP_RUNNING is complete in one pass.
 *
 * Pass 2 (wh_mel_finalize_window, per window): reduce the shadow ring over [first, first+frames)
 * to the true max, then one fused MVE sweep writes the int8 ring: max(x, gmax-8), +4, /4, *127,
 * round-to-nearest-even, saturate. It marks the run final.
 *
 * Under WH_MEL_CLAMP_WINDOW, wh_mel_window() returns NULL for a run that has not been finalized.
 * Failing closed is the point: a provisional window is a plausible tensor that decodes to
 * plausible tokens, and nothing downstream could tell it apart from a correct one.
 *
 * Pass 2 costs 240,000 float32 reads and one fused clamp, affine and convert per element for a
 * 30 s window. Overlapping windows re-run pass 2 alone, because pass 1 is a continuous 100 Hz
 * process that is not synchronised to windows at all, which is what makes a sliding window with a
 * 1 to 2 s stride free on the M55.
 *
 * Sliding windows give the same audio frame a different gmax in different windows. That is not a
 * defect: it is exactly what stock whisper does when it chunks a long file, so it is in
 * distribution. wh_mel_last_gmax() publishes the number so a tensor is never ambiguous about which
 * normalization produced it.
 *
 * 3. The filterbank: 391 MAC, padded to 524 so the inner loop is unpredicated
 * wh_mel_tab.h is whisper's own assets/mel_filters.npz["mel_80"] in banded CSR: 391 nonzeros,
 * density 2.43%, every row's nonzeros contiguous, 0 empty rows, highest bin touched 199.
 *
 * At init each row is padded with explicit zero weights up to a multiple of 4 (391 -> 524 MAC), so
 * the MVE inner loop is a straight unpredicated 4-lane vfmaq with no vctp32q and no tail. 133 extra
 * multiplies by 0.0f is a better trade than 80 tail-predication setups, and it makes the scalar
 * twin's summation order trivially reproducible: the fallback keeps four separate accumulators and
 * reduces them left-to-right, which is bit-for-bit what vecAddAcrossF32Mve() does.
 *
 * Padding reads up to P[202]; WH_MEL_P_LEN is 208 and P[200..207] is zeroed once at init and
 * never written again, so the padded lanes contribute exactly 0.0f. That is why the power buffer
 * is 208 floats and not 201.
 *
 * 4. Why there is a scalar twin, and why it is not the same algorithm
 *
 * wh_mel_frame_scalar() is not the same code without MVE. It is a direct 400-point DFT in double
 * precision, driven off a 400-entry cos/sin table indexed by (k*n) mod 400, with the mel
 * projection and the log also in double. A twin that shared the Bluestein structure would share
 * its bugs: a wrong chirp sign, a wrong kernel symmetry or an off-by-one in the bin range would
 * agree perfectly with itself. This one agrees only if both are right.
 *
 * It costs 400*201 complex MAC (~10 ms per frame [PROJ]) and is meant for a handful of frames at
 * bring-up, never for the pipeline. wh_mel_twin_compare() runs both over the same PCM bytes
 * without advancing the ring and reports the disagreement in the log10 domain rather than the
 * int8 domain, where anything below half an LSB is invisible and the point is to catch a fast
 * kernel that is subtly wrong.
 *
 * 5. The ring slides, and the mirror is what makes a window contiguous
 *
 * wh_mel.h 4 has the shape. In this file it is four things and no more: S.mirror rows appended to
 * the int8 ring, mirror_rows() called by both writers of a column, run_locate_rows() measuring a
 * run against the buffer it is actually locating it in, and pass 2 reducing a wrapped run as its
 * two segments in the shadow. With S.mirror == 0 every one of them collapses to the plain
 * unmirrored ring, which is what the replay path runs on.
 */
#include <math.h>
#include <string.h>

#include "arm_math.h"
#if defined(ARM_MATH_MVEF)
#include "arm_helium_utils.h"
#endif

#include "wh_mel.h"
#include "wh_mel_tab.h"
#include "wh_audio_int.h"
#include "../platform/wh_mem.h"
#include "../platform/wh_time.h"

#define NFFT   ((int)WH_N_FFT)         /* 400  */
#define NBIN   ((int)WH_N_FREQ)        /* 201  */
#define MBL    ((int)WH_BLUESTEIN_M)   /* 1024 */
#define NMEL   ((int)WH_N_MELS)        /* 80   */

/* log10(e), the constant that turns arm_vlog_f32's natural log into whisper's log10.
 * float32 nearest to 0.43429448190325176. */
#define WH_LOG10E 0.4342944819032518f

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/* State. Everything except the two rings lives in the DTCM bank: it is touched twice per 10 ms
 * hop, DTCM is 0-wait and is not cached, so the front end never meets the NPU coherency problem
 * that can cost a pipeline on this part 100x of its SRAM bandwidth. */
typedef struct {
    arm_cfft_instance_f32 cfft;

    float   *hc;        /* [2*400] hann[n] * exp(-i*pi*n^2/400), interleaved complex          */
    float   *Bf;        /* [2*1024] FFT of the Bluestein kernel                               */
    float   *wrk;       /* [2*1024] per-frame complex scratch                                 */
    float   *xf;        /* [400]   int16 -> float                                             */
    int16_t *x16;       /* [400]   the frame gathered out of the PCM ring                     */
    float   *P;         /* [208]   power spectrum, 201 real bins + 7 zero pad (section 3)     */
    float   *mel;       /* [80]                                                               */
    float   *lg;        /* [80]    log10(mel), the pass-1 output                              */

    float    *wpad;     /* [524]   zero-padded CSR weights, 4-lane aligned per row            */
    uint16_t *wstart;   /* [80]    first bin of each row (== wh_mel_start)                    */
    uint16_t *wvec;     /* [80]    4-lane blocks in each row = ceil(len/4)                    */

    double  *cs;        /* [400] cos(2*pi*i/400)  -- the scalar twin's DFT table              */
    double  *sn;        /* [400] -sin(2*pi*i/400)                                             */
    float   *lg_twin;   /* [80]  the scalar twin's most recent log10 column                   */

    float      *shadow; /* [ring.frames][80] float32 log10(mel). Survives pass 1. NOT mirrored. */
    int32_t    *energy; /* [ring.frames] sum of the 80 int8 bins of each column, as written     */
    wh_mel_ring ring;   /* the frozen int8 ring; ring.frames is R, the MODULUS, mirror excluded */
    uint32_t    mirror; /* M: extra rows after the ring that repeat rows 0 .. M-1 (wh_mel.h 4)  */

    uint64_t final_first;   /* the finalized run, [final_first, final_end)                      */
    uint64_t final_end;
    float    last_gmax;
    uint32_t saturated;
    uint32_t windows;
    uint64_t norm_cycles;
    uint64_t mel_cycles;
    int      up;
} wh_mel_state;

static wh_mel_state S;

/* Small vector primitives. CMSIS-DSP ships arm_fill_f32 and arm_scale_f32, but neither is among
 * the twelve CMSIS-DSP files arm/CMakeLists.txt compiles (only the ones this kernel actually
 * needs) and both are four lines. Compiling two more translation units to avoid eight lines of
 * intrinsics is the wrong trade.                                                                */
static void wh_fill_f32(float *d, float v, uint32_t n)
{
#if defined(ARM_MATH_MVEF)
    float32x4_t vv = vdupq_n_f32(v);
    uint32_t i = 0;
    for (; i + 4u <= n; i += 4u) vst1q_f32(d + i, vv);
    for (; i < n; i++) d[i] = v;
#else
    for (uint32_t i = 0; i < n; i++) d[i] = v;
#endif
}

static void wh_scale_f32(float *d, const float *s, float k, uint32_t n)
{
#if defined(ARM_MATH_MVEF)
    float32x4_t kk = vdupq_n_f32(k);
    uint32_t i = 0;
    for (; i + 4u <= n; i += 4u) vst1q_f32(d + i, vmulq_f32(vld1q_f32(s + i), kk));
    for (; i < n; i++) d[i] = s[i] * k;
#else
    for (uint32_t i = 0; i < n; i++) d[i] = s[i] * k;
#endif
}

/* The banded MEL projection -- the front end's own hot inner loop.
 *
 * 80 dot products of padded length 4, 8, 12 or 16 against a contiguous slice of the power
 * spectrum. The MVE body is one vldrw.32 pair + one vfma.f32 per 4 taps and one horizontal add
 * per mel channel; there is no predication because the weights were zero-padded at init.
 *
 * The scalar fallback is not "the same loop without intrinsics" -- it keeps four independent
 * accumulators and reduces them (((a0+a1)+a2)+a3), which is exactly vecAddAcrossF32Mve()'s order,
 * so the host build of this file and the device build agree on the summation tree. They still
 * differ in the CMSIS kernels above (arm_cfft_f32 has a genuinely different MVE implementation),
 * which is why the MVE path is validated under qemu against the same float64 reference rather than
 * assumed equal to the host build.                                                              */
static void mel_project(const float *P, float *melout)
{
    const float *w = S.wpad;
    for (int m = 0; m < NMEL; m++) {
        const float *p = P + S.wstart[m];
        uint32_t nv = S.wvec[m];
        float a;
#if defined(ARM_MATH_MVEF)
        float32x4_t acc = vdupq_n_f32(0.0f);
        do {
            acc = vfmaq_f32(acc, vld1q_f32(w), vld1q_f32(p));   /* acc += w[0..3] * p[0..3] */
            w += 4; p += 4;
        } while (--nv);
        a = vecAddAcrossF32Mve(acc);
#else
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        do {
            a0 = fmaf(w[0], p[0], a0);
            a1 = fmaf(w[1], p[1], a1);
            a2 = fmaf(w[2], p[2], a2);
            a3 = fmaf(w[3], p[3], a3);
            w += 4; p += 4;
        } while (--nv);
        a = ((a0 + a1) + a2) + a3;
#endif
        /* whisper: torch.clamp(mel_spec, min=1e-10) before log10. Applied here rather than as a
         * separate pass so the value never leaves the register file between the two. */
        melout[m] = (a < WH_MEL_POWER_FLOOR) ? WH_MEL_POWER_FLOOR : a;
    }
}

/* Pass 2 -- max-reduce and the fused clamp/affine/quantize sweep.                               */
static float run_max(const float *x, uint32_t n)
{
#if defined(ARM_MATH_MVEF)
    float32x4_t m = vdupq_n_f32(-INFINITY);
    uint32_t i = 0;
    for (; i + 4u <= n; i += 4u) m = vmaxnmq_f32(m, vld1q_f32(x + i));
    float r = vmaxnmvq_f32(-INFINITY, m);
    for (; i < n; i++) if (x[i] > r) r = x[i];
    return r;
#else
    float r = -INFINITY;
    for (uint32_t i = 0; i < n; i++) if (x[i] > r) r = x[i];
    return r;
#endif
}

/* q = saturate_int8(rint_even( ((max(x, lo) + 4) / 4) * 127 ))
 *   = saturate_int8(rint_even( max(x, lo) * 31.75 + 127 ))
 *
 * Rounding is round-to-nearest, ties-to-even, on both paths: vcvtnq_s32_f32 is defined that way
 * and rintf() inherits it from the default FP rounding mode. torch.round / the ExecuTorch
 * quantizer round the same way, so the device and the calibration agree.
 *
 * Saturation is counted, not absorbed. wh_audio.h fixes the encoder's input quantizer at
 * scale 1/127, zero-point 0, i.e. the representable normalized range is exactly [-1, +1]. But
 * whisper's normalized output spans [(gmax-4)/4, (gmax+4)/4], which is [-1, +1] only when gmax is
 * exactly 0.
 *
 * MEASURED (126.3 s over 15 files of real speech, host build):
 * gmax is above zero on 15/15 files, range 0.852 .. 1.901, so it is the top rail that clips --
 * 16,512 of 1,010,320 int8 elements = 1.634 % at +127, and exactly 0 at -127. The bottom rail is
 * unreachable while gmax >= 0, because the clamp floors the log at gmax-8 and the smallest
 * normalized value is therefore exactly (gmax-4)/4 >= -1.
 *
 * Do not "fix" it by rescaling here: the encoder was calibrated against that exact quantizer, so
 * the scale and the calibration have to move together or not at all. See wh_mel.h. */
static uint32_t quantize_run(const float *x, int8_t *q, uint32_t n, float lo)
{
    const float kscale = 127.0f / WH_MEL_AFFINE_DIV;                   /* 31.75 */
    const float kbias  = WH_MEL_AFFINE_OFFSET * 127.0f / WH_MEL_AFFINE_DIV; /* 127.0 */
    uint32_t sat = 0;
#if defined(ARM_MATH_MVEF)
    float32x4_t vlo = vdupq_n_f32(lo);
    float32x4_t vsc = vdupq_n_f32(kscale);
    float32x4_t vbi = vdupq_n_f32(kbias);
    float32x4_t vhi = vdupq_n_f32(127.0f);
    float32x4_t vln = vdupq_n_f32(-127.0f);
    /* Rail hits are counted with a predicated vector increment, reduced once at the end. The
     * obvious __builtin_popcount(vcmpneq_f32(...)) >> 2 compiles to `bl __popcountsi2` inside the
     * loop -- Armv8.1-M has no population-count instruction, so gcc emits a libgcc call, 60,000 of
     * them per 30 s window. Verified by disassembly, which is the only way to find it. */
    int32x4_t vsat = vdupq_n_s32(0);
    uint32_t i = 0;
    for (; i + 4u <= n; i += 4u) {
        float32x4_t t = vmaxnmq_f32(vld1q_f32(x + i), vlo);
        float32x4_t f = vfmaq_f32(vbi, t, vsc);
        float32x4_t c = vminnmq_f32(vmaxnmq_f32(f, vln), vhi);
        vsat = vaddq_m_n_s32(vsat, vsat, 1, vcmpneq_f32(c, f));
        vstrbq_s32(q + i, vcvtnq_s32_f32(c));
    }
    sat += (uint32_t)vaddvq_s32(vsat);
    for (; i < n; i++) {
        float t = x[i] > lo ? x[i] : lo;
        float f = t * kscale + kbias;
        if (f >  127.0f) { f =  127.0f; sat++; }
        if (f < -127.0f) { f = -127.0f; sat++; }
        q[i] = (int8_t)rintf(f);
    }
#else
    for (uint32_t i = 0; i < n; i++) {
        float t = x[i] > lo ? x[i] : lo;
        float f = fmaf(t, kscale, kbias);
        if (f >  127.0f) { f =  127.0f; sat++; }
        if (f < -127.0f) { f = -127.0f; sat++; }
        q[i] = (int8_t)rintf(f);
    }
#endif
    return sat;
}

/* The mirror and the per-frame gate value (wh_mel.h 4).
 *
 * Row j of the int8 ring is repeated at row R + j for every j below M, so a run that starts near
 * the end of the ring is still one contiguous block. Both writers of a column go through
 * mirror_rows(); nothing else may write S.ring.buf, or the two copies drift and the copy a reader
 * gets depends on where its run happened to start.
 *
 * energy_rows() re-derives the gate value for the rows it is given from the bytes that are now in
 * the ring. It reads the primary rows only: the mirror is a copy, and a sum of a copy is the same
 * sum.                                                                                           */
static int32_t column_sum(const int8_t *q)
{
    int32_t s = 0;
    for (int b = 0; b < NMEL; b++) s += q[b];
    return s;
}

static void mirror_rows(uint32_t row0, uint32_t n)
{
    if (!S.mirror || row0 >= S.mirror) return;
    uint32_t m = S.mirror - row0;
    if (m > n) m = n;
    memcpy(S.ring.buf + (size_t)(S.ring.frames + row0) * NMEL,
           S.ring.buf + (size_t)row0 * NMEL, (size_t)m * NMEL);
}

static void energy_rows(uint32_t row0, uint32_t n)
{
    for (uint32_t j = 0; j < n; j++)
        S.energy[row0 + j] = column_sum(S.ring.buf + (size_t)(row0 + j) * NMEL);
}

/* Init                                                                                          */
static void *dtcm(size_t bytes)
{
    return wh_mem_alloc_aligned(WH_BANK_DTCM, bytes, WH_MEM_ALIGN);
}

int wh_mel_init(int bank, uint32_t frames, uint8_t clamp_policy)
{
    return wh_mel_init_ring(bank, frames, 0, clamp_policy);
}

int wh_mel_init_ring(int bank, uint32_t ring_frames, uint32_t mirror_frames, uint8_t clamp_policy)
{
    if ((unsigned)bank >= WH_BANK_COUNT)      return WH_AUDIO_E_ARG;
    if (clamp_policy > WH_MEL_CLAMP_RUNNING)  return WH_AUDIO_E_ARG;
    if (ring_frames == 0) ring_frames = WH_MEL_RING_FRAMES;
    if (mirror_frames > ring_frames)          return WH_AUDIO_E_ARG;

    memset(&S, 0, sizeof S);

    if (arm_cfft_init_1024_f32(&S.cfft) != ARM_MATH_SUCCESS) return WH_AUDIO_E_TABLES;

    S.hc      = (float   *)dtcm(2u * NFFT * sizeof(float));
    S.Bf      = (float   *)dtcm(2u * MBL  * sizeof(float));
    S.wrk     = (float   *)dtcm(2u * MBL  * sizeof(float));
    S.xf      = (float   *)dtcm((size_t)NFFT * sizeof(float));
    S.x16     = (int16_t *)dtcm((size_t)NFFT * sizeof(int16_t));
    S.P       = (float   *)dtcm(WH_MEL_P_LEN * sizeof(float));
    S.mel     = (float   *)dtcm((size_t)NMEL * sizeof(float));
    S.lg      = (float   *)dtcm((size_t)NMEL * sizeof(float));
    S.lg_twin = (float   *)dtcm((size_t)NMEL * sizeof(float));
    S.wstart  = (uint16_t*)dtcm((size_t)NMEL * sizeof(uint16_t));
    S.wvec    = (uint16_t*)dtcm((size_t)NMEL * sizeof(uint16_t));
    S.cs      = (double  *)dtcm((size_t)NFFT * sizeof(double));
    S.sn      = (double  *)dtcm((size_t)NFFT * sizeof(double));

    /* Padded CSR: sum over rows of ceil(len/4)*4. 391 -> 524 for this table; computed rather than
     * hard-coded so a regenerated wh_mel_tab.h cannot silently overflow the allocation. */
    uint32_t padded = 0;
    for (int m = 0; m < NMEL; m++) padded += ((wh_mel_len[m] + 3u) & ~3u);
    S.wpad = (float *)dtcm(padded * sizeof(float));

    if (!S.hc || !S.Bf || !S.wrk || !S.xf || !S.x16 || !S.P || !S.mel || !S.lg || !S.lg_twin ||
        !S.wstart || !S.wvec || !S.cs || !S.sn || !S.wpad)
        return WH_AUDIO_E_MEM;

    /* The two rings LIVE in different banks, and the split is deliberate.
     *
     * int8 ring  -> `bank`, the caller's choice. The NPU reads it directly as the
     *               encoder's IFM, so it has to be somewhere the U85 can address.
     * The fp32 shadow goes in DTCM without exception. Nothing but this core reads it: it exists
     *               so pass 2 can re-normalise a finished window against its own global max
     *               (section 2), which is pure M55 work. It is also the bigger of the two by 4x,
     *               320,320 B against the ring's 80,080 at 1,001 frames, and in the same bank
     *               as the int8 ring it would put the decode-phase SRAM1 budget
     *               138,624 B over the
     *               2,097,152 B bank (MEASURED on the D2 image). DTCM has 786,432 B with about
     *               32 KB of mel tables in it, so the shadow fits with room to spare, stops
     *               competing with
     *               the decoder's resident weights, and pass 2 gets faster because DTCM is
     *               zero-wait.
     *
     * A DTCM that cannot hold it is a hard failure (WH_AUDIO_E_MEM -> WH_FAIL_AUDIO), never a
     * quiet fallback into `bank`: falling back would silently recreate the over-budget layout
     * this split exists to remove. The two allocations are checked separately so the code names
     * which bank ran out.
     *
     * The mirror is why the two row counts differ. The int8 ring is ring_frames + mirror_frames
     * rows (wh_mel.h 4); the shadow and the gate values are ring_frames rows, because the shadow
     * at 4x the int8 ring would not fit DTCM twice over. app.c passes no mirror, so for the
     * shipped replay image the two counts are the same 1,001.
     *
     * `frames` is the one name both sizes are spelled in, so each allocation below reads as a
     * function of the single row count app.c's wh_audio_init() call passes, and the memory
     * budget can be worked out from that literal alone. It carries the
     * full int8 row count here and drops to the ring proper before the shadow. */
    uint32_t frames = ring_frames + mirror_frames;
    S.ring.buf = (int8_t *)wh_mem_alloc_aligned((wh_bank_t)bank,
                                                (size_t)frames * NMEL, WH_MEM_ALIGN);
    if (!S.ring.buf) return WH_AUDIO_E_MEM;
    frames = ring_frames;
    S.shadow   = (float *)dtcm((size_t)frames * NMEL * sizeof(float));
    if (!S.shadow) return WH_AUDIO_E_MEM;
    S.energy   = (int32_t *)dtcm((size_t)frames * sizeof(int32_t));
    if (!S.energy) return WH_AUDIO_E_MEM;
    S.mirror            = mirror_frames;
    S.ring.frames       = ring_frames;
    S.ring.produced     = 0;
    S.ring.clamp_policy = clamp_policy;
    S.ring.running_max  = -INFINITY;

    /* --- hann * chirp, one-time, in double ---
     * n*n overflows int32 at n=46341 but not at 400; the modulo by 2N keeps the argument of
     * cos/sin small, which is what makes the double-precision table exact to the last bit of the
     * float32 it is rounded into. */
    for (int n = 0; n < NFFT; n++) {
        double w  = 0.5 - 0.5 * cos(2.0 * M_PI * (double)n / (double)NFFT);
        double ph = -M_PI * (double)(((long)n * (long)n) % (2L * NFFT)) / (double)NFFT;
        S.hc[2 * n]     = (float)(w * cos(ph));
        S.hc[2 * n + 1] = (float)(w * sin(ph));
    }

    /* --- Bluestein kernel b[m] = exp(+i*pi*m^2/400), symmetric about M, then FFT it --- */
    wh_fill_f32(S.Bf, 0.0f, 2u * MBL);
    for (int n = 0; n < NFFT; n++) {
        double ph = M_PI * (double)(((long)n * (long)n) % (2L * NFFT)) / (double)NFFT;
        float  c  = (float)cos(ph), s = (float)sin(ph);
        S.Bf[2 * n] = c; S.Bf[2 * n + 1] = s;
        /* b[-n] == b[n]: the cyclic convolution needs the negative lags too, and M >= 600 keeps
         * the two halves from overlapping, which is the whole reason M is 1024 and not 512. */
        if (n) { S.Bf[2 * (MBL - n)] = c; S.Bf[2 * (MBL - n) + 1] = s; }
    }
    arm_cfft_f32(&S.cfft, S.Bf, 0, 1);

    /* --- power buffer: bin 0, bin 200 and the 7 pad lanes are written once and never again --- */
    wh_fill_f32(S.P, 0.0f, WH_MEL_P_LEN);

    /* --- padded CSR --- */
    {
        const float *src = wh_mel_w;
        float *dst = S.wpad;
        for (int m = 0; m < NMEL; m++) {
            uint32_t len = wh_mel_len[m];
            uint32_t pad = (len + 3u) & ~3u;
            S.wstart[m] = wh_mel_start[m];
            S.wvec[m]   = (uint16_t)(pad >> 2);
            for (uint32_t j = 0; j < len; j++) dst[j] = src[j];
            for (uint32_t j = len; j < pad; j++) dst[j] = 0.0f;
            src += len; dst += pad;
        }
    }

    /* --- scalar twin's DFT table: 400 distinct angles, indexed by (k*n) mod 400 --- */
    for (int i = 0; i < NFFT; i++) {
        S.cs[i] =  cos(2.0 * M_PI * (double)i / (double)NFFT);
        S.sn[i] = -sin(2.0 * M_PI * (double)i / (double)NFFT);
    }

    S.final_first = 0;
    S.final_end   = 0;
    S.last_gmax   = -INFINITY;
    S.up = 1;
    return WH_AUDIO_OK;
}

const wh_mel_ring *wh_mel_ring_get(void) { return &S.ring; }

/* Pass 1 -- one 10 ms hop.                                                                      */
static void mel_kernel(void)
{
    /* int16 -> float, divide by 32768 -- whisper/audio.py load_audio, exactly. */
    arm_q15_to_float(S.x16, S.xf, NFFT);

    /* window and pre-chirp in one complex-by-real multiply: hc already carries hann*chirp. */
    arm_cmplx_mult_real_f32(S.hc, S.xf, S.wrk, NFFT);
    wh_fill_f32(S.wrk + 2 * NFFT, 0.0f, (uint32_t)(2 * (MBL - NFFT)));

    arm_cfft_f32(&S.cfft, S.wrk, 0, 1);                       /* forward 1024              */
    arm_cmplx_mult_cmplx_f32(S.wrk, S.Bf, S.wrk, MBL);        /* cyclic convolution        */
    arm_cfft_f32(&S.cfft, S.wrk, 1, 1);                       /* inverse 1024, incl. 1/M   */

    /* Post-chirp skipped: |chirp| == 1 and only |X|^2 is consumed. Bins 1..199 only -- bin 0 and
     * bin 200 are untouched by every mel row and stay at the zero written at init. */
    arm_cmplx_mag_squared_f32(S.wrk + 2, S.P + 1, 199);

    mel_project(S.P, S.mel);

    arm_vlog_f32(S.mel, S.lg, NMEL);                          /* natural log               */
    wh_scale_f32(S.lg, S.lg, WH_LOG10E, NMEL);                /* -> log10                  */
}

int wh_mel_frame(int8_t *out, uint64_t *cycles)
{
    if (cycles) *cycles = 0;
    if (!S.up) return WH_AUDIO_E_ARG;
    if (!wh_audio_peek(S.x16, 0, WH_N_FFT)) return WH_AUDIO_E_UNDERRUN;

    uint64_t t0 = wh_time_now();

    mel_kernel();

    uint32_t idx = (uint32_t)(S.ring.produced % S.ring.frames);
    float   *sh  = S.shadow + (size_t)idx * NMEL;
    int8_t  *q   = S.ring.buf + (size_t)idx * NMEL;

    memcpy(sh, S.lg, (size_t)NMEL * sizeof(float));

    /* Running max, then the provisional column. Under WH_MEL_CLAMP_RUNNING this is the final
     * value and nothing else ever writes it; under WH_MEL_CLAMP_WINDOW it exists so the ring
     * never holds uninitialised bytes, and wh_mel_window() withholds the run until pass 2. */
    float fmax = run_max(S.lg, NMEL);
    if (fmax > S.ring.running_max) S.ring.running_max = fmax;
    S.saturated += quantize_run(S.lg, q, NMEL, S.ring.running_max - WH_MEL_CLAMP_DECADES);

    /* The mirror copy and the gate value, both derived from the column that was just written.
     * Both are no-ops for a reader that never asks: 80 B of memcpy for the first M rows of a lap,
     * and 80 integer adds, against the ~53,000 retired instructions the kernel above cost. */
    mirror_rows(idx, 1u);
    S.energy[idx] = column_sum(q);

    if (out) memcpy(out, q, NMEL);

    S.ring.produced++;
    wh_audio_consume(WH_HOP);      /* hop, not n_fft: whisper's frames overlap by 240 samples */

    uint64_t dt = wh_time_now() - t0;
    S.mel_cycles += dt;
    if (cycles) *cycles = dt;
    return WH_AUDIO_OK;
}

/* Pass 2                                                                                        */
/* `rows` is how far past `idx` the buffer being located actually extends: S.ring.frames + S.mirror
 * for the int8 ring, S.ring.frames for the fp32 shadow, which has no mirror. Everything above that
 * last test is the ring's own arithmetic and is the same for both. With no mirror the two are the
 * same number and this is the plain wrap refusal. */
static int run_locate_rows(uint64_t first, uint32_t frames, uint32_t rows, uint32_t *idx_out)
{
    if (frames == 0 || frames > S.ring.frames)          return WH_AUDIO_E_ARG;
    if (first + frames > S.ring.produced)               return WH_AUDIO_E_UNDERRUN;
    if (S.ring.produced - first > S.ring.frames)        return WH_AUDIO_E_ARG;  /* overwritten */
    uint32_t idx = (uint32_t)(first % S.ring.frames);
    if (idx + frames > rows)                            return WH_AUDIO_E_ARG;  /* wraps       */
    *idx_out = idx;
    return WH_AUDIO_OK;
}

static int run_locate(uint64_t first, uint32_t frames, uint32_t *idx_out)
{
    return run_locate_rows(first, frames, S.ring.frames + S.mirror, idx_out);
}

int wh_mel_finalize_window(uint64_t first, uint32_t frames, float *gmax_out, uint32_t *sat_out)
{
    if (!S.up) return WH_AUDIO_E_ARG;
    uint32_t idx;
    int rc = run_locate(first, frames, &idx);
    if (rc != WH_AUDIO_OK) return rc;

    uint64_t t0 = wh_time_now();

    /* The run is contiguous in the int8 ring, which carries the mirror, and is at most two
     * segments in the fp32 shadow, which does not (wh_mel.h 4). `n1` columns start at `idx`; the
     * `n2` that ran past the end of the ring are shadow rows 0 .. n2-1 and int8 rows 0 .. n2-1,
     * whose mirror copies at R .. R+n2-1 are what makes the int8 run contiguous. n2 is 0 whenever
     * the run does not wrap, which is every run there is when there is no mirror. */
    uint32_t n1 = S.ring.frames - idx;
    if (n1 > frames) n1 = frames;
    uint32_t n2 = frames - n1;

    const float *sh = S.shadow + (size_t)idx * NMEL;
    int8_t      *q  = S.ring.buf + (size_t)idx * NMEL;

    /* One gmax over the whole run, taken before anything is written: the clamp is a reduction over
     * all 80 x N values of the window (section 2) and splitting the sweep does not split that. */
    float gmax = run_max(sh, n1 * (uint32_t)NMEL);
    if (n2) {
        float g2 = run_max(S.shadow, n2 * (uint32_t)NMEL);
        if (g2 > gmax) gmax = g2;
    }
    float lo = gmax - WH_MEL_CLAMP_DECADES;

    uint32_t sat = quantize_run(sh, q, n1 * (uint32_t)NMEL, lo);
    if (n2) sat += quantize_run(S.shadow, S.ring.buf, n2 * (uint32_t)NMEL, lo);
    mirror_rows(idx, n1);
    mirror_rows(0, n2);

    S.last_gmax   = gmax;
    S.saturated  += sat;
    S.windows++;
    S.final_first = first;
    S.final_end   = first + frames;
    S.norm_cycles += wh_time_now() - t0;

    /* The gate values, from the bytes pass 2 has just written. Outside the span above for the
     * reason pre_post.c's speech_frames loop gives: norm_cycles is documented as the cost of
     * the normalization sweep and this is pipeline metadata, not mel arithmetic. */
    energy_rows(idx, n1);
    energy_rows(0, n2);

    if (gmax_out) *gmax_out = gmax;
    if (sat_out)  *sat_out  = sat;
    return WH_AUDIO_OK;
}

int wh_mel_window_padded(uint64_t first, uint32_t frames, uint32_t total, int8_t *out)
{
    if (!out || frames == 0u || frames > total) return WH_AUDIO_E_ARG;
    int rc = wh_mel_finalize_window(first, frames, 0, 0);
    if (rc != WH_AUDIO_OK) return rc;
    const int8_t *w = wh_mel_window(first, frames);
    if (!w) return WH_AUDIO_E_ARG;
    memcpy(out, w, (size_t)frames * NMEL);
    if (total > frames) {
        /* A seeded or silent column is far below the floor, so max(x, lo) is lo in every bin:
         * quantising a row of lo is exactly what pass 2 wrote for one. */
        float lo = S.last_gmax - WH_MEL_CLAMP_DECADES;
        float row[NMEL];
        for (uint32_t i = 0; i < (uint32_t)NMEL; i++) row[i] = lo;
        int8_t *pad = out + (size_t)frames * NMEL;
        (void)quantize_run(row, pad, (uint32_t)NMEL, lo);
        for (uint32_t r = 1; r < total - frames; r++)
            memcpy(pad + (size_t)r * NMEL, pad, (size_t)NMEL);
    }
    return WH_AUDIO_OK;
}

const float *wh_mel_log_window(uint64_t first, uint32_t frames)
{
    if (!S.up) return 0;
    uint32_t idx;
    /* The shadow's own extent, not the int8 ring's: a run the mirror makes contiguous over there
     * is still two segments here, and there is no pointer that describes two segments. */
    if (run_locate_rows(first, frames, S.ring.frames, &idx) != WH_AUDIO_OK) return 0;
    return S.shadow + (size_t)idx * NMEL;
}

int wh_mel_frame_energy(uint64_t frame, int32_t *sum_out)
{
    if (!S.up || !sum_out)                       return WH_AUDIO_E_ARG;
    if (frame >= S.ring.produced)                return WH_AUDIO_E_UNDERRUN;
    if (S.ring.produced - frame > S.ring.frames) return WH_AUDIO_E_ARG;   /* overwritten */
    *sum_out = S.energy[frame % S.ring.frames];
    return WH_AUDIO_OK;
}

/* The same values for a whole run, in two memcpy. The bounds are the run's, checked before a byte
 * moves, so the caller either gets all n or gets a code -- never a prefix of a run whose tail the
 * ring has already overwritten. The one modulo is per call rather than per frame; wh_mel.h says
 * what a per-frame modulo costs the live gate. */
int wh_mel_frame_energies(uint64_t first, uint32_t n, int32_t *out)
{
    if (!S.up || !out || n == 0u)                return WH_AUDIO_E_ARG;
    if (n > S.ring.frames)                       return WH_AUDIO_E_ARG;
    if (first + n > S.ring.produced)             return WH_AUDIO_E_UNDERRUN;
    if (S.ring.produced - first > S.ring.frames) return WH_AUDIO_E_ARG;   /* overwritten */

    const uint32_t idx = (uint32_t)(first % S.ring.frames);
    uint32_t n1 = S.ring.frames - idx;
    if (n1 > n) n1 = n;
    memcpy(out, S.energy + idx, (size_t)n1 * sizeof(int32_t));
    if (n > n1) memcpy(out + n1, S.energy, (size_t)(n - n1) * sizeof(int32_t));
    return WH_AUDIO_OK;
}

const int8_t *wh_mel_window(uint64_t first, uint32_t frames)
{
    if (!S.up) return 0;
    uint32_t idx;
    if (run_locate(first, frames, &idx) != WH_AUDIO_OK) return 0;
    /* Fail closed: under the window policy an un-finalized run is still carrying the running-max
     * normalization, which is a different tensor with no outward sign that it is different. */
    if (S.ring.clamp_policy == WH_MEL_CLAMP_WINDOW &&
        !(first >= S.final_first && first + frames <= S.final_end))
        return 0;
    return S.ring.buf + (size_t)idx * NMEL;
}

/* Reflect priming, so a streamed ring reproduces torch.stft(center=True) exactly.
 *
 * numpy/torch 'reflect' does not repeat the edge sample: np.pad(a, (200,200), 'reflect') emits
 * a[200..1] on the left and a[-2..-201] on the right. Both are this function with the caller
 * choosing the slice; see wh_mel.h. Getting either backwards is a silent few-frame error only at
 * the window edges, which a fidelity check over 30 s of audio reports only as a large maximum
 * error somewhere in the file.                                                            */
uint32_t wh_mel_seed_silence(uint32_t n)
{
    if (!S.up || S.ring.produced) return 0u;
    if (n > S.ring.frames) n = S.ring.frames;

    /* log10 of the power floor, which is what a silent frame reaches through mel_project(). */
    const float quiet = log10f(WH_MEL_POWER_FLOOR);

    for (uint32_t i = 0; i < n; i++) {
        float  *sh = S.shadow + (size_t)i * NMEL;
        int8_t *q  = S.ring.buf + (size_t)i * NMEL;
        for (int b = 0; b < NMEL; b++) sh[b] = quiet;
        /* Provisional, exactly as pass 1 leaves a real column: under WH_MEL_CLAMP_WINDOW the
         * value here only keeps the ring from holding uninitialised bytes, and pass 2 rewrites it
         * from the shadow against the window's own gmax. The running max is deliberately not
         * moved: silence must never raise it, or it would clamp real speech that follows. */
        (void)quantize_run(sh, q, NMEL, S.ring.running_max - WH_MEL_CLAMP_DECADES);
        mirror_rows(i, 1u);
        S.energy[i] = column_sum(q);
    }
    S.ring.produced = n;
    return n;
}

uint32_t wh_mel_prime_reflect(const int16_t *src, uint32_t n)
{
    uint32_t accepted = 0;
    for (uint32_t i = 0; i < n; i++) {
        int16_t s = src[n - 1u - i];
        if (wh_audio_push(&s, 1) != 1) break;
        accepted++;
    }
    return accepted;
}

/* The scalar twin -- direct 400-point DFT in double precision. Section 4.                        */
static void mel_kernel_scalar(void)
{
    double xw[NFFT];
    for (int n = 0; n < NFFT; n++) {
        double w = 0.5 - 0.5 * cos(2.0 * M_PI * (double)n / (double)NFFT);
        xw[n] = w * ((double)S.x16[n] / 32768.0);
    }

    double melacc[NMEL];
    for (int m = 0; m < NMEL; m++) melacc[m] = 0.0;

    /* Only bins 1..199 are ever read by the filterbank, so only those are computed. The index
     * walk replaces a (k*n) % 400 with an add-and-wrap; the table has 400 distinct angles because
     * exp(-2*pi*i*k*n/400) depends on k*n only through k*n mod 400. */
    for (int k = 1; k <= (int)WH_MEL_TAB_MAXBIN; k++) {
        double re = 0.0, im = 0.0;
        int step = k % NFFT, idx = 0;
        for (int n = 0; n < NFFT; n++) {
            re += xw[n] * S.cs[idx];
            im += xw[n] * S.sn[idx];
            idx += step;
            if (idx >= NFFT) idx -= NFFT;
        }
        double p = re * re + im * im;
        /* Scatter into the (at most two adjacent) filters that touch this bin. The banded CSR is
         * walked row-wise here rather than bin-wise -- 80 rows of at most 14 is cheap next to the
         * 400-point inner loop above, and it reuses the same table the fast path uses so a table
         * error would show up in both, which is the one failure this twin cannot catch and is
         * therefore stated rather than hidden. */
        const float *w = wh_mel_w;
        for (int m = 0; m < NMEL; m++) {
            int st = wh_mel_start[m], ln = wh_mel_len[m];
            if (k >= st && k < st + ln) melacc[m] += (double)w[k - st] * p;
            w += ln;
        }
    }

    for (int m = 0; m < NMEL; m++) {
        double v = melacc[m] < (double)WH_MEL_POWER_FLOOR ? (double)WH_MEL_POWER_FLOOR : melacc[m];
        S.lg_twin[m] = (float)log10(v);
    }
}

int wh_mel_frame_scalar(int8_t *out, uint64_t *cycles)
{
    if (cycles) *cycles = 0;
    if (!S.up) return WH_AUDIO_E_ARG;
    if (!wh_audio_peek(S.x16, 0, WH_N_FFT)) return WH_AUDIO_E_UNDERRUN;

    uint64_t t0 = wh_time_now();
    mel_kernel_scalar();
    uint64_t dt = wh_time_now() - t0;

    /* Does not advance the ring and does not write it: wh_audio.h specifies that this can be
     * called immediately before or after wh_mel_frame() on the same input. */
    if (out) {
        float lo = (S.ring.running_max > -INFINITY ? S.ring.running_max
                                                   : run_max(S.lg_twin, NMEL))
                   - WH_MEL_CLAMP_DECADES;
        (void)quantize_run(S.lg_twin, out, NMEL, lo);
    }
    if (cycles) *cycles = dt;
    return WH_AUDIO_OK;
}

int wh_mel_twin_compare(float *max_log_diff, uint64_t *cyc_mve, uint64_t *cyc_scalar)
{
    if (!S.up) return WH_AUDIO_E_ARG;
    if (!wh_audio_peek(S.x16, 0, WH_N_FFT)) return WH_AUDIO_E_UNDERRUN;

    uint64_t t0 = wh_time_now();
    mel_kernel();                      /* leaves log10(mel) in S.lg, touches nothing else     */
    uint64_t t1 = wh_time_now();
    mel_kernel_scalar();               /* leaves log10(mel) in S.lg_twin                      */
    uint64_t t2 = wh_time_now();

    float worst = 0.0f;
    for (int m = 0; m < NMEL; m++) {
        float d = S.lg[m] - S.lg_twin[m];
        if (d < 0) d = -d;
        if (d > worst) worst = d;
    }
    if (max_log_diff) *max_log_diff = worst;
    if (cyc_mve)      *cyc_mve      = t1 - t0;
    if (cyc_scalar)   *cyc_scalar   = t2 - t1;
    return WH_AUDIO_OK;
}

/* Counters                                                                                      */
uint64_t wh_mel_frames_ready(void) { return S.ring.produced; }
uint64_t wh_mel_frames(void)       { return S.ring.produced; }
uint64_t wh_mel_cycles(void)       { return S.mel_cycles;    }
float    wh_mel_last_gmax(void)    { return S.last_gmax;     }
uint32_t wh_mel_saturated(void)    { return S.saturated;     }
uint32_t wh_mel_windows(void)      { return S.windows;       }
uint64_t wh_mel_norm_cycles(void)  { return S.norm_cycles;   }
