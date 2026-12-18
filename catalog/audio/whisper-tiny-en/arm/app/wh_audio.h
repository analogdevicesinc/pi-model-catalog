/* Audio in, log-mel out: the int16 ring, the frame pump, and the 80-bin column the encoder eats.
 *
 * FROZEN INTERFACE. app/wh_mel.c fills in the kernel behind it; nothing above this line has to
 * change when it does. The geometry constants below must agree with the mel table in the model
 * image and with whisper/audio.py's own numbers.
 *
 * 1. The geometry is whisper's, exactly, and one number is not a power of two
 * whisper/audio.py, verified line by line: 16 kHz mono, n_fft = 400, hop = 160, periodic Hann,
 * |X|^2, 80 x 201 slaney mel, log10, clamp to (globalmax - 8), (x + 4) / 4.
 *
 * n_fft is 400. Not 512. Zero-padding 400 -> 512 and calling arm_rfft_fast_f32 is the obvious
 * shortcut and it is wrong: MEASURED max error 0.55-1.31 in normalized log-mel (up to 65% of full
 * scale), concentrated in mel channels 0-19, over 8 files from 4 corpora. That is the 74.5 Hz
 * triangle base against 40 Hz bin spacing, and no amount of care elsewhere recovers it.
 *
 * The exact route is a BLUESTEIN chirp-Z over arm_cfft_f32(1024): M >= N + K - 1 = 400 + 201 - 1
 * = 600 -> 1024. The post-chirp twiddle is skippable because it has unit modulus and only |X|^2 is
 * consumed. MEASURED-QEMU 52,999 retired instructions per frame (39,916 MVE / 13,084 scalar)
 * against the real firmware kernel; MEASURED-QEMU fidelity 1.44e-5 max abs error in log10(mel),
 * 3.6e-6 normalized, vs a float64 reference on real speech.
 *
 * 2. The filterbank is 391 MACs per frame, not 16,080
 * librosa.filters.mel(16000, 400, 80) has nnz = 391, density 2.4316%, is perfectly banded (every
 * row's nonzeros contiguous, every FFT bin feeding at most 2 adjacent filters), and has 0 empty
 * rows. MEASURED by inspection of the matrix. The CSR table is 1,884 B. A dense 80x201 multiply
 * would be 41x the arithmetic for identical output. WH_T_MEL_FILTERBANK carries the CSR.
 *
 * 3. Why the front end stays on the M55 and why the ring is post-log int8
 * Not a cycle argument -- cycles are a wash. It is dynamic range. Whisper's clamp retains 8 decades
 * in the pre-log mel-power domain (7.3 observed in use). int8 per-tensor gives 2.1 decades, int16
 * gives 4.5, and per-frame block-float is not expressible in Vela. log10 is the compressor:
 * Quantize after it, never before. The filterbank also cannot be folded into the encoder's conv1,
 * because log10 sits between them.
 *
 * So the ring stores post-log int8 at a fixed scale -- which is exactly what the encoder's input
 * quantizer consumes, making the ring lossless relative to what the encoder actually sees. An fp16
 * ring would carry a half-ULP error of 4.9e-4 at the MEASURED -7.38 log floor, 136x the fidelity
 * margin above.
 *
 * Layout is time-major [frames][80] = Ethos-U NHWC, so Conv1d(80->512, k=3) needs no transpose.
 *
 * 4. The global-max clamp is not causal, and that is the one real design tension here
 * whisper/audio.py clamps to (globalmax - 8) where globalmax is over the whole 30 s window. A
 * streaming front end does not have the whole window when it computes frame 0. Two policies, and
 * the choice is published in the result block so a number is never ambiguous about which produced
 * it:
 *   WH_MEL_CLAMP_WINDOW  buffer the window, take its true max, then normalize. Bit-compatible with
 *                        whisper/audio.py. Costs one window of latency. The default.
 *   WH_MEL_CLAMP_RUNNING running max over everything seen so far. Causal, zero added latency, and
 *                        Not bit-compatible -- early frames in an utterance see a lower max.
 * The WER cost of the running policy is unmeasured; window is what ships.
 *
 * 5. A correctness note that sets the acceptance criterion
 * A front-end error below half an LSB does not guarantee a bit-identical encoder input -- it bounds
 * the change to <= 1 LSB. At MEASURED err 3.6e-6 and LSB 2.0/255, P(straddle) ~ 9.2e-4, so ~220 of
 * 240,000 bytes per window are expected to flip by +-1 LSB. The acceptance criterion is
 * token-exactness, not tensor-exactness.
 */
#ifndef WH_AUDIO_H
#define WH_AUDIO_H

#include <stdint.h>

/* Geometry. whisper/audio.py, verified. Changing any of these changes the model. */
#define WH_SAMPLE_RATE   16000u
#define WH_N_FFT         400u     /* NOT 512. See section 1.                                    */
#define WH_HOP           160u     /* 10 ms                                                       */
#define WH_N_FREQ        201u     /* n_fft/2 + 1                                                 */
#define WH_N_MELS        80u
#define WH_BLUESTEIN_M   1024u    /* >= WH_N_FFT + WH_N_FREQ - 1 = 600                           */

/* Frames in a window. The encoder is compiled for one of these; the image header records which. */
#define WH_FRAMES_30S    3000u
#define WH_FRAMES_10S    1000u

/* The ring is sized for the longest supported window plus one hop of slack, so a producer that is
 * exactly one frame ahead of the consumer never wraps onto an unread column. */
#define WH_MEL_RING_FRAMES  (WH_FRAMES_30S + 1u)

/* Fixed post-log int8 quantization of the normalized log-mel. whisper/audio.py's output is
 * (log10(mel) clamped to [gmax-8, gmax] + 4) / 4, i.e. exactly [-1, +1]. Symmetric int8 over that
 * range is scale = 1/127. This is the encoder's input quantizer; it is not a free parameter and the
 * host packer asserts the exported encoder was calibrated with it. */
#define WH_MEL_SCALE_NUM   127
#define WH_MEL_ZERO_POINT  0

/* Clamp policy; see section 4. Published in the result block. */
#define WH_MEL_CLAMP_WINDOW   0u
#define WH_MEL_CLAMP_RUNNING  1u

/* Return codes. */
#define WH_AUDIO_OK          0
#define WH_AUDIO_E_ARG     (-1)
#define WH_AUDIO_E_MEM     (-2)   /* the ring or the FFT scratch did not fit its bank            */
#define WH_AUDIO_E_TABLES  (-3)   /* WH_T_MEL_FILTERBANK or WH_T_FFT_TABLES missing from the image */
#define WH_AUDIO_E_UNDERRUN (-4)  /* wh_mel_frame() asked for a frame that has not arrived        */
#define WH_AUDIO_E_OVERRUN (-5)   /* the PCM producer lapped the consumer -- samples were LOST    */
#define WH_AUDIO_E_UNIMPL  (-6)   /* a stub; app/wh_mel.c has the kernel                          */

/* PCM ring: int16 mono @ 16 kHz. Written by whatever the source is (a staged WAV replayed out of
 * PSRAM by default, live PDM behind a flag), read by the frame pump.
 *
 * `head` is the producer's; `tail` is the consumer's. Both are free-running sample counts, not
 * masked indices -- a masked pair cannot tell "empty" from "exactly one lap behind", and one lap
 * behind is the failure a live microphone produces. Overrun is therefore detectable, and
 * it is reported (WH_FAIL_AUDIO), never absorbed.
  */
typedef struct {
    int16_t *buf;
    uint32_t capacity;     /* samples; a power of two                                            */
    uint64_t head;         /* samples ever written                                               */
    uint64_t tail;         /* samples ever consumed by the frame pump                            */
    uint32_t overruns;
} wh_pcm_ring;

/* Mel ring: [WH_MEL_RING_FRAMES][80] int8, time-major. */
typedef struct {
    int8_t  *buf;          /* frames * WH_N_MELS bytes                                           */
    uint32_t frames;       /* capacity in frames                                                 */
    uint64_t produced;     /* frames ever produced -- the window scheduler's clock               */
    uint8_t  clamp_policy; /* WH_MEL_CLAMP_*                                                     */
    uint8_t  _pad[3];
    float    running_max;  /* log10 domain; only meaningful under WH_MEL_CLAMP_RUNNING            */
} wh_mel_ring;

/* API */

/* Allocate the PCM ring, the mel ring, and the FFT/chirp scratch, and bind the CSR filterbank and
 * twiddle tables out of the model image.
 *
 * `pcm_ms` sizes the PCM ring (>= 2 * WH_N_FFT / 16 samples, rounded up to a power of two).
 * `mel_frames` sizes the mel ring; 0 means WH_MEL_RING_FRAMES.
 * The mel ring goes in `mel_bank` (SRAM: it is up to 240 KB and the NPU reads it directly); the FFT
 * tables and scratch go in the DTCM bank, unconditionally -- they are touched twice per 10 ms hop
 * and DTCM is 0-wait.
 *
 * Returns WH_AUDIO_OK or a negative WH_AUDIO_E_*. */
int wh_audio_init(int mel_bank, uint32_t pcm_ms, uint32_t mel_frames, uint8_t clamp_policy);

/* Push PCM into the ring. Returns samples accepted; fewer than `n` means the ring was lapped and
 * `ring->overruns` has been incremented. Callable from a DMA completion or a replay loop. */
uint32_t wh_audio_push(const int16_t *pcm, uint32_t n);

/* Replay `n` samples straight out of the staged WH_T_AUDIO_PCM tensor, starting at sample
 * `offset`. The default source, and the one that makes a run bit-exactly reproducible. */
int wh_audio_replay(uint32_t offset, uint32_t n);

const wh_pcm_ring *wh_audio_pcm(void);
const wh_mel_ring *wh_audio_mel(void);

/* Produce one 80-bin log-mel column from the next WH_N_FFT samples in the PCM ring and append it to
 * the mel ring. Advances the PCM tail by WH_HOP (not by WH_N_FFT -- the windows overlap).
 *
 * `out` may be NULL; the column is always written into the mel ring, and `out` is only a
 * convenience copy for the scalar-twin comparison. `cycles` gets the DWT cycles this frame cost,
 * against a budget of < 5% of realtime (< 200,000 cycles/frame at 400 MHz).
 *
 * Returns WH_AUDIO_OK, WH_AUDIO_E_UNDERRUN if fewer than WH_N_FFT samples are available, or
 * another negative WH_AUDIO_E_*. */
int wh_mel_frame(int8_t *out, uint64_t *cycles);

/* The scalar twin. Same inputs, same output, no Helium, no CMSIS-DSP -- a straight-line float64
 * -accurate reference against which wh_mel_frame() is compared on device.
 *
 * It is not optional and it is not a debug aid. A
 * hand-written
 * MVE kernel that is fast and subtly wrong produces plausible numbers, and the only cheap way to
 * catch it is to run both on the same silicon over the same bytes. Reads the ring without
 * advancing it, so it can be called immediately before or after wh_mel_frame() on the same input. */
int wh_mel_frame_scalar(int8_t *out, uint64_t *cycles);

/* Frames available for a window ending at `produced`. The window scheduler asks
 * this rather than tracking its own count, so there is exactly one definition of "ready". */
uint64_t wh_mel_frames_ready(void);

/* Pointer to the contiguous run of `frames` columns ending at frame index `first + frames`, or
 * NULL if that run has been overwritten or straddles the ring wrap. The encoder wants a contiguous
 * [frames][80] block; returning NULL rather than silently stitching is deliberate -- a stitched
 * window would be a different tensor with no way to tell from the outside. */
const int8_t *wh_mel_window(uint64_t first, uint32_t frames);

/* Counters for the result block. */
uint64_t wh_audio_samples(void);   /* R_AUDIO_SAMPLES */
uint64_t wh_mel_frames(void);      /* R_MEL_FRAMES    */
uint64_t wh_mel_cycles(void);      /* R_MEL_CYC_*     */

#endif /* WH_AUDIO_H */
