/* Internal seam between wh_audio.c (which owns the PCM ring) and wh_mel.c (which owns the mel
 * side and the DSP). Not a public interface and not frozen -- nothing outside app/ includes it.
 *
 * It exists because wh_audio.h hands out `const wh_pcm_ring *` and the frame pump needs to move
 * the tail. Rather than make the public accessor mutable, or duplicate ring state in two files
 * and let them drift, there is one owner and one internal accessor. */
#ifndef WH_AUDIO_INT_H
#define WH_AUDIO_INT_H

#include "wh_audio.h"

/* The sliding-ring entry point. It is here rather than in wh_audio.h
 * because wh_audio.h is FROZEN and a frozen header does not grow a function.
 *
 * Identical to wh_audio_init(mel_bank, pcm_ms, mel_frames, clamp_policy) except that the int8 mel
 * ring is given `mirror_frames` extra rows repeating its first `mirror_frames`, which is what lets
 * wh_mel_window() return a contiguous run that straddles the ring wrap (wh_mel.h 4). Pass
 * WH_MEL_LIVE_RING_FRAMES and WH_MEL_LIVE_MIRROR_FRAMES for the geometry live mode is sized for.
 *
 * `mel_bank` banks the PCM ring and the int8 mel ring; the fp32 shadow and the
 * per-frame gate values go to WH_BANK_DTCM whatever is passed here.
 *
 * wh_audio_init() is exactly this call with mirror_frames == 0, and with no mirror no row is
 * duplicated and the ring is the plain WH_MEL_RING_FRAMES one. Returns WH_AUDIO_OK or a negative
 * WH_AUDIO_E_*. */
int wh_audio_init_ring(int mel_bank, uint32_t pcm_ms, uint32_t mel_frames,
                       uint32_t mirror_frames, uint8_t clamp_policy);

/* The one and only PCM ring. NULL before wh_audio_init() succeeds. */
wh_pcm_ring *wh_audio_pcm_mut(void);

/* Read `n` samples starting `off` samples past the ring tail, into `dst`, unwrapping the ring.
 * Does not advance the tail -- wh_mel_frame_scalar() is specified to be callable on the same
 * input as wh_mel_frame(), so gathering and consuming have to be separate operations.
 * Returns 1 if all `n` were available, 0 otherwise (and writes nothing). */
int wh_audio_peek(int16_t *dst, uint32_t off, uint32_t n);

/* Advance the consumer by `n` samples. Clamped at head, so it can never run past the producer. */
void wh_audio_consume(uint32_t n);

#endif /* WH_AUDIO_INT_H */
