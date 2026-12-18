/* The PCM side of the front end: the int16 ring, the replay source, and the internal seam the mel
 * kernel consumes it through.
 *
 * The mel side lives in app/wh_mel.c: the mel ring, the float32 log shadow ring, wh_mel_window()
 * and every mel counter. What is here is the part that owns int16 samples.
 *
 * The split is deliberate rather than cosmetic. wh_audio.h hands out `const wh_pcm_ring *`, and the
 * frame pump has to move the tail; duplicating ring state in two translation units and letting them
 * drift is the obvious way to get a front end that reads the wrong 400 samples and still produces a
 * completely plausible spectrogram. So there is one owner (this file), one internal accessor
 * (wh_audio_int.h), and no mutable public handle.
 *
 * Head and tail are free-running sample counts, not masked indices. A masked pair cannot tell
 * empty from exactly one lap behind, and one lap behind is what a live microphone produces when
 * the consumer stalls. Overrun is therefore detectable, and it is reported (WH_FAIL_AUDIO) rather
 * than absorbed. */
#include <string.h>

#include "wh_audio.h"
#include "wh_audio_int.h"
#include "wh_mel.h"
#include "wh_model.h"
#include "../platform/wh_mem.h"
#include "../platform/wh_time.h"

static wh_pcm_ring s_pcm;
static uint32_t    s_replay_pos;
static int         s_up;

static uint32_t round_pow2(uint32_t v)
{
    uint32_t p = 1;
    while (p < v) p <<= 1;
    return p;
}

int wh_audio_init(int mel_bank, uint32_t pcm_ms, uint32_t mel_frames, uint8_t clamp_policy)
{
    return wh_audio_init_ring(mel_bank, pcm_ms, mel_frames, 0, clamp_policy);
}

int wh_audio_init_ring(int mel_bank, uint32_t pcm_ms, uint32_t mel_frames,
                       uint32_t mirror_frames, uint8_t clamp_policy)
{
    if ((unsigned)mel_bank >= WH_BANK_COUNT) return WH_AUDIO_E_ARG;
    if (clamp_policy > WH_MEL_CLAMP_RUNNING) return WH_AUDIO_E_ARG;

    if (pcm_ms == 0) pcm_ms = 200;
    uint32_t samples = round_pow2((pcm_ms * WH_SAMPLE_RATE) / 1000u);
    if (samples < 2u * WH_N_FFT) samples = round_pow2(2u * WH_N_FFT);

    memset(&s_pcm, 0, sizeof s_pcm);
    s_up = 0;

    /* The PCM ring goes in the same bank as the mel rings. It is 400 B per 12.5 ms and is read
     * once per hop; it is not worth a DTCM slot that the FFT working set wants. */
    s_pcm.buf = (int16_t *)wh_mem_alloc((wh_bank_t)mel_bank, (size_t)samples * sizeof(int16_t));
    if (!s_pcm.buf) return WH_AUDIO_E_MEM;
    s_pcm.capacity = samples;

    int rc = wh_mel_init_ring(mel_bank, mel_frames, mirror_frames, clamp_policy);
    if (rc != WH_AUDIO_OK) return rc;

    s_replay_pos = 0;
    s_up = 1;
    return WH_AUDIO_OK;
}

uint32_t wh_audio_push(const int16_t *pcm, uint32_t n)
{
    if (!s_pcm.buf || !pcm) return 0;
    uint32_t accepted = 0;
    for (uint32_t i = 0; i < n; i++) {
        if (s_pcm.head - s_pcm.tail >= s_pcm.capacity) { s_pcm.overruns++; break; }
        s_pcm.buf[s_pcm.head & (s_pcm.capacity - 1u)] = pcm[i];
        s_pcm.head++;
        accepted++;
    }
    return accepted;
}

int wh_audio_replay(uint32_t offset, uint32_t n)
{
    if (!s_up) return WH_AUDIO_E_ARG;
    const wh_tensor_desc *t = wh_model_find(WH_T_AUDIO_PCM, 0);
    if (!t) return WH_AUDIO_E_TABLES;
    const uint8_t *blob = wh_model_blob(t);
    if (!blob) return WH_AUDIO_E_TABLES;

    uint32_t total = t->bytes / (uint32_t)sizeof(int16_t);
    if (offset >= total) return WH_AUDIO_E_ARG;
    if (n > total - offset) n = total - offset;

    /* Byte-copied rather than cast: the PSRAM blob is only guaranteed 64-byte aligned as a whole,
     * and `offset` is a sample index. An int16_t* cast of an odd byte address faults on M55 when
     * the region is mapped Device, and this image does not own the MPU table (wh_cache.h). */
    for (uint32_t i = 0; i < n; i++) {
        int16_t s;
        memcpy(&s, blob + (size_t)(offset + i) * 2u, 2);
        if (wh_audio_push(&s, 1) != 1) return WH_AUDIO_E_OVERRUN;
    }
    s_replay_pos = offset + n;
    return WH_AUDIO_OK;
}

const wh_pcm_ring *wh_audio_pcm(void) { return &s_pcm; }
const wh_mel_ring *wh_audio_mel(void) { return wh_mel_ring_get(); }
uint64_t wh_audio_samples(void)       { return s_pcm.head; }

/* The internal seam (wh_audio_int.h). Not exported anywhere outside app/. */
wh_pcm_ring *wh_audio_pcm_mut(void) { return &s_pcm; }

int wh_audio_peek(int16_t *dst, uint32_t off, uint32_t n)
{
    if (!s_pcm.buf || !dst) return 0;
    uint64_t avail = s_pcm.head - s_pcm.tail;
    if ((uint64_t)off + n > avail) return 0;

    uint32_t base = (uint32_t)((s_pcm.tail + off) & (s_pcm.capacity - 1u));
    uint32_t first = s_pcm.capacity - base;
    if (first > n) first = n;
    memcpy(dst, s_pcm.buf + base, (size_t)first * sizeof(int16_t));
    if (first < n) memcpy(dst + first, s_pcm.buf, (size_t)(n - first) * sizeof(int16_t));
    return 1;
}

void wh_audio_consume(uint32_t n)
{
    uint64_t avail = s_pcm.head - s_pcm.tail;
    s_pcm.tail += (n > avail) ? (uint32_t)avail : n;
}
