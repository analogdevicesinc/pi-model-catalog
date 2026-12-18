"""WAV -> the exact int16 mono 16 kHz PCM the front end is defined on.

whisper/audio.py is defined on 16 kHz mono float32 in [-1, 1]; arm/app/wh_audio.h stores int16 and
divides by 32768 on the way into the window (see wh_audio.c). Everything downstream (the 400-point
frame, the 160-sample hop, the slaney mel, the (globalmax - 8) clamp) is defined against that
rate.

read_wav_int16() converts channels and sample width and refuses to convert the rate, because a
resample changes every mel bin and therefore the transcript. A clip sent to the board app at
another rate goes through decode_upload() instead, which resamples with a polyphase filter
(scipy.signal.resample_poly), says so in the info it returns, and writes a 16 kHz mono file that
read_wav_int16() then reads like any bundled sample.
"""
import array
import struct
import sys
import wave
from pathlib import Path

SAMPLE_RATE = 16000       # WH_SAMPLE_RATE, arm/app/wh_audio.h


class WavError(Exception):
    pass


def read_wav_int16(path, max_seconds=None, offset_seconds=0.0):
    """Returns (samples, info). `samples` is an array('h') of mono int16 at 16 kHz.

    `offset_seconds` drops that much audio off the front before `max_seconds` trims the back, so a
    caller can take the second or third window of a file rather than only its first. The device
    decodes one fixed window per run, and a file longer than a window is transcribed by staging
    each window in turn; without an offset only the opening of a recording would be reachable."""
    p = Path(path)
    if not p.exists():
        raise WavError(f"{p} does not exist")
    try:
        with wave.open(str(p), "rb") as w:
            nch, width, rate, nframes = (w.getnchannels(), w.getsampwidth(),
                                         w.getframerate(), w.getnframes())
            raw = w.readframes(nframes)
    except wave.Error as e:
        raise WavError(f"{p} is not a PCM WAV this reader understands ({e}). Convert it:\n"
                       f"        ffmpeg -i {p} -ac 1 -ar 16000 -acodec pcm_s16le out.wav")

    if rate != SAMPLE_RATE:
        raise WavError(
            f"{p} is {rate} Hz; the front end is defined on {SAMPLE_RATE} Hz and this tool will "
            "not resample --\n"
            "        a resample changes every mel bin and therefore the transcript, and it would "
            "not be\n        visible in the result JSON. Convert it explicitly:\n"
            f"        ffmpeg -i {p} -ac 1 -ar 16000 -acodec pcm_s16le out.wav")

    # sample width -> int16
    if width == 2:
        pcm = array.array("h")
        pcm.frombytes(raw)
        if sys.byteorder == "big":
            pcm.byteswap()
    elif width == 1:
        # WAV 8-bit is UNSIGNED, offset by 128. Getting this backwards produces a loud DC step.
        pcm = array.array("h", ((b - 128) << 8 for b in raw))
    elif width == 3:
        n = len(raw) // 3
        vals = []
        for i in range(n):
            b0, b1, b2 = raw[3 * i], raw[3 * i + 1], raw[3 * i + 2]
            v = b0 | (b1 << 8) | (b2 << 16)
            if v & 0x800000:
                v -= 1 << 24
            vals.append(v >> 8)
        pcm = array.array("h", vals)
    elif width == 4:
        n = len(raw) // 4
        pcm = array.array("h", (v >> 16 for v in struct.unpack(f"<{n}i", raw[:4 * n])))
    else:
        raise WavError(f"{p} has {width}-byte samples, which is not PCM 8/16/24/32")

    # channels -> mono
    if nch > 1:
        mono = array.array("h", bytes(2 * (len(pcm) // nch)))
        for i in range(len(pcm) // nch):
            mono[i] = sum(pcm[i * nch:(i + 1) * nch]) // nch
        pcm = mono

    if offset_seconds:
        skip = int(offset_seconds * SAMPLE_RATE)
        pcm = pcm[skip:] if skip < len(pcm) else pcm[:0]
    if max_seconds is not None:
        keep = int(max_seconds * SAMPLE_RATE)
        if len(pcm) > keep:
            pcm = pcm[:keep]

    info = {"path": str(p), "source_channels": nch, "source_width_bytes": width,
            "offset_seconds": float(offset_seconds),
            "sample_rate": rate, "samples": len(pcm), "seconds": len(pcm) / SAMPLE_RATE,
            "bytes": len(pcm) * 2,
            "peak": max((abs(x) for x in pcm), default=0)}
    return pcm, info


def to_bytes(pcm):
    """Little-endian int16 bytes, which is what WH_T_AUDIO_PCM is defined as."""
    a = array.array("h", pcm)
    if sys.byteorder == "big":
        a = array.array("h", a)
        a.byteswap()
    return a.tobytes()


def decode_upload(data: bytes) -> tuple:
    """Any PCM or float WAV as (int16 mono 16 kHz numpy array, info). Raises WavError.

    Channels are averaged. A rate other than 16 kHz is resampled by the rational factor
    16000 / rate, and `info["resampled_from"]` names the rate the clip arrived at."""
    import io
    from math import gcd

    import numpy as np

    audio, rate = None, None
    try:
        import soundfile
        audio, rate = soundfile.read(io.BytesIO(data), dtype="float32", always_2d=True)
    except ImportError:
        pass
    except Exception as e:                      # soundfile.LibsndfileError and kin
        raise WavError(f"the clip is not audio this reader understands ({e})") from e
    if audio is None:
        try:
            with wave.open(io.BytesIO(data), "rb") as w:
                nch, width, rate = w.getnchannels(), w.getsampwidth(), w.getframerate()
                raw = w.readframes(w.getnframes())
        except (wave.Error, EOFError) as e:
            raise WavError(f"the clip is not a PCM WAV this reader understands ({e}); send 16-bit "
                           "PCM WAV, or install soundfile") from e
        if width == 1:
            x = (np.frombuffer(raw, np.uint8).astype(np.float32) - 128.0) / 128.0
        elif width == 2:
            x = np.frombuffer(raw, "<i2").astype(np.float32) / 32768.0
        elif width == 3:
            b = np.frombuffer(raw[:len(raw) // 3 * 3], np.uint8).reshape(-1, 3).astype(np.int32)
            v = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
            x = (np.where(v & 0x800000, v - (1 << 24), v)).astype(np.float32) / 8388608.0
        elif width == 4:
            x = np.frombuffer(raw, "<i4").astype(np.float32) / 2147483648.0
        else:
            raise WavError(f"the clip has {width}-byte samples, which is not PCM 8/16/24/32")
        audio = x[: len(x) // nch * nch].reshape(-1, nch)
    if audio.size == 0 or not rate:
        raise WavError("the clip holds no samples")
    channels = audio.shape[1]
    mono = audio.mean(axis=1, dtype=np.float64)
    resampled_from = None
    if rate != SAMPLE_RATE:
        from scipy.signal import resample_poly
        g = gcd(int(rate), SAMPLE_RATE)
        mono = resample_poly(mono, SAMPLE_RATE // g, int(rate) // g)
        resampled_from = int(rate)
    pcm = np.clip(np.round(mono * 32768.0), -32768, 32767).astype(np.int16)
    info = {"source_rate": int(rate), "source_channels": int(channels),
            "samples": int(pcm.size), "seconds": round(pcm.size / SAMPLE_RATE, 3),
            "resampled_from": resampled_from, "peak": int(np.abs(pcm.astype(np.int32)).max())}
    return pcm, info


def write_wav_int16(path, pcm) -> None:
    """A 16 kHz mono 16-bit WAV, the shape read_wav_int16() takes without converting anything."""
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SAMPLE_RATE)
        import numpy as np
        w.writeframes(np.asarray(pcm, dtype="<i2").tobytes())


def synth_tone(seconds=1.0, hz=440.0, amplitude=0.25):
    """A deterministic PCM source, for checks that should not need a file on disk."""
    import math
    n = int(seconds * SAMPLE_RATE)
    return array.array("h", (int(amplitude * 32767 * math.sin(2 * math.pi * hz * i / SAMPLE_RATE))
                             for i in range(n)))

