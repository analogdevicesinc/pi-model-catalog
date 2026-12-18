"""The DK-E8 image's input and output: a WAV in, the transcript out.

boards/alif-e8/run.py loads this file by path (the sidecar's run.codec) and calls encode() before
the run and decode() after it.

The request is a 16-byte header, (magic 'WHR1', samples, the recording's own samples, flags), then
16 kHz mono int16 PCM. A recording of at most one window of audio (10 s) is padded with digital silence to the 15 s
encoder window and decoded once (WH_REQ_ONE_WINDOW); a longer one is sent as it is and decoded as
overlapping 15 s windows of 10 s of audio, 7.5 s apart, the last flush with the end. The output is
one 512-byte record per window (arm/app/wh_live.h, LR_*), and the windows are merged on their
token ids by records.Stitcher.
"""
from __future__ import annotations

import struct
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))

from whisper_tiny_e8 import records as R  # noqa: E402
from whisper_tiny_e8 import wav as W      # noqa: E402

SAMPLE_RATE = 16000
REQ_MAGIC = 0x31524857          # 'WHR1'
REQ_ONE_WINDOW = 1 << 0
WINDOW_AUDIO_S = 10.0           # audio in one encoder window (WH_LIVE_AUDIO_FRAMES)
WINDOW_S = 15.0                 # the encoder window the one-window path is padded to
N_FFT = 400                     # samples one mel frame reads past its hop


def request(pcm) -> tuple[bytes, dict]:
    """The request for int16 mono 16 kHz samples, and what was done to them."""
    n = len(pcm)
    seconds = n / SAMPLE_RATE
    one = seconds <= WINDOW_AUDIO_S
    samples = list(pcm)
    if one:
        want = int(round(WINDOW_S * SAMPLE_RATE))
        samples += [0] * (want - n)
    else:
        # The sliding window needs one window of frames plus a frame's look-ahead.
        want = int(WINDOW_AUDIO_S * SAMPLE_RATE) + N_FFT
        samples += [0] * max(0, want - n)
    head = struct.pack("<4I", REQ_MAGIC, len(samples), n, REQ_ONE_WINDOW if one else 0)
    return head + W.to_bytes(samples), {"audio_s": round(seconds, 3), "one_window": one}


def encode(path: Path, run: dict) -> tuple[bytes, str]:
    """run.py's input: the request for the recording at `path`, and a note for its report."""
    pcm, info = W.decode_upload(Path(path).read_bytes())
    data, how = request(pcm.tolist())
    note = f"{how['audio_s']} s"
    if info["resampled_from"] or info["source_channels"] != 1:
        note += (f", converted from {info['source_rate']} Hz and {info['source_channels']} "
                 "channel(s) to 16 kHz mono")
    note += ", one window" if how["one_window"] else ", sliding 15 s windows"
    return data, note


def records(output: bytes) -> list[R.LiveRecord]:
    """The window records the image appended, in order."""
    size = R.REC_WORDS * 4
    out = []
    for i in range(len(output) // size):
        body = list(struct.unpack_from(f"<{R.REC_WORDS}I", output, i * size))
        out.append(R.record_from_words(body[R.L.LR["LR_SEQ"]], body, R.REC_TOKENS))
    return out


def decode(output: bytes, result: dict, run: dict) -> dict:
    """The transcript, marked `ai_generated`, its token ids and the run's figures, from the output
    and the result line."""
    recs = records(output)
    if len(recs) == 1:
        ids = list(recs[0].tokens)
    else:
        st = R.Stitcher()
        for rec in recs:
            st.add(rec)
        # The last window's tail has no later window to confirm it, so it is committed as it is.
        st.finish()
        ids = st.committed_ids
    text = R.tokenizer().decode(ids, skip_special=True).strip() if ids else ""
    audio_s = result.get("samples", 0) / SAMPLE_RATE
    run_ms = result.get("run_ms")
    decoder_ms = (result.get("decoder_ms") or 0) + (result.get("head_ms") or 0)
    return {
        "text": text,
        "ai_generated": True,    # the machine-readable mark: the transcript is AI-generated
        "ids": ids,
        "tokens": len(ids),
        "windows": len(recs),
        "stops": [r.stop_name for r in recs],
        "run_ms": run_ms,
        "rtf": round(run_ms / 1000.0 / audio_s, 3) if run_ms and audio_s else None,
        "stage_ms": {k: result.get(f"{k}_ms") for k in ("mel", "stem", "encoder", "decoder", "head")},
        "ms_per_token": round(decoder_ms / len(ids), 1) if ids else None,
    }
