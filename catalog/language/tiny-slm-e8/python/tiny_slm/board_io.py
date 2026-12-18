# Copyright © 2026 Analog Devices, Inc.
"""Host half of the DK-E8 image: a prompt file to the request the firmware reads, and its
token records back to text.

The DK-E8 runner loads this file by its path, named by the image sidecar's `run.codec`, so it
imports nothing from the rest of this package. The layouts are arm/app.c's slm_request_t and
slm_token_rec_t, little-endian.
"""

from __future__ import annotations

import struct
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TOKENIZER = ROOT / "weights" / "tokenizer.json"
REQ_MAGIC = 0x31505354      # 'TSP1'
REQ_STOP_EOS = 1
REQ_FORMAT = "<8I"
REC_FORMAT = "<HHI"
CONTEXT = 256
EOS_ID = 0
CLOCK_HZ = 400_000_000


_TOKENIZER = None


def tokenizer():
    """weights/tokenizer.json, a 25,353-entry ByteLevel BPE, loaded once."""
    global _TOKENIZER
    if _TOKENIZER is None:
        from tokenizers import Tokenizer
        _TOKENIZER = Tokenizer.from_file(str(TOKENIZER))
    return _TOKENIZER


def text(ids: list[int]) -> str:
    """The text of a run of generated ids. An end-of-text id ends a story, and the text after
    it starts a new paragraph; a final end-of-text id adds nothing."""
    if ids and ids[-1] == EOS_ID:
        ids = ids[:-1]
    stories, cur = [], []
    for t in ids:
        if t == EOS_ID:
            stories.append(cur)
            cur = []
        else:
            cur.append(t)
    stories.append(cur)
    return "\n\n".join(tokenizer().decode(s) for s in stories)


def request(prompt_ids: list[int], max_new_tokens: int = 64, temperature: float = 0.0, top_k: int = 0,
            top_p: float = 1.0, seed: int = 42, stop_at_eos: bool = True) -> bytes:
    """The input bytes the image reads: the header, then the prompt ids as uint16."""
    if not 1 <= len(prompt_ids) < CONTEXT:
        raise ValueError(f"prompt is {len(prompt_ids)} tokens; 1 to {CONTEXT - 1} fit the context")
    max_new = max(1, min(int(max_new_tokens), CONTEXT - 1))
    hdr = struct.pack(REQ_FORMAT, REQ_MAGIC, len(prompt_ids), max_new, REQ_STOP_EOS if stop_at_eos else 0,
                      round(temperature * 65536), top_k, min(65536, round(top_p * 65536)), seed & 0xFFFFFFFF)
    return hdr + struct.pack(f"<{len(prompt_ids)}H", *prompt_ids)


def encode(path: Path, run: dict) -> tuple[bytes, str]:
    """A prompt file (plain text) as a greedy request for run["max_new_tokens"] tokens."""
    ids = tokenizer().encode(Path(path).read_text().strip()).ids
    max_new = min(int(run.get("max_new_tokens", 64)), CONTEXT - len(ids))
    return request(ids, max_new), f"{len(ids)} prompt tokens, up to {max_new} new, greedy"


def records(output: bytes) -> list[tuple[int, int, int]]:
    """The image's output: (id, position, cycles) per generated token."""
    size = struct.calcsize(REC_FORMAT)
    return [struct.unpack_from(REC_FORMAT, output, i) for i in range(0, len(output) - len(output) % size, size)]


def decode(output: bytes, result: dict, run: dict) -> dict:
    """The generated text, marked `ai_generated`, the ids, and the rate: ms_per_token and tok_s
    over the tokens after the first (each a forward pass and a sampling step), ttft_ms the prefill plus the first
    token's sampling. Cycles are the Cortex-M55-HP's at 400 MHz."""
    recs = records(output)
    ids = [r[0] for r in recs]
    steps = [r[2] for r in recs[1:]]
    ms = sum(steps) / len(steps) / CLOCK_HZ * 1e3 if steps else 0.0
    # ai_generated is the machine-readable mark on every result: the text is AI-generated.
    out = {"text": text(ids), "ai_generated": True, "ids": ids, "new_tokens": len(ids)}
    if ms:
        out["ms_per_token"] = round(ms, 3)
        out["tok_s"] = round(1e3 / ms, 1)
    if recs and "prefill_cycles" in result:
        out["ttft_ms"] = round((result["prefill_cycles"] + recs[0][2]) / CLOCK_HZ * 1e3, 2)
    return out
