"""whisper-tiny.en's tokenizer in the standard library: byte-level BPE (GPT-2's) over the files in
weights/hf/tokenizer.json (openai/whisper-tiny.en's). 50,257 base entries plus 1,607 added special
tokens make the 51,864-row vocabulary the decoder emits into.

    from whisper_tiny_e8 import tokenizer
    tok = tokenizer.load()
    tok.decode([50257, 50362, 18435, 13], skip_special=True)   # ' Hello.'

Decode is exact: id, token string, bytes through the GPT-2 byte decoder, then UTF-8 with
errors="replace", because a window can end inside a multi-byte character. Encode uses the GPT-2
pre-tokenizer pattern with the two Unicode-property classes written for `re`; it is used for
round trips, while transcription only ever decodes.
"""
from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

DEFAULT_FILE = Path(__file__).resolve().parents[2] / "weights" / "hf" / "tokenizer.json"

PAT = re.compile(r"""'s|'t|'re|'ve|'m|'ll|'d| ?[^\W\d_]+| ?\d+| ?[^\s\w]+|\s+(?!\S)|\s+""",
                 re.UNICODE)


@lru_cache(maxsize=1)
def _byte_encoder() -> dict[int, str]:
    """GPT-2's reversible byte to unicode map. Printable ASCII and Latin-1 keep their own codepoint;
    every other byte moves to U+0100 and up, so no BPE token holds a literal space or control byte."""
    bs = (list(range(ord("!"), ord("~") + 1)) + list(range(ord("\xa1"), ord("\xac") + 1))
          + list(range(ord("\xae"), ord("\xff") + 1)))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs)))


class WhisperTokenizer:
    def __init__(self, path: str | Path | None = None):
        f = Path(path) if path else DEFAULT_FILE
        if not f.is_file():
            raise FileNotFoundError(f"{f} is missing; run `git lfs pull`")
        self.path = f
        j = json.loads(f.read_text(encoding="utf-8"))
        vocab = j["model"]["vocab"]
        added = {a["content"]: a["id"] for a in j["added_tokens"] if a["content"] not in vocab}
        self.base_size = len(vocab)
        self.added = dict(added)
        self.encoder = dict(vocab)
        self.encoder.update(added)
        self.decoder = {v: k for k, v in self.encoder.items()}
        merges = j["model"]["merges"]
        self.ranks = {(tuple(m.split()) if isinstance(m, str) else tuple(m)): i
                      for i, m in enumerate(merges)}
        self.byte_encoder = _byte_encoder()
        self.byte_decoder = {v: k for k, v in self.byte_encoder.items()}
        self._cache: dict[str, list[str]] = {}

    @property
    def vocab_size(self) -> int:
        return len(self.encoder)

    def is_special(self, tid: int) -> bool:
        return self.decoder.get(int(tid), "").startswith("<|")

    def token(self, tid: int) -> str | None:
        return self.decoder.get(int(tid))

    def decode(self, ids, skip_special: bool = True) -> str:
        """ids to text. An id outside the vocabulary becomes <|unk:NNNNN|> rather than vanishing,
        so an out-of-range id from a device stays visible in the transcript."""
        buf = bytearray()
        out: list[str] = []
        for tid in ids:
            tok = self.decoder.get(int(tid))
            if tok is None:
                if buf:
                    out.append(buf.decode("utf-8", errors="replace"))
                    buf = bytearray()
                out.append(f"<|unk:{int(tid)}|>")
                continue
            if tok.startswith("<|") and tok.endswith("|>"):
                if buf:
                    out.append(buf.decode("utf-8", errors="replace"))
                    buf = bytearray()
                if not skip_special:
                    out.append(tok)
                continue
            buf += bytes(self.byte_decoder[ch] for ch in tok)
        if buf:
            out.append(buf.decode("utf-8", errors="replace"))
        return "".join(out)

    def _bpe(self, word: str) -> list[str]:
        if word in self._cache:
            return self._cache[word]
        parts = list(word)
        while len(parts) > 1:
            best, best_rank = None, None
            for i in range(len(parts) - 1):
                r = self.ranks.get((parts[i], parts[i + 1]))
                if r is not None and (best_rank is None or r < best_rank):
                    best, best_rank = i, r
            if best is None:
                break
            parts[best:best + 2] = [parts[best] + parts[best + 1]]
        self._cache[word] = parts
        return parts

    def encode(self, text: str, allow_unknown: bool = False) -> list[int]:
        ids: list[int] = []
        for piece in PAT.findall(text):
            word = "".join(self.byte_encoder[b] for b in piece.encode("utf-8"))
            for tok in self._bpe(word):
                tid = self.encoder.get(tok)
                if tid is None:
                    if not allow_unknown:
                        raise KeyError(f"BPE produced {tok!r}, which is not in the vocabulary")
                    continue
                ids.append(tid)
        return ids


@lru_cache(maxsize=1)
def load(path: str | Path | None = None) -> WhisperTokenizer:
    """The tokenizer, built once per process (four dicts of 51,864 entries) and never mutated."""
    return WhisperTokenizer(path)
