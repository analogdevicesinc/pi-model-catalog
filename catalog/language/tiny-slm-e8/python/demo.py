# Copyright © 2026 Analog Devices, Inc.
"""TinyStories SLM on the laptop: the C host reference over weights/model.bin.

The host reference is the firmware's own forward pass (the vendored llm.h with int8
activations, the sampler and the polynomial expf/erff), compiled with the system C
compiler on first use. The prompt is tokenized on the host, as it is for the board.

Usage:
    python demo.py                           # ../input/prompt_story.txt, 64 new tokens, greedy
    python demo.py ../input/prompt_cat.txt
    python demo.py --text "The little dog found a ball" --max-new-tokens 96 \\
        --temperature 0.8 --top-k 40 --seed 3
    python demo.py --json                    # the result as one JSON record

Every result carries `ai_generated: true`: the completion is text the model generated.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_PKG = Path(__file__).resolve().parent
DEFAULT_INPUT = ROOT / "input" / "prompt_story.txt"
DEFAULT_MAX_NEW_TOKENS = 64
# The machine-readable mark on every result: the completion is AI-generated text.
AI_GENERATED = True


def _pkg():
    """The tiny_slm package, with its import path asserted on every call: the suite loads this
    file under a synthetic module name and takes python/ off sys.path again afterwards."""
    if str(_PKG) not in sys.path:
        sys.path.insert(0, str(_PKG))
    from tiny_slm import board_io, host

    return board_io, host


def infer(
    input_path: str | Path | None = None,
    text: str | None = None,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    temperature: float = 0.0,
    top_k: int = 0,
    top_p: float = 1.0,
    seed: int = 42,
    stop_at_eos: bool = True,
) -> dict:
    """Continue one prompt; greedy unless `temperature` is above zero.

    The prompt is `text`, or else the text of `input_path`. Returns `input` (the path, or None
    for inline text), `prompt`, `prompt_ids`, `ids` (the generated ids; the end-of-text id is
    the last one when the run stopped on it), `completion` (their text), `reason` (eos,
    max_tokens or context), `wallclock_s` (the host reference's run time) and `ai_generated`
    (always true: the completion is AI-generated).
    """
    board_io, host = _pkg()
    if text is None:
        input_path = Path(input_path or DEFAULT_INPUT)
        text = input_path.read_text().strip()
    else:
        input_path = None
    prompt_ids = board_io.tokenizer().encode(text).ids
    t0 = time.perf_counter()
    gen = host.generate(prompt_ids, max_new_tokens, temperature, top_k, top_p, seed, stop_at_eos)
    wallclock = time.perf_counter() - t0
    return {
        "input": input_path,
        "prompt": text,
        "prompt_ids": prompt_ids,
        "ids": gen["ids"],
        "completion": board_io.text(gen["ids"]),
        "ai_generated": AI_GENERATED,
        "reason": gen["reason"],
        "wallclock_s": wallclock,
    }


def summarize(raw: dict) -> dict:
    """The short answer: the prompt, the continuation, how many tokens and why it stopped."""
    return {
        "input": str(raw["input"]) if raw["input"] else "(inline text)",
        "prompt": raw["prompt"],
        "prompt_tokens": len(raw["prompt_ids"]),
        "completion": raw["completion"],
        "ai_generated": AI_GENERATED,
        "num_new_tokens": len(raw["ids"]),
        "reason": raw["reason"],
        "wallclock_s": round(raw["wallclock_s"], 4),
    }


def run(
    input_path: str | Path | None = None,
    text: str | None = None,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    temperature: float = 0.0,
    top_k: int = 0,
    top_p: float = 1.0,
    seed: int = 42,
    stop_at_eos: bool = True,
) -> dict:
    """Continue one prompt and return the short answer."""
    return summarize(infer(input_path, text, max_new_tokens, temperature, top_k, top_p, seed, stop_at_eos))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("input", nargs="?", default=None, help="prompt file (default: ../input/prompt_story.txt)")
    ap.add_argument("--text", help="prompt text, instead of a file")
    ap.add_argument("--max-new-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS)
    ap.add_argument("--temperature", type=float, default=0.0, help="0 is greedy")
    ap.add_argument("--top-k", type=int, default=0)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--json", action="store_true", help="print the result as one JSON record")
    a = ap.parse_args()
    r = run(a.input, a.text, a.max_new_tokens, a.temperature, a.top_k, a.top_p, a.seed)
    if a.json:
        print(json.dumps(r))
        return 0
    print(f"input:       {Path(r['input']).name if a.text is None else r['input']}")
    print(f"prompt:      {r['prompt']}")
    print(f"new_tokens:  {r['num_new_tokens']} ({r['reason']})")
    print("completion:  " + r["completion"].strip().replace("\n", "\n" + " " * 13))
    print(f"ai_generated: {str(r['ai_generated']).lower()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
