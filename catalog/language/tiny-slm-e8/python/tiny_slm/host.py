# Copyright © 2026 Analog Devices, Inc.
"""The C host reference: the same llm.h forward pass, int8 activations, sampler and fast math
the firmware runs, compiled with the system C compiler on first use and run as a subprocess."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / "weights" / "model.bin"
CONTEXT = 256
EOS_ID = 0

REF_SOURCES = ("python/tiny_slm/ref/slm_ref.c", "arm/llm_cfg.h", "arm/runtime/llm.h", "arm/sample.c",
               "arm/sample.h", "arm/fastmath.c", "arm/fastmath.h")
REF_FLAGS = ("-std=gnu11", "-O2", "-fno-fast-math", "-ffp-contract=off", "-DSLM_FAST_MATH=1",
             "-DLLM_INT8_ACT=1")
BINARY = ROOT / "build" / "slm_ref"


def q16(x: float) -> int:
    """The fixed-point grid the device request carries; the host uses it too, so a seeded run
    draws the same ids on both."""
    return round(x * 65536)


def compile_reference() -> Path:
    sources = [ROOT / s for s in REF_SOURCES]
    if BINARY.exists() and BINARY.stat().st_mtime >= max(s.stat().st_mtime for s in sources):
        return BINARY
    BINARY.parent.mkdir(exist_ok=True)
    cmd = [os.environ.get("CC", "cc"), *REF_FLAGS, str(sources[0]), "-o", str(BINARY), "-lm"]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"building the host reference failed:\n{r.stderr}")
    return BINARY


def generate(prompt_ids: list[int], max_new_tokens: int = 64, temperature: float = 0.0, top_k: int = 0,
             top_p: float = 1.0, seed: int = 42, stop_at_eos: bool = True) -> dict:
    """Continue `prompt_ids`. Returns ids (the generated ids; the end-of-text id is the last one
    when the run stopped on it), reason (eos, max_tokens or context), top1 and gap (the leading
    logit and its margin over the runner-up, per generated token)."""
    if not 1 <= len(prompt_ids) < CONTEXT:
        raise ValueError(f"prompt is {len(prompt_ids)} tokens; 1 to {CONTEXT - 1} fit the context")
    max_new = max(1, min(int(max_new_tokens), CONTEXT - len(prompt_ids)))
    cmd = [str(compile_reference()), str(MODEL), "--max-new", str(max_new),
           "--temperature", repr(q16(temperature) / 65536), "--top-k", str(top_k),
           "--top-p", repr(min(65536, q16(top_p)) / 65536), "--seed", str(seed & 0xFFFFFFFF)]
    if not stop_at_eos:
        cmd.append("--no-stop")
    cmd += ["--", *map(str, prompt_ids)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    ids, top1, gap, reason = [], [], [], None
    for line in r.stdout.splitlines():
        parts = line.split()
        if parts and parts[0] == "T":
            ids.append(int(parts[1]))
            top1.append(float(parts[4]))
            gap.append(float(parts[5]))
        elif parts and parts[0] == "DONE":
            reason = parts[1]
    if r.returncode != 0 or reason is None:
        raise RuntimeError(r.stderr.strip() or "the host reference exited early")
    if reason == "max_tokens" and max_new < max_new_tokens:
        reason = "context"
    return {"ids": ids, "reason": reason, "top1": top1, "gap": gap}
