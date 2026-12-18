#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Analog Devices, Inc.
"""Run a catalog model on an Alif DK-E8 as native firmware.

    python boards/alif-e8/run.py audio/ds-cnn-s [input-file]
    python boards/alif-e8/run.py audio/ds-cnn-s --npu u55   # after build.py --npu u55

The entry's prebuilt image (arm/prebuilt/<entry>_alif-e8.elf) holds the
entry's own C front end and post-processing, the ExecuTorch runtime with the
Ethos-U delegate, and the entry's Ethos-U85 program. This script loads it into
the M55-HP's TCM and SRAM over J-Link, writes the input samples, starts it and
prints the answer the board computed. Nothing is written to MRAM; the board's
own boot image runs again when the script finishes.

Needs: Python 3.10+, pylink-square, a SEGGER J-Link driver (set JLINK_LIB to
libjlinkarm if it is not installed in the default place), and Pillow only for
image inputs. Build the image from source with build.py next to this file.

An entry whose image keeps files in the board's external PSRAM (the sidecar's
`psram` list, such as a language model's weights) has them staged by this
script when the board does not hold them yet: once per power cycle, at about
0.16 MB/s over the J-Link. An entry whose input or output needs host-side work the
firmware does not do (a tokenizer) names a module in its sidecar's
`run.codec`, a file in the entry with encode(path, run) -> (bytes, note) and
decode(output, result, run) -> dict; this script calls it.

`--npu u55` runs the entry's Ethos-U55-256 program on the M55-HP's core-local
Ethos-U55-256. No such image ships: `build.py <entry> --npu u55` writes it to
the entry's arm/build/alif-e8-u55/, where this script looks for it (`--image`
names another sidecar).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import statistics
import struct
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CATALOG = HERE.parents[1] / "catalog"   # boards/alif-e8 -> the repository root
sys.path.insert(0, str(HERE))

import e8link  # noqa: E402
import prescale  # noqa: E402

NPUS = {"u85": "Ethos-U85-256", "u55": "Ethos-U55-256"}
SUFFIX = {"u85": "", "u55": "-u55"}
CLOCK_HZ = 400_000_000


def entries_with_images() -> list[str]:
    return sorted(str(p.parent.parent.parent.relative_to(CATALOG))
                  for p in CATALOG.glob("*/*/arm/prebuilt/*_alif-e8.elf"))


def load_entry(entry: str, npu: str = "u85", image: Path | None = None) -> tuple[Path, Path, dict]:
    entry = entry.strip("/")
    if entry.startswith("catalog/"):
        entry = entry[len("catalog/"):]
    edir = CATALOG / entry
    slug = entry.split("/")[-1]
    stem = f"{slug}_alif-e8{SUFFIX[npu]}"
    where = edir / "arm" / ("prebuilt" if npu == "u85" else "build/alif-e8-u55")
    side = image.with_suffix(".json") if image else where / f"{stem}.json"
    elf = side.with_suffix(".elf")
    have = ", ".join(entries_with_images()) or "none"
    if not (edir / "metadata.yaml").is_file():
        raise SystemExit(f"no catalog entry {entry}. Entries with a DK-E8 image: {have}")
    if not side.exists() or not elf.exists():
        if npu != "u85":
            raise SystemExit(f"{entry} has no {NPUS[npu]} image at {elf}. Build it first: "
                             f"python3 boards/alif-e8/build.py {entry} --npu {npu}")
        raise SystemExit(f"{entry} has no DK-E8 image (no arm/prebuilt/{elf.name}). "
                         f"Entries with a DK-E8 image: {have}")
    s = json.loads(side.read_text())
    if s.get("npu", "u85") != npu:
        raise SystemExit(f"{elf.name} is built for the {s.get('npu', 'u85')} NPU, not {npu}")
    return edir, elf, s


def load_codec(edir: Path, run_cfg: dict):
    """The entry's input/output module named by the sidecar's run.codec, or None."""
    rel = run_cfg.get("codec")
    if not rel:
        return None
    path = edir / rel
    spec = importlib.util.spec_from_file_location(f"e8codec_{edir.name.replace('-', '_')}", path)
    mod = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(mod)
    except ImportError as e:
        raise SystemExit(f"{rel} needs {e.name}: pip install -r {edir.relative_to(CATALOG.parent)}/python/"
                         "requirements.txt") from None
    return mod


def stage_progress(done: int, total: int) -> None:
    end = "\n" if done >= total else ""
    print(f"\rpsram       staging {done:,} of {total:,} B ({100 * done // max(total, 1)}%)", end=end,
          file=sys.stderr, flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="Run a catalog model on a DK-E8 as native firmware.")
    ap.add_argument("entry", help="catalog entry, for example audio/ds-cnn-s")
    ap.add_argument("input", nargs="?", type=Path, help="input file (default: the entry's bundled sample)")
    ap.add_argument("--npu", default="u85", choices=sorted(NPUS),
                    help="u85 (default): the shipped Ethos-U85-256 image; u55: the Ethos-U55-256 image build.py "
                         "--npu u55 wrote")
    ap.add_argument("--image", type=Path, help="the image's sidecar or .elf, instead of the default location")
    ap.add_argument("--serial", type=int, default=int(os.environ.get("JLINK_SERIAL", "0")) or None,
                    help="J-Link serial number (default: $JLINK_SERIAL or the only probe)")
    ap.add_argument("--jlink-lib", default=e8link.default_jlink_lib(), help="path to libjlinkarm (default: $JLINK_LIB)")
    ap.add_argument("--out", type=Path, help="where to write audio output (default: <input>_e8.wav next to the input file)")
    ap.add_argument("--timeout", type=float, help="seconds to wait for the board")
    ap.add_argument("--no-reset", action="store_true",
                    help="halt the core instead of resetting it, before and after the run (for kits where a "
                         "debug reset is not safe; reset the board yourself afterwards)")
    ap.add_argument("--warm-calls", type=int, metavar="N",
                    help="times the image repeats its first call to time it warm (default: the image's own, "
                         "10; 0: none)")
    ap.add_argument("--no-prescale", action="store_true",
                    help="send an image input as it is, instead of resizing it on the host to the size the "
                         "entry's C code resizes it to")
    ap.add_argument("--json", action="store_true", help="print one JSON record instead of text")
    a = ap.parse_args()

    edir, elf, side = load_entry(a.entry, a.npu, a.image.resolve() if a.image else None)
    pte = edir / side["pte"]
    image_sha = e8link.sha256_file(elf)
    if image_sha != side["image_sha256"]:
        raise SystemExit(f"{elf.name} does not match its sidecar (sha256 {image_sha[:12]} vs {side['image_sha256'][:12]})")
    pte_sha = e8link.sha256_file(pte)
    if pte_sha != side["pte_sha256"]:
        raise SystemExit(f"{pte.name} is not the program {elf.name} was built with")
    for r in side.get("psram", []):
        f = edir / r["file"]
        if not f.is_file() or e8link.sha256_file(f) != r["sha256"]:
            raise SystemExit(f"{r['file']} is not the file {elf.name} was built to keep in PSRAM"
                             + (" (a git-lfs pointer? run `git lfs pull`)" if f.is_file() and f.stat().st_size < 200 else ""))
    run_cfg = side["run"]
    codec = load_codec(edir, run_cfg)
    inp_path = a.input or (edir / run_cfg["default_input"])
    if not inp_path.is_file():
        raise SystemExit(f"input file not found: {inp_path}")
    try:
        if codec:
            data, note = codec.encode(inp_path, run_cfg)
            inp = e8link.Input(inp_path, e8link.IN_BYTES, data, note=note)
        else:
            inp = e8link.read_input(inp_path, run_cfg["input_kind"], run_cfg.get("sample_rate", 16000),
                                    columns=run_cfg.get("columns"), npz_key=run_cfg.get("npz_key"),
                                    channels=run_cfg.get("channels"))
        # An image the entry's C code would shrink is shrunk here instead, exactly
        # as the C code does it, so a photo larger than the input room still runs.
        inp, pre = prescale.prepare(inp, run_cfg, enabled=not a.no_prescale)
        with e8link.Board(serial=a.serial, lib=a.jlink_lib, device=side["target"]["jlink_device"]) as board:
            rr = e8link.run_image(board, side, elf, inp, timeout_s=a.timeout or run_cfg.get("timeout_s", 30),
                                  reset=not a.no_reset, warm_calls=a.warm_calls, entry_dir=edir,
                                  progress=stage_progress)
    except (e8link.BoardError, ValueError) as e:
        raise SystemExit(f"error: {e}") from None

    mb, res = rr.mailbox, rr.result
    pte_crc_host = e8link.file_crc32(pte)
    crc_ok = mb["pte_crc32"] == pte_crc_host
    out_path = None
    out_samples = 0
    if rr.output and mb["out_format"] == e8link.OUT_PCM16:
        # The image reports how many output samples precede the one aligned with
        # input sample 0 (its fixed latency); the file keeps the input's span.
        lead = mb["out_lead"]
        frames = len(inp.data) // 2 // max(1, inp.width if inp.fmt == e8link.IN_PCM16 else 1)
        # An entry whose output rate differs from its input's (bandwidth
        # extension) names it; the span stays the input's duration.
        out_rate = int(run_cfg.get("output_rate") or inp.rate)
        frames = frames * out_rate // inp.rate
        pcm = rr.output[2 * lead:2 * (lead + frames)]
        out_samples = len(pcm) // 2
        out_path = a.out or inp_path.with_name(f"{inp_path.stem}_e8.wav")
        e8link.write_wav(out_path, pcm, out_rate)

    out_values = out_text = None
    if rr.output and mb["out_format"] == e8link.OUT_F32:
        n = len(rr.output) // 4
        out_values = [round(v, 7) for v in struct.unpack(f"<{n}f", rr.output[:4 * n])]
    elif rr.output and mb["out_format"] == e8link.OUT_TEXT:
        out_text = prescale.map_output(rr.output.decode("utf-8", "replace"), pre)
    decoded = None
    if codec and res.get("status") == "ok":
        decoded = codec.decode(rr.output, res, run_cfg)
        out_text = decoded.get("text", out_text)

    psram = []
    for i, r in enumerate(side.get("psram", [])):
        dev = (rr.psram.get("crc32_device") or [None] * (i + 1))[i]
        psram.append({"file": r["file"], "bytes": r["bytes"], "crc32": r["crc32"], "crc32_device": dev,
                      "matches": dev == r["crc32"]})
    psram_ok = all(p["matches"] for p in psram)

    cycles = rr.cycles_log
    # A program split into several Ethos-U delegates makes one NPU call per
    # delegate per inference: report the sum over one inference, not one call.
    delegates = max(1, int(side.get("program", {}).get("ethosu_delegates") or 1))
    inferences = mb["npu_invocations"] // delegates if mb["npu_invocations"] >= delegates else 0
    per_inference = mb["npu_cycles_total"] // inferences if delegates > 1 and inferences else None
    record = {
        "entry": side["entry"],
        "status": res.get("status"),
        "answer": res.get("answer"),
        "result": res,
        "input": str(inp_path),
        "input_sha256": inp.sha256,
        "prescale": prescale.record(pre),
        "image": elf.name,
        "image_sha256": image_sha,
        "pte": side["pte"],
        "pte_sha256": pte_sha,
        "pte_crc32_device": f"0x{mb['pte_crc32']:08x}",
        "pte_crc32_host": f"0x{pte_crc_host:08x}",
        "pte_on_device_matches": crc_ok,
        "npu": NPUS[a.npu],
        "npu_key": a.npu,
        "npu_calls": mb["npu_invocations"],
        "npu_cycles_last": mb["npu_cycles_last"],
        "npu_cycles_p50": int(statistics.median(cycles)) if cycles else None,
        "npu_cycles_min": mb["npu_cycles_min"],
        "npu_cycles_max": mb["npu_cycles_max"],
        "npu_cycles_total": mb["npu_cycles_total"],
        "npu_delegates": delegates,
        "npu_cycles_per_inference": per_inference,
        "npu_active_last": mb["npu_active_last"],
        "mac_active_last": mb["mac_active_last"],
        "npu_active_total": mb["npu_active_total"],
        "mac_active_total": mb["mac_active_total"],
        "npu_active_per_inference": mb["npu_active_total"] // inferences if inferences else None,
        "mac_active_per_inference": mb["mac_active_total"] // inferences if inferences else None,
        "exec_calls": mb["exec_calls"],
        "exec_cycles_last": mb["exec_cycles_last"],
        "exec_cycles_p50": int(statistics.median(rr.exec_log)) if rr.exec_log else None,
        "exec_cycles_min": mb["exec_cycles_min"],
        "exec_cycles_max": mb["exec_cycles_max"],
        "exec_cycles_total": mb["exec_cycles_total"],
        # The first call of the run (cold: on the caches the app's set_input calls
        # left), then the same call repeated on the same input (warm); the warm
        # median is the steady-state cost of a call.
        "exec_cold_cycles": mb["exec_cold_cycles"] or None,
        "exec_warm_calls": mb["warm_calls"],
        "exec_warm_cycles_p50": mb["warm_cycles_p50"] if mb["warm_calls"] else None,
        "exec_warm_cycles_min": mb["warm_cycles_min"] if mb["warm_calls"] else None,
        "exec_warm_cycles_max": mb["warm_cycles_max"] if mb["warm_calls"] else None,
        "warm_npu_calls": mb["warm_npu_calls"],
        "warm_npu_cycles_per_call": (mb["warm_npu_cycles_total"] // mb["warm_calls"]) if mb["warm_calls"] else None,
        "timing": e8link.timing_flags(mb["timing"]),
        "cpu_cycles_total": mb["cpu_cycles_total"],
        "error": e8link.ERRORS.get(mb["error"], str(mb["error"])),
        "error_detail": mb["et_error"],
        "fault_pc": f"0x{mb['fault_pc']:08x}" if mb["fault_pc"] else None,
        "output": str(out_path) if out_path else None,
        "output_lead_samples": mb["out_lead"],
        "output_samples": out_samples,
        "output_values": out_values,
        "output_text": out_text,
        "decoded": {k: v for k, v in decoded.items() if k != "text"} if decoded else None,
        "psram": psram or None,
        "psram_staging": rr.psram.get("staging"),
        "psram_on_device_matches": psram_ok if psram else None,
        "memory_map": side.get("memory_map", "zoneAB"),
        "jlink_serial": rr.serial,
        "jlink_dll": rr.dll_version,
        "jlink_device": rr.jlink_device,
        "seconds": round(rr.seconds, 3),
        "log": mb["log"],
    }
    if a.json:
        print(json.dumps(record))
    else:
        ok = record["status"] == "ok" and crc_ok and psram_ok
        print(f"entry       {side['entry']}  on DK-E8 (M55-HP + {NPUS[a.npu]})")
        print(f"input       {inp_path.name}  ({inp.note})")
        if ok:
            extra = {k: v for k, v in res.items() if k not in ("v", "entry", "status", "pte_crc") and not k.startswith(("npu_", "cpu_", "exec_"))}
            print("answer      " + ", ".join(f"{k}={v}" for k, v in extra.items()))
        else:
            print(f"status      {record['status']}  error={record['error']} detail={record['error_detail']}"
                  + (f" pc={record['fault_pc']}" if record["fault_pc"] else ""))
            if not crc_ok:
                print(f"program     device CRC {record['pte_crc32_device']} != file CRC {record['pte_crc32_host']}")
                print("            the program changed in SRAM while the image ran: firmware in the board's MRAM "
                      "(an app on the M55-HE) is writing the shared SRAM. clear_board.py clears it (see README.md)")
        for p in psram:
            how = ("staged in this run, {:.0f} s".format(rr.psram["staging"]["seconds"]) if rr.psram.get("staging")
                   else "already on the board")
            print(f"psram       {p['file']}  {p['bytes']:,} B, {how}"
                  + ("" if p["matches"] else f"; device CRC {p['crc32_device']} != file CRC {p['crc32']}"))
        n = record["npu_calls"]
        if n and per_inference is not None:
            print(f"npu         {n} call(s) to {delegates} delegates, {inferences} inference(s), "
                  f"{per_inference} cycles per inference, {per_inference / CLOCK_HZ * 1e6:.1f} us at 400 MHz")
        elif n:
            per = record["npu_cycles_p50"] or record["npu_cycles_last"]
            print(f"npu         {n} call(s), {per} cycles per call (median), {per / CLOCK_HZ * 1e6:.1f} us at 400 MHz")
        warm = record["exec_warm_cycles_p50"]
        if warm:
            cold = record["exec_cold_cycles"]
            print(f"whole call  {warm} CPU cycles per call warm (median of {record['exec_warm_calls']} repeats of "
                  f"the first call), {warm / CLOCK_HZ * 1e6:.1f} us at 400 MHz; first call cold {cold} cycles, "
                  f"{cold / CLOCK_HZ * 1e6:.1f} us; NPU and Cortex-M55 work together")
            if "same_output" not in record["timing"]:
                print(f"            the repeats stopped early ({', '.join(record['timing'])})")
        elif record["exec_calls"]:
            per = record["exec_cycles_p50"] or record["exec_cycles_last"]
            print(f"whole call  {record['exec_calls']} call(s), {per} CPU cycles per call (median), "
                  f"{per / CLOCK_HZ * 1e6:.1f} us at 400 MHz, NPU and Cortex-M55 work together"
                  + (f" (not repeated: {', '.join(t for t in record['timing'] if t != 'warm')})"
                     if [t for t in record["timing"] if t != "warm"] else ""))
        print(f"cpu         {record['cpu_cycles_total']} cycles start to finish")
        if out_path:
            print(f"output      {out_path}  ({out_samples} samples, {mb['out_lead']}-sample latency removed)")
        if out_values is not None:
            head = ", ".join(f"{v:.4g}" for v in out_values[:8])
            print(f"output      {len(out_values)} values: {head}{', ...' if len(out_values) > 8 else ''}")
        if out_text is not None:
            shown = (out_text[:400] if decoded is None else out_text).rstrip("\n")
            print("output      " + shown.replace("\n", "\n" + " " * 12))
        if decoded:
            extra = {k: v for k, v in decoded.items() if k != "text" and not isinstance(v, (list, dict))}
            if extra:
                print("            " + ", ".join(f"{k}={v}" for k, v in extra.items()))
        print(f"firmware    {elf.name} sha256 {image_sha[:16]}  program {pte.name} sha256 {pte_sha[:16]}")
        print(f"probe       J-Link {rr.serial}")
        if not ok:
            print("log:\n" + record["log"])
            return 1
    return 0 if record["status"] == "ok" and crc_ok and psram_ok else 1


if __name__ == "__main__":
    sys.exit(main())
