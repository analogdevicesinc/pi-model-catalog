#!/usr/bin/env python3
# Copyright © 2026 Analog Devices, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Release test for the catalog's DK-E8 firmware images.

    python3 test_catalog.py                          # every entry with a prebuilt image, its sample inputs
    python3 test_catalog.py --static-only            # file checks only, no board needed
    python3 test_catalog.py -e audio/ds-cnn-s --inputs all
    python3 test_catalog.py --record expected.json   # write the board's answers as golden values
    python3 test_catalog.py --expect expected.json   # check against them
    python3 test_catalog.py --root path/to/release   # test a release from outside it

For every catalog entry that ships arm/prebuilt/<entry>_alif-e8.elf the test

  static  checks the image and its program against the sidecar (sha256), that
          the ELF parses and every segment, the mailbox and the input lie in the
          sidecar's memory map, and that metadata.yaml names the image;
  board   loads the image into the Cortex-M55-HP's TCM and SRAM over J-Link
          (boards/alif-e8/e8link.py, nothing is written to MRAM), stages the
          files an image keeps in the board's PSRAM when the board does not hold
          them yet, runs it on each input and checks that it finished with
          status ok and no fault, that the program the board ran has the shipped
          .pte's CRC-32 (and each PSRAM file its file's), that the NPU ran, that the warm repeats wrote the first call's outputs bit for bit,
          and that the answer matches the expected one. On an input other than
          the default, an app that answers without calling the model (its own
          gate turned the input away) makes the case a skip, reported as gated.

Expected answers come from a golden file (--expect, a hard check) and from the
sample descriptions in metadata.yaml ("The checkpoint returns 'yes' at 1.0000").
Those describe the fp32 checkpoint on the laptop, not the int8 program on the
board, so a mismatch is a warning unless --strict. The whole-call cycle count is
compared with the metadata.yaml figure the same way.

Needs Python 3.10+, and for the board checks pylink-square and the SEGGER
J-Link software (JLINK_LIB / --jlink-lib when it is not in the default place);
image inputs need Pillow. The requirements.txt beside this file installs them.
Exit status 0 when nothing failed, 1 when a case failed, 130 when interrupted.
"""
from __future__ import annotations

import argparse
import fnmatch
import importlib.util
import json
import os
import re
import sys
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

# The release under test and its board tools; set by load_release().
ROOT: Path = Path.cwd()
e8run = e8link = None

PASS, WARN, SKIP, FAIL = "pass", "warn", "skip", "fail"
RANK = {PASS: 0, SKIP: 1, WARN: 2, FAIL: 3}

# What each input kind reads (e8link.read_input), for --inputs all.
INPUT_SUFFIXES = {
    "pcm16": {".wav", ".raw", ".pcm"},
    "rgb888": {".png", ".jpg", ".jpeg", ".bmp", ".ppm", ".gif", ".tif", ".tiff", ".webp"},
    "f32": {".npy", ".npz", ".csv", ".f32"},
    "bytes": None,
}
# Result-line members every image writes; the rest are the entry's answer.
STANDARD_KEYS = ("v", "entry", "status", "pte_crc")
STANDARD_PREFIXES = ("npu_", "cpu_", "exec_")
NPU_META = {"u85": "ethos-u85-256", "u55": "ethos-u55-256"}


def find_root(given: Path | None) -> Path:
    """--root, else this script's folder or the working directory, whichever is a release."""
    for cand in ([given] if given else [Path(__file__).resolve().parent, Path.cwd()]):
        if (cand / "boards" / "alif-e8" / "run.py").is_file() and (cand / "catalog").is_dir():
            return cand.resolve()
    raise SystemExit(f"{given or 'neither this folder nor the working directory'} is not a catalog release "
                     "(no boards/alif-e8/run.py and catalog/); pass --root")


def load_release(root: Path) -> None:
    """Import the release's own boards/alif-e8/run.py and e8link.py. run.py puts
    its folder on sys.path and imports e8link; load it by path so its generic
    module name cannot clash with anything else called "run"."""
    global ROOT, e8run, e8link
    ROOT = root
    spec = importlib.util.spec_from_file_location("e8_run", root / "boards" / "alif-e8" / "run.py")
    e8run = importlib.util.module_from_spec(spec)
    sys.modules["e8_run"] = e8run
    spec.loader.exec_module(e8run)
    e8link = e8run.e8link


@dataclass
class Check:
    name: str
    status: str
    detail: str = ""


@dataclass
class Case:
    entry: str
    kind: str                   # "static" or "board"
    input: str = ""
    checks: list[Check] = field(default_factory=list)
    record: dict = field(default_factory=dict)
    seconds: float = 0.0

    def add(self, name: str, status: str, detail: str = "") -> None:
        self.checks.append(Check(name, status, detail))

    def expect(self, name: str, ok: bool, detail: str = "", soft: bool = False) -> bool:
        self.add(name, PASS if ok else (WARN if soft else FAIL), "" if ok else detail)
        return ok

    @property
    def status(self) -> str:
        return max((c.status for c in self.checks), key=RANK.get, default=SKIP)

    @property
    def name(self) -> str:
        return f"{self.entry} [{self.kind}]" + (f" {self.input}" if self.input else "")


# ---- metadata.yaml ----------------------------------------------------------------

def _yaml_list(text: str, key: str) -> list[str]:
    """The raw items of a top-level YAML block list `key:` (no PyYAML needed)."""
    m = re.search(rf"^{re.escape(key)}:[ \t]*\n((?:[ \t-].*\n?|[ \t]*\n)*)", text, re.M)
    if not m:
        return []
    return [i for i in re.split(r"^- ", m.group(1), flags=re.M) if i.strip()]


def _yaml_field(item: str, key: str) -> str | None:
    m = re.search(rf"^[ \t]*{re.escape(key)}:[ \t]*(.*)$", item, re.M)
    return m.group(1).strip().strip("'\"") if m else None


def _flow_field(item: str, key: str) -> str | None:
    """One value from a YAML flow mapping such as {filename: x, description: 'a, b'}."""
    m = re.search(rf"""[{{,][ \t]*{re.escape(key)}:[ \t]*('(?:[^']|'')*'|"(?:[^"\\]|\\.)*"|[^,}}]*)""", item)
    if not m:
        return None
    v = m.group(1).strip()
    if v[:1] == "'" and v[-1:] == "'":
        return v[1:-1].replace("''", "'")
    if v[:1] == '"' and v[-1:] == '"':
        return v[1:-1].replace('\\"', '"')
    return v


def _read_split(edir: Path, text: str) -> dict:
    """read_metadata for a format: 3 entry, whose metadata is split by writer:
    samples stay in metadata.yaml, the board image is artifacts.yaml
    board_images, and measured whole calls are performance.yaml latency rows."""
    art_p, perf_p = edir / "artifacts.yaml", edir / "performance.yaml"
    art = art_p.read_text() if art_p.is_file() else ""
    perf = perf_p.read_text() if perf_p.is_file() else ""
    try:
        import yaml
        m = yaml.safe_load(text) or {}
        a = yaml.safe_load(art) or {}
        p = yaml.safe_load(perf) or {}
        samples = [(s.get("filename"), str(s.get("description", ""))) for s in m.get("samples") or []
                   if isinstance(s, dict)]
        image = next((b.get("image") for b in a.get("board_images") or []
                      if isinstance(b, dict) and b.get("board") == "alif-e8"), None)
        rows = [(r.get("device"), r.get("scope"), r.get("npu"), (r.get("cycles") or {}).get("call"))
                for r in p.get("latency") or [] if isinstance(r, dict)]
    except ImportError:
        samples = []
        for it in _yaml_list(text, "samples"):
            if it.lstrip().startswith("{"):
                # A format: 3 sample is a one-line flow mapping: {filename: x, label: y, description: '...'}
                samples.append((_flow_field(it, "filename"), _flow_field(it, "description") or ""))
                continue
            d = re.search(r"^[ \t]*description:[ \t]*(.*?)(?=^[ \t]*\w+:|\Z)", it, re.M | re.S)
            samples.append((_yaml_field(it, "filename"), " ".join(d.group(1).split()) if d else ""))
        image = next((_yaml_field(it, "image") for it in _yaml_list(art, "board_images")
                      if _yaml_field(it, "board") == "alif-e8"), None)
        rows = []
        for it in _yaml_list(perf, "latency"):
            c = re.search(r"\bcall:[ \t]*(\d+)", it)
            rows.append((_yaml_field(it, "device"), _yaml_field(it, "scope"), _yaml_field(it, "npu"),
                         int(c.group(1)) if c else None))
    whole_call = {str(npu): int(call) for dev, scope, npu, call in rows
                  if dev == "alif-e8" and scope == "whole_call" and call}
    return {"samples": [(f, d) for f, d in samples if f], "whole_call": whole_call, "image": image}


def read_metadata(edir: Path) -> dict:
    """The few metadata.yaml facts the test uses: the samples (filename,
    description), the measured whole-call cycles per NPU on alif-e8 and the
    image the boards block names."""
    text = (edir / "metadata.yaml").read_text()
    if re.search(r"^format:[ \t]*3\b", text, re.M):
        return _read_split(edir, text)
    try:
        import yaml
        m = yaml.safe_load(text) or {}
        samples = [(s.get("filename"), str(s.get("description", ""))) for s in m.get("samples") or []]
        perf = [p for p in m.get("performance") or [] if isinstance(p, dict)]
        image = ((m.get("boards") or {}).get("alif-e8") or {}).get("image")
    except ImportError:
        samples = []
        for it in _yaml_list(text, "samples"):
            d = re.search(r"^[ \t]*description:[ \t]*(.*?)(?=^[ \t]*\w+:|\Z)", it, re.M | re.S)
            samples.append((_yaml_field(it, "filename"), " ".join(d.group(1).split()) if d else ""))
        perf = [{k: _yaml_field(it, k) for k in ("hw", "npu", "scope", "call_cycles")}
                for it in _yaml_list(text, "performance")]
        b = re.search(r"^boards:[ \t]*\n(?:[ \t]+.*\n)*?[ \t]+alif-e8:[ \t]*\n(?:[ \t]+.*\n)*?[ \t]+image:[ \t]*(\S+)",
                      text, re.M)
        image = b.group(1).strip("'\"") if b else None
    whole_call = {}
    for p in perf:
        if p.get("hw") == "alif-e8" and p.get("scope") == "whole_call" and p.get("call_cycles"):
            whole_call[str(p.get("npu"))] = int(p["call_cycles"])
    return {"samples": [(f, d) for f, d in samples if f], "whole_call": whole_call, "image": image}


def answer_from_description(desc: str) -> tuple[str, float | None] | None:
    """'The checkpoint returns 'yes' at 1.0000' -> ('yes', 1.0). Accepts the
    YAML-doubled quotes, plain quotes and backticks."""
    m = re.search(r"returns\s+(?:'{1,2}|`|\")([^'`\"]+)(?:'{1,2}|`|\")(?:\s+at\s+([0-9]*\.?[0-9]+))?", desc)
    if not m:
        return None
    return m.group(1), float(m.group(2)) if m.group(2) else None


# ---- discovery and inputs ---------------------------------------------------------------

def find_entries(patterns: list[str] | None) -> list[str]:
    entries = e8run.entries_with_images()
    if patterns:
        pats = [p.strip("/").removeprefix("catalog/") for p in patterns]
        entries = [e for e in entries if any(fnmatch.fnmatch(e, p) for p in pats)]
    return entries


def pick_inputs(edir: Path, side: dict, meta: dict, mode: str) -> list[Path]:
    run_cfg = side["run"]
    found = [edir / run_cfg["default_input"]]
    if mode == "samples":
        found += [edir / "input" / f for f, _ in meta["samples"]]
    elif mode == "all":
        suffixes = INPUT_SUFFIXES.get(run_cfg["input_kind"])
        if suffixes is not None:
            found += sorted(p for p in (edir / "input").glob("*")
                            if p.is_file() and p.suffix.lower() in suffixes and not p.stem.endswith("_e8"))
    return list(dict.fromkeys(found))


def entry_answers(res: dict) -> dict:
    return {k: v for k, v in res.items()
            if k not in STANDARD_KEYS and not k.startswith(STANDARD_PREFIXES)}


# ---- static checks ----------------------------------------------------------------------

def static_case(entry: str, npu: str) -> tuple[Case, tuple | None]:
    case = Case(entry, "static")
    try:
        edir, elf, side = e8run.load_entry(entry, npu)
    except SystemExit as e:
        case.add("image present", SKIP if npu != "u85" else FAIL, str(e))
        return case, None
    case.add("image present", PASS, str(elf.relative_to(ROOT)))
    case.expect("sidecar names entry", side.get("entry") == entry, f"sidecar says {side.get('entry')!r}")

    sha = e8link.sha256_file(elf)
    case.expect("image sha256", sha == side["image_sha256"],
                f"{sha[:16]} != sidecar {side['image_sha256'][:16]}")
    pte = edir / side["pte"]
    if case.expect("program present", pte.is_file(), f"no {side['pte']}"):
        psha = e8link.sha256_file(pte)
        case.expect("program sha256", psha == side["pte_sha256"],
                    f"{psha[:16]} != sidecar {side['pte_sha256'][:16]}")
        if "pte_bytes" in side:
            case.expect("program size", pte.stat().st_size == side["pte_bytes"],
                        f"{pte.stat().st_size} bytes, sidecar says {side['pte_bytes']}")

    try:
        segs, _ = e8link.elf_segments(elf)
        case.expect("ELF has a vector table at 0", any(s.addr == 0 for s in segs))
        mem = side["memory"]
        in_addr = (mem["input_start"] + 63) & ~63
        e8link.check_placement(side, segs, in_addr, mem["input_end"] - in_addr)
        case.add("placement inside memory map", PASS, side.get("memory_map", mem.get("map", "")))
    except (ValueError, KeyError) as e:
        case.add("ELF and placement", FAIL, str(e))

    for r in side.get("psram", []):
        f = edir / r["file"]
        ok = f.is_file() and e8link.sha256_file(f) == r["sha256"]
        case.expect(f"psram file {r['file']}", ok, "missing, or not the file the image was built with")

    default = edir / side["run"]["default_input"]
    case.expect("default input present", default.is_file(), f"no {side['run']['default_input']}")
    meta = read_metadata(edir)
    if npu == "u85":
        want = f"arm/prebuilt/{elf.name}"
        case.expect("metadata names image", meta["image"] == want, f"boards.alif-e8.image is {meta['image']!r}")
    return case, (edir, elf, side, meta)


# ---- board checks -----------------------------------------------------------------------

class Session:
    """One J-Link session, reopened after a probe error."""

    def __init__(self, args, device: str):
        self.args, self.device, self.board = args, device, None

    def get(self):
        if self.board is None:
            self.board = e8link.Board(serial=self.args.serial, lib=self.args.jlink_lib, device=self.device)
        return self.board

    def drop(self):
        if self.board is not None:
            self.board.close()
        self.board = None


def board_case(session: Session, entry: str, loaded: tuple, inp_path: Path, args, golden: dict) -> Case:
    edir, elf, side, meta = loaded
    run_cfg = side["run"]
    timeout = args.timeout or run_cfg.get("timeout_s", 30)
    case = Case(entry, "board", inp_path.name)
    is_default = inp_path == edir / run_cfg["default_input"]
    codec = None
    try:
        codec = e8run.load_codec(edir, run_cfg)
        if codec:
            data, note = codec.encode(inp_path, run_cfg)
            inp = e8link.Input(inp_path, e8link.IN_BYTES, data, note=note)
        else:
            inp = e8link.read_input(inp_path, run_cfg["input_kind"], run_cfg.get("sample_rate", 16000),
                                    columns=run_cfg.get("columns"), npz_key=run_cfg.get("npz_key"),
                                    channels=run_cfg.get("channels"))
    except (ValueError, OSError, SystemExit) as e:   # SystemExit: an image input without Pillow, a codec without its package
        case.add("input readable", FAIL if is_default else SKIP, str(e))
        return case
    # An image the entry's C code would shrink is shrunk on the host, exactly as
    # run.py does it, so a photo larger than the image's input room still runs.
    if not args.no_prescale:
        inp, pre = e8run.prescale.prepare(inp, run_cfg)
        if pre:
            case.add("host resize", PASS, e8run.prescale.describe(pre))

    t0 = time.monotonic()
    try:
        rr = e8link.run_image(session.get(), side, elf, inp, timeout_s=timeout,
                              reset=not args.no_reset, warm_calls=args.warm_calls, entry_dir=edir,
                              progress=e8run.stage_progress)
    except e8link.NeedsSram1 as e:
        case.add("deploy", SKIP, str(e))
        return case
    except e8link.BoardError as e:              # no probe, no J-Link software or no core
        session.drop()
        case.add("deploy", FAIL, str(e))
        case.record["no_board"] = True
        return case
    except (RuntimeError, ValueError) as e:     # a J-Link access failed, or the input does not fit
        session.drop()
        case.add("deploy", FAIL, str(e))
        return case
    finally:
        case.seconds = time.monotonic() - t0
    case.add("deploy", PASS, f"J-Link {rr.serial}, {rr.seconds:.2f} s on the board")

    mb, res = rr.mailbox, rr.result
    case.record = {"result": res, "seconds": round(rr.seconds, 3), "log": mb["log"]}
    case.expect("firmware alive", mb["magic"] == e8link.MAGIC, f"mailbox magic 0x{mb['magic']:08x}")
    case.expect("finished", res.get("status") != "timeout",
                f"no result after {timeout} s, state {res.get('state')}, pc {res.get('pc')}")
    err = e8link.ERRORS.get(mb["error"], str(mb["error"]))
    case.expect("status ok", res.get("status") == "ok",
                f"status {res.get('status')!r}, error {err}, detail {mb['et_error']}")
    case.expect("no fault", not mb["fault_pc"] and mb["error"] != 7, f"cpu fault at pc 0x{mb['fault_pc']:08x}")

    crc = e8link.file_crc32(edir / side["pte"])
    case.expect("program CRC on device", mb["pte_crc32"] == crc,
                f"device 0x{mb['pte_crc32']:08x} != file 0x{crc:08x}")
    for i, r in enumerate(side.get("psram", [])):
        dev = (rr.psram.get("crc32_device") or [None] * (i + 1))[i]
        case.expect(f"psram CRC on device {r['file']}", dev == r["crc32"], f"device {dev} != file {r['crc32']}")
    delegates = int(side.get("program", {}).get("ethosu_delegates") or 0)
    ran = mb["npu_invocations"] >= delegates
    if delegates and not ran and not is_default and res.get("status") == "ok" and entry_answers(res):
        # The app answered without calling the model: its own gate (a signal-quality
        # check, a too-short input, no speech) turned the input away, so the model
        # was not exercised on it. The default input must still run the NPU.
        case.add("NPU ran", SKIP, f"gated: the app answered without calling the model ({entry_answers(res)})")
    elif delegates:
        case.expect("NPU ran", ran, f"{mb['npu_invocations']} NPU call(s) for {delegates} delegate(s)")
    flags = e8link.timing_flags(mb["timing"])
    case.expect("warm repeats deterministic", "output_differed" not in flags,
                f"a warm repeat wrote different outputs (timing flags {flags})")

    answers = entry_answers(res)
    case.record["answers"] = answers
    if res.get("status") != "ok":
        return case
    if codec:
        decoded = codec.decode(rr.output, res, run_cfg)
        case.record["decoded"] = decoded
        if decoded.get("text") is not None:
            answers["text"] = decoded["text"]
    case.expect("answer reported", bool(answers), "the result line has no entry fields")

    # Golden values: equality, floats within --float-tol, min_conf as a floor.
    for k, want in golden.get(entry, {}).get(inp_path.name, {}).items():
        got = res.get(k if k != "min_conf" else "conf")
        if k == "min_conf":
            case.expect("golden min_conf", isinstance(got, (int, float)) and got >= want, f"conf {got} < {want}")
        elif isinstance(want, float) and isinstance(got, (int, float)):
            case.expect(f"golden {k}", abs(got - want) <= args.float_tol,
                        f"{k}={got}, expected {want} +/- {args.float_tol}")
        else:
            case.expect(f"golden {k}", got == want, f"{k}={got!r}, expected {want!r}")

    # What metadata.yaml says the checkpoint returns for this sample.
    desc = next((d for f, d in meta["samples"] if f == inp_path.name), "")
    said = answer_from_description(desc)
    if said and "answer" in res:
        label, conf = said
        case.expect("matches metadata answer", str(res["answer"]) == label,
                    f"board says {res['answer']!r}" + (f" at {res['conf']}" if "conf" in res else "")
                    + f", metadata.yaml says {label!r}" + (f" at {conf}" if conf is not None else ""),
                    soft=not args.strict)

    # Whole-call cycles against the figure metadata.yaml records for the default input.
    ref = meta["whole_call"].get(NPU_META[args.npu])
    if is_default and ref and mb["warm_calls"]:
        got = mb["warm_cycles_p50"]
        dev = (got - ref) / ref
        case.expect("whole call vs metadata", abs(dev) <= args.perf_tol,
                    f"{got:,} cycles warm median, metadata.yaml {ref:,} ({dev:+.1%}, tolerance {args.perf_tol:.0%})",
                    soft=not args.strict)
        case.record["warm_cycles_p50"] = got
    return case


# ---- reports ------------------------------------------------------------------------------

def print_case(case: Case, verbose: bool) -> None:
    ans = case.record.get("answers")
    tail = "  " + ", ".join(f"{k}={v}" for k, v in ans.items()) if ans else ""
    print(f"{case.status.upper()}  {case.name}{tail}")
    for c in case.checks:
        if verbose or c.status in (FAIL, WARN) or (c.status == SKIP and case.status == SKIP):
            print(f"        {c.status:4}  {c.name}" + (f": {c.detail}" if c.detail else ""))
    if case.status == FAIL and case.record.get("log") and verbose:
        print("        board log:\n" + "\n".join("          " + ln for ln in case.record["log"].splitlines()))


def write_junit(path: Path, cases: list[Case]) -> None:
    suite = ET.Element("testsuite", name="catalog-alif-e8", tests=str(len(cases)),
                       failures=str(sum(c.status == FAIL for c in cases)),
                       skipped=str(sum(c.status == SKIP for c in cases)))
    for c in cases:
        tc = ET.SubElement(suite, "testcase", classname=f"{c.entry}.{c.kind}", name=c.input or c.kind,
                           time=f"{c.seconds:.3f}")
        bad = [f"{k.name}: {k.detail}" for k in c.checks if k.status == FAIL]
        if bad:
            ET.SubElement(tc, "failure", message=bad[0]).text = "\n".join(bad) + "\n\n" + c.record.get("log", "")
        elif c.status == SKIP:
            ET.SubElement(tc, "skipped", message="; ".join(k.detail for k in c.checks if k.status == SKIP))
        warns = [f"{k.name}: {k.detail}" for k in c.checks if k.status == WARN]
        if warns:
            ET.SubElement(tc, "system-out").text = "WARN " + "\nWARN ".join(warns)
    ET.ElementTree(suite).write(path, encoding="utf-8", xml_declaration=True)


def record_golden(path: Path, cases: list[Case]) -> int:
    golden = json.loads(path.read_text()) if path.is_file() else {}
    n = 0
    for c in cases:
        if c.kind == "board" and c.status != FAIL and c.record.get("answers"):
            golden.setdefault(c.entry, {})[c.input] = c.record["answers"]
            n += 1
    path.write_text(json.dumps(golden, indent=2, sort_keys=True) + "\n")
    return n


# ---- main ---------------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description="Deploy the catalog's DK-E8 images to the board and check they run correctly.")
    ap.add_argument("-e", "--entry", action="append", metavar="ENTRY",
                    help="catalog entry or glob, e.g. audio/ds-cnn-s or 'vision/*' (repeatable; default: all with an image)")
    ap.add_argument("--root", type=Path,
                    help="the release to test (default: this script's folder or the working directory)")
    ap.add_argument("--inputs", choices=("default", "samples", "all"), default="samples",
                    help="default: the sidecar's default input; samples (default): it and the samples metadata.yaml "
                         "lists; all: every readable file in the entry's input/")
    ap.add_argument("--npu", choices=("u55", "u85"), default="u85",
                    help="u85 (default): the shipped image; u55: the image build.py --npu u55 wrote")
    ap.add_argument("--static-only", action="store_true", help="check the files only, do not touch the board")
    ap.add_argument("--list", action="store_true", help="list the entries that would be tested and exit")
    ap.add_argument("--expect", type=Path, help="golden answers JSON ({entry: {input: {field: value}}}) to check")
    ap.add_argument("--record", type=Path, help="write the board's answers to this golden JSON (merged)")
    ap.add_argument("--strict", action="store_true",
                    help="fail, not warn, on a metadata.yaml answer or whole-call mismatch")
    ap.add_argument("--float-tol", type=float, default=0.02, help="tolerance for golden float fields (default 0.02)")
    ap.add_argument("--perf-tol", type=float, default=0.10,
                    help="relative tolerance on whole-call cycles vs metadata.yaml (default 0.10)")
    ap.add_argument("--warm-calls", type=int, metavar="N", help="warm repeats per run (default: the image's own, 10)")
    ap.add_argument("--timeout", type=float, help="seconds to wait for each run (default: the sidecar's)")
    ap.add_argument("--serial", type=int, default=int(os.environ.get("JLINK_SERIAL", "0")) or None,
                    help="J-Link serial number (default: $JLINK_SERIAL or the only probe)")
    ap.add_argument("--jlink-lib", default=os.environ.get("JLINK_LIB") or None,
                    help="path to libjlinkarm (default: $JLINK_LIB)")
    ap.add_argument("--no-reset", action="store_true", help="halt instead of resetting the core around each run")
    ap.add_argument("--no-prescale", action="store_true",
                    help="send image inputs as they are, without the host resize run.py does")
    ap.add_argument("--fail-fast", action="store_true", help="stop at the first failing case")
    ap.add_argument("--json-report", type=Path, help="write every case and check as JSON")
    ap.add_argument("--junit", type=Path, help="write a JUnit XML report")
    ap.add_argument("-v", "--verbose", action="store_true", help="print every check, and the board log on failure")
    a = ap.parse_args()

    load_release(find_root(a.root))
    entries = find_entries(a.entry)
    if a.list:
        print("\n".join(entries) or "no entries with a DK-E8 image")
        return 0
    if not entries:
        print(f"no catalog entry with a DK-E8 image matches {a.entry or 'anything'} in {ROOT}", file=sys.stderr)
        return 1
    if a.expect and not a.expect.is_file():
        print(f"no golden file {a.expect}; write one with --record", file=sys.stderr)
        return 1
    golden = json.loads(a.expect.read_text()) if a.expect else {}
    print(f"testing {len(entries)} entr{'y' if len(entries) == 1 else 'ies'} in {ROOT}"
          + ("" if a.static_only else f" on the DK-E8 ({e8run.NPUS[a.npu]})") + "\n")

    cases: list[Case] = []
    session = None
    interrupted = False
    t0 = time.monotonic()
    try:
        for entry in entries:
            sc, loaded = static_case(entry, a.npu)
            cases.append(sc)
            print_case(sc, a.verbose)
            if a.fail_fast and sc.status == FAIL:
                break
            if a.static_only or loaded is None:
                continue
            if sc.status == FAIL:
                print(f"      skipping the board run of {entry}: its files do not check out")
                continue
            edir, _elf, side, meta = loaded
            device = side["target"]["jlink_device"]
            if session is None or session.device != device:
                if session:
                    session.drop()
                session = Session(a, device)
            for inp in pick_inputs(edir, side, meta, a.inputs):
                bc = board_case(session, entry, loaded, inp, a, golden)
                cases.append(bc)
                print_case(bc, a.verbose)
                if a.fail_fast and bc.status == FAIL:
                    raise StopIteration
                if bc.record.get("no_board"):
                    print("      no board to run on; static checks only from here")
                    a.static_only = True
                    break
    except StopIteration:
        pass
    except KeyboardInterrupt:
        interrupted = True
    finally:
        if session:
            session.drop()

    if a.record:
        n = record_golden(a.record, cases)
        print(f"recorded {n} answer(s) to {a.record}")
    if a.json_report:
        a.json_report.write_text(json.dumps([{
            "entry": c.entry, "kind": c.kind, "input": c.input, "status": c.status, "seconds": round(c.seconds, 3),
            "checks": [vars(k) for k in c.checks], "record": c.record} for c in cases], indent=2) + "\n")
    if a.junit:
        write_junit(a.junit, cases)

    counts = {s: sum(c.status == s for c in cases) for s in (PASS, WARN, SKIP, FAIL)}
    print(f"\n{len(cases)} case(s) in {time.monotonic() - t0:.1f} s: "
          + ", ".join(f"{n} {s}" for s, n in counts.items() if n)
          + ("; interrupted, so not every case ran" if interrupted else ""))
    if interrupted:
        return 130
    return 1 if counts[FAIL] else 0


if __name__ == "__main__":
    sys.exit(main())
