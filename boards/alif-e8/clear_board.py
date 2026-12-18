#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Analog Devices, Inc.
"""Clear a DK-E8's application MRAM, so no other firmware runs while run.py runs an image.

    python3 boards/alif-e8/clear_board.py --setools /path/to/setools
    python3 boards/alif-e8/clear_board.py --setools /path/to/setools --port /dev/cu.usbmodemXXXX
    python3 boards/alif-e8/clear_board.py --setools /path/to/setools --check   # report only, write nothing

run.py loads an image into RAM and starts it on the Cortex-M55-HP. The other
cores keep running whatever the board's MRAM boots on them, and an app on the
M55-HE that writes the shared SRAM overwrites the image's program or buffers
while it runs. This erases the whole application MRAM and writes Alif's debug
stub package in its place: the device configuration and, for each core, a stub
that runs from that core's own TCM and touches nothing else. Every application
the board had in MRAM is gone afterwards.

It drives the user's own copy of Alif's Security Toolkit (SETOOLS), set up for
the board's part with its tools-config, over the board's SE UART:

  1. maintenance -opt gettoc               what MRAM holds now (printed)
  2. app-gen-toc -f build/config/app-cpu-stubs.json
  3. app-write-mram -e app                 erase all application MRAM
  4. app-write-mram                        write the stub package
  5. maintenance -opt gettoc               only the device config and the stubs remain

then checks over J-Link that nothing writes the shared SRAM any more and that
SRAM1 answers. SETOOLS's build/ files that step 2 regenerates are put back as
they were. Python 3.10+, the standard library and pylink-square.
"""
from __future__ import annotations

import argparse
import glob
import json
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import e8link  # noqa: E402

STUB_CONFIG = "build/config/app-cpu-stubs.json"
# What app-gen-toc rewrites under build/; restored afterwards.
GENERATED = ("build/AppTocPackage.bin", "build/AppTocPackage.bin.sign", "build/app-package-map.txt")
STUB_NAMES = {"A32_APP", "HP_APP", "HE_APP"}
SYSTEM_NAMES = {"DEVICE", "SERAM0", "SERAM1", "HE_DBG"}
# Shared SRAM checked for writes from other bus masters: the start of SRAM0, the
# range an HE audio app keeps its NPU arena in, and windows across SRAM0 and SRAM1.
PROBE = ((0x02000000, 0x20000), (0x02130000, 0xD0000), (0x02200000, 0x10000),
         (0x02400000, 0x10000), (0x02600000, 0x10000), (0x027F0000, 0x10000))
ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")


def setools_run(setools: Path, args: list[str], timeout: float = 300) -> str:
    """Run a SETOOLS command in its own folder (its tools read build/ and utils/
    relative to it), with no terminal input, and return its output."""
    try:
        r = subprocess.run([str(setools / args[0]), *args[1:]], cwd=setools, stdin=subprocess.DEVNULL,
                           capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        raise SystemExit(f"error: {args[0]} did not finish within {timeout:.0f} s; check the SE UART port") from None
    out = ANSI.sub("", r.stdout + r.stderr)
    if r.returncode != 0:
        raise SystemExit(f"error: {' '.join(args)} failed (exit {r.returncode}):\n{out.strip()[-2000:]}")
    return out


def wait_for_ses(setools: Path, port: str, timeout_s: float = 60.0) -> None:
    """Wait until the Secure Enclave answers on the SE UART: app-write-mram resets
    the target, and SES takes a few seconds to come back after it."""
    t0 = time.monotonic()
    while True:
        try:
            r = subprocess.run([str(setools / "maintenance"), "-c", port, "-opt", "getbanner"], cwd=setools,
                               stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=30)
            if r.returncode == 0 and "did not respond" not in r.stdout + r.stderr and "SES" in r.stdout:
                return
        except subprocess.TimeoutExpired:
            pass
        if time.monotonic() - t0 > timeout_s:
            raise SystemExit(f"error: the board's Secure Enclave does not answer on {port}; press RESET and run again")
        time.sleep(2.0)


def toc_rows(out: str) -> list[dict]:
    """The rows of maintenance's TOC table: name, cpu and size."""
    rows = []
    for line in out.splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) >= 7 and cells[0].lstrip("* ") and cells[0] != "Name" and cells[6].isdigit():
            rows.append({"name": cells[0].lstrip("* "), "cpu": cells[1], "size": int(cells[6])})
    return rows


def print_toc(title: str, rows: list[dict]) -> None:
    print(title)
    for r in rows:
        print(f"    {r['name']:8} {r['cpu']:7} {r['size']:>8,} B")


def find_port(given: str | None) -> str:
    if given:
        return given
    ports = sorted(glob.glob("/dev/cu.usbmodem*") + glob.glob("/dev/ttyACM*"))
    if len(ports) == 1:
        return ports[0]
    raise SystemExit("error: pass --port with the board's SE UART "
                     + (f"(found {', '.join(ports)})" if ports else "(no USB serial port found)"))


def foreign_writes(board: e8link.Board, rounds: int = 2, wait_s: float = 2.0) -> list[tuple[int, int]]:
    """Write a pattern over each PROBE range with the M55-HP halted, wait, and
    return the (address, byte count) of every range something else wrote."""
    board.jl.halt()
    hits = {}
    for r in range(rounds):
        pats = {}
        for lo, n in PROBE:
            pats[lo] = bytes(((i * 2654435761 + r * 977 + lo) >> 11) & 0xFF for i in range(n))
            board.write(lo, pats[lo])
        time.sleep(wait_s)
        for lo, n in PROBE:
            got = board.read(lo, n)
            changed = [i for i in range(n) if got[i] != pats[lo][i]]
            if changed:
                hits[lo + changed[0]] = max(hits.get(lo + changed[0], 0), len(changed))
    return sorted(hits.items())


def main() -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("--setools", type=Path, required=True, help="the Alif Security Toolkit folder")
    ap.add_argument("--port", help="the board's SE UART (default: the only USB serial port)")
    ap.add_argument("--serial", type=int, help="J-Link serial number for the checks (default: the only probe)")
    ap.add_argument("--jlink-lib", default=e8link.default_jlink_lib(), help="path to libjlinkarm (default: $JLINK_LIB)")
    ap.add_argument("--check", action="store_true", help="print what MRAM holds and run the SRAM checks; write nothing")
    a = ap.parse_args()

    setools = a.setools.expanduser().resolve()
    missing = [p for p in ("maintenance", "app-gen-toc", "app-write-mram", STUB_CONFIG) if not (setools / p).exists()]
    if missing:
        raise SystemExit(f"error: {setools} is not a SETOOLS folder (no {', '.join(missing)})")
    stubs = json.loads((setools / STUB_CONFIG).read_text())
    absent = [v["binary"] for v in stubs.values() if isinstance(v, dict) and not v.get("disabled")
              and not (setools / "build/images" / v["binary"]).exists() and not (setools / "build/config" / v["binary"]).exists()]
    if absent:
        raise SystemExit(f"error: {STUB_CONFIG} names files SETOOLS does not have: {', '.join(absent)}")
    port = find_port(a.port)

    wait_for_ses(setools, port)
    before = toc_rows(setools_run(setools, ["maintenance", "-c", port, "-opt", "gettoc"]))
    print_toc(f"MRAM before (SE UART {port}):", before)

    if not a.check:
        with tempfile.TemporaryDirectory() as tmp:
            saved = {}
            for rel in GENERATED:
                if (setools / rel).is_file():
                    saved[rel] = Path(tmp) / Path(rel).name
                    shutil.copy2(setools / rel, saved[rel])
            try:
                setools_run(setools, ["app-gen-toc", "-f", STUB_CONFIG])
                print("erasing the application MRAM")
                setools_run(setools, ["app-write-mram", "-c", port, "-e", "app"], timeout=600)
                wait_for_ses(setools, port)
                print("writing the debug stub package")
                setools_run(setools, ["app-write-mram", "-c", port], timeout=600)
            finally:
                for rel, copy in saved.items():
                    shutil.copy2(copy, setools / rel)
    wait_for_ses(setools, port)

    after = toc_rows(setools_run(setools, ["maintenance", "-c", port, "-opt", "gettoc"]))
    print_toc("MRAM now:", after)
    apps = [r for r in after if r["name"] not in SYSTEM_NAMES | STUB_NAMES]
    stub_sizes = {k: (setools / "build/images" / v["binary"]).stat().st_size for k, v in stubs.items()
                  if k in STUB_NAMES and isinstance(v, dict) and not v.get("disabled")}
    not_stub = [r for r in after if r["name"] in stub_sizes and r["size"] != stub_sizes[r["name"]]]
    ok = not apps and not not_stub

    try:
        with e8link.Board(serial=a.serial, lib=a.jlink_lib) as board:
            hits = foreign_writes(board)
            sram1 = board.sram1_powered()
            board.reset_core()
            board.jl._dll.JLINKARM_Go()
    except e8link.BoardError as e:
        raise SystemExit(f"error: {e}") from None
    for addr, n in hits:
        print(f"shared SRAM at 0x{addr:08X}: {n} byte(s) written by another bus master while the M55-HP was halted")
    print(f"shared SRAM: {'no writes from other bus masters' if not hits else 'still written by another bus master'}; "
          f"SRAM1 {'answers' if sram1 else 'reads back as powered off: full8 images will not run'}")
    ok = ok and not hits
    if apps or not_stub:
        print("MRAM still holds: " + ", ".join(f"{r['name']} ({r['size']:,} B)" for r in apps + not_stub))
    print("board clear" if ok else "board NOT clear")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
