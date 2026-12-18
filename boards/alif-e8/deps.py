#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Analog Devices, Inc.
"""The pinned dependencies build.py needs, fetched into boards/alif-e8/deps/.

build.py calls ensure() before every build, so nothing has to be fetched by
hand; `build.py --fetch-deps` fetches without building and `build.py
--check-deps` reports without fetching. Every download is pinned by sha256 and
checked before it is unpacked; once everything is in place nothing is fetched
again. Standard library only. macOS (Apple silicon or Intel) and Linux
(x86_64 or aarch64). On Windows, use WSL 2. Linux aarch64 has no prebuilt
flatc 24.3.25: build it from deps/executorch/third-party/flatbuffers and set
E8_FLATC.

  deps/arm-gnu-toolchain-14.2.rel1-<host>-arm-none-eabi/   Arm GNU Toolchain
  deps/executorch/                                         ExecuTorch, with the
      backends/arm/third-party/ethos-u-core-driver/        Ethos-U core driver and
      third-party/flatbuffers/                             FlatBuffers headers
  deps/packs/ARM/CMSIS/6.3.0/                              CMSIS 6 pack
  deps/packs/AlifSemiconductor/Ensemble/2.1.0/             Alif Ensemble DFP
  deps/CMSIS-DSP/                                          CMSIS-DSP
  deps/flatc/flatc                                         flatc 24.3.25

To use an existing install instead of a download, set E8_GCC_BIN,
E8_EXECUTORCH, E8_CMSIS_PACKS, E8_FLATC or E8_CMSIS_DSP; build.py reads the
same variables, and ensure() skips what they point at.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import stat
import subprocess
import tarfile
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEPS = Path(os.environ.get("E8_DEPS", HERE / "deps")).resolve()
DL = DEPS / ".downloads"

ARM_GNU = "https://developer.arm.com/-/media/Files/downloads/gnu/14.2.rel1/binrel/"
TOOLCHAINS = {
    ("Darwin", "arm64"): ("arm-gnu-toolchain-14.2.rel1-darwin-arm64-arm-none-eabi.tar.xz",
                          "c7c78ffab9bebfce91d99d3c24da6bf4b81c01e16cf551eb2ff9f25b9e0a3818"),
    ("Darwin", "x86_64"): ("arm-gnu-toolchain-14.2.rel1-darwin-x86_64-arm-none-eabi.tar.xz",
                           "2d9e717dd4f7751d18936ae1365d25916534105ebcb7583039eff1092b824505"),
    ("Linux", "x86_64"): ("arm-gnu-toolchain-14.2.rel1-x86_64-arm-none-eabi.tar.xz",
                          "62a63b981fe391a9cbad7ef51b17e49aeaa3e7b0d029b36ca1e9c3b2a9b78823"),
    ("Linux", "aarch64"): ("arm-gnu-toolchain-14.2.rel1-aarch64-arm-none-eabi.tar.xz",
                           "87330bab085dd8749d4ed0ad633674b9dc48b237b61069e3b481abd364d0a684"),
}
FLATC = {
    "Darwin": ("https://github.com/google/flatbuffers/releases/download/v24.3.25/Mac.flatc.binary.zip",
               "277274f4e1037dbb57b1b95719721fe3d58c86983d634103284ad8c1d9cf19dd"),
    "Linux": ("https://github.com/google/flatbuffers/releases/download/v24.3.25/Linux.flatc.binary.g%2B%2B-13.zip",
              "af4783514309c833216b280914ecc1c993aedb1c2b476f4d499ecbf8c372920e"),
}
ET_COMMIT = "45fe55c49c70a5fc741833eeb99fb023ffb4646f"
DRIVER_COMMIT = "03567073fe2b9802c0bd73f9534da6f8a03924d1"
FLATBUFFERS_COMMIT = "595bf0007ab1929570c7671f091313c8fc20644e"
CMSIS_DSP_COMMIT = "7a393a26f2681a91677bfc38d8992fc8b504d7b6"

# name: (url, sha256, archive kind, destination under deps/, version, commit)
SOURCES = {
    "executorch": (f"https://codeload.github.com/pytorch/executorch/tar.gz/{ET_COMMIT}",
                   "fc4e4006fb365cfa372dfd9dccbae7af3a62b924f794657fcf423c6ffee93f25",
                   "tar", "executorch", "1.4.0a0", ET_COMMIT),
    "ethos-u-core-driver": (
        "https://gitlab.arm.com/artificial-intelligence/ethos-u/ethos-u-core-driver/-/archive/"
        f"{DRIVER_COMMIT}/ethos-u-core-driver-{DRIVER_COMMIT}.tar.gz",
        "c8d124ea075a390bd4d71bc1fccfe57331d400aaafb3108208cf66e4faa5d3ec",
        "tar", "executorch/backends/arm/third-party/ethos-u-core-driver", "", DRIVER_COMMIT),
    "flatbuffers": (f"https://codeload.github.com/google/flatbuffers/tar.gz/{FLATBUFFERS_COMMIT}",
                    "987300083ec1f1b095d5596ef8fb657ba46c45d786bc866a5e9029d7590a5e48",
                    "tar", "executorch/third-party/flatbuffers", "24.3.25", FLATBUFFERS_COMMIT),
    "cmsis": ("https://github.com/ARM-software/CMSIS_6/releases/download/v6.3.0/ARM.CMSIS.6.3.0.pack",
              "63dcb5808bf172c53fd1eee014156985dac989e931a2dbd091f83d862d17c8bc",
              "zip", "packs/ARM/CMSIS/6.3.0", "6.3.0", ""),
    "alif-ensemble-dfp": (
        "https://github.com/alifsemi/alif_ensemble-cmsis-dfp/releases/download/v2.1.0/"
        "AlifSemiconductor.Ensemble.2.1.0.pack",
        "4d625a74cba3cb847d2b8b9046c1d047dc536cb82cf73a83667ccf85e19b6b49",
        "zip", "packs/AlifSemiconductor/Ensemble/2.1.0", "2.1.0", ""),
    "cmsis-dsp": (f"https://codeload.github.com/ARM-software/CMSIS-DSP/tar.gz/{CMSIS_DSP_COMMIT}",
                  "5dcf391a95fa48a10a851d10a9c3f24397752261a55ebaf0306042a8fdcb510d",
                  "tar", "CMSIS-DSP", "1.16.0", CMSIS_DSP_COMMIT),
}
# The environment variable that points build.py at an existing install of each.
OVERRIDES = {"toolchain": "E8_GCC_BIN", "executorch": "E8_EXECUTORCH",
             "ethos-u-core-driver": "E8_EXECUTORCH", "flatbuffers": "E8_EXECUTORCH",
             "cmsis": "E8_CMSIS_PACKS", "alif-ensemble-dfp": "E8_CMSIS_PACKS",
             "cmsis-dsp": "E8_CMSIS_DSP", "flatc": "E8_FLATC"}


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _fetch(url: str, want: str, name: str) -> Path:
    DL.mkdir(parents=True, exist_ok=True)
    dst = DL / name
    if dst.exists() and sha256(dst) == want:
        return dst
    tmp = dst.with_name(dst.name + ".part")
    print(f"fetch   {url}", flush=True)
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "boards-alif-e8-build"})
        with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
            shutil.copyfileobj(r, f, 1 << 20)
    except (urllib.error.URLError, OSError) as e:
        # An old Python's TLS stack (macOS's own /usr/bin/python3) cannot reach
        # some of these hosts; curl ships with macOS and every Linux distribution.
        if not shutil.which("curl"):
            raise SystemExit(f"{url}: {e}")
        print(f"        Python could not fetch it ({e}); retrying with curl", flush=True)
        r = subprocess.run(["curl", "-fsSL", "--retry", "3", "-o", str(tmp), url])
        if r.returncode != 0:
            raise SystemExit(f"{url}: curl exited {r.returncode}")
    got = sha256(tmp)
    if got != want:
        tmp.unlink()
        raise SystemExit(f"{url}: sha256 {got}, expected {want}. Nothing was unpacked.")
    os.replace(tmp, dst)
    return dst


def unpack(archive: Path, kind: str, dest: Path, strip_top: bool) -> None:
    """Unpack into dest (replacing it), dropping the archive's top directory if asked."""
    work = dest.with_name(dest.name + ".unpack")
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    if kind == "tar":
        with tarfile.open(archive) as t:
            if hasattr(tarfile, "tar_filter"):
                t.extractall(work, filter="tar")
            else:
                for m in t.getmembers():
                    if m.name.startswith("/") or ".." in Path(m.name).parts:
                        raise SystemExit(f"{archive.name}: unsafe path {m.name}")
                t.extractall(work)  # noqa: S202 - checked above, and the archive is pinned by sha256
    else:
        with zipfile.ZipFile(archive) as z:
            for m in z.namelist():
                if m.startswith("/") or ".." in Path(m).parts:
                    raise SystemExit(f"{archive.name}: unsafe path {m}")
            z.extractall(work)
    src = work
    if strip_top:
        tops = list(work.iterdir())
        if len(tops) != 1 or not tops[0].is_dir():
            raise SystemExit(f"{archive.name}: expected one top-level directory")
        src = tops[0]
    if dest.exists():
        shutil.rmtree(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    os.replace(src, dest)
    shutil.rmtree(work, ignore_errors=True)


def marker(dest: Path) -> Path:
    return dest / ".e8-setup.json"


def done(dest: Path, want: str) -> bool:
    m = marker(dest)
    return m.exists() and json.loads(m.read_text()).get("sha256") == want


def mark(dest: Path, want: str, url: str) -> None:
    marker(dest).write_text(json.dumps({"sha256": want, "url": url}) + "\n")


def host() -> tuple[str, str]:
    system, machine = platform.system(), platform.machine().lower()
    machine = {"amd64": "x86_64", "arm64": "arm64" if system == "Darwin" else "aarch64"}.get(machine, machine)
    return system, machine


def ensure(fetch: bool = True, log=print) -> list[str]:
    """Bring deps/ up to date. With fetch=False, only report. Returns what is
    still missing (empty when everything is in place)."""
    system, machine = host()
    if system not in ("Darwin", "Linux"):
        raise SystemExit(f"{system} is not supported; use WSL 2 on Windows")
    missing = []

    # The other sources nest inside the ExecuTorch tree, so it goes first.
    plan = []
    tc = TOOLCHAINS.get((system, machine))
    if tc is None and not os.environ.get(OVERRIDES["toolchain"]):
        raise SystemExit(f"no Arm GNU Toolchain 14.2.rel1 download for {system} {machine}; set E8_GCC_BIN")
    if tc is not None:
        plan.append(("toolchain", ARM_GNU + tc[0], tc[1], "tar", tc[0].removesuffix(".tar.xz"), "14.2.rel1", ""))
    for name, (url, want, kind, dest, version, commit) in SOURCES.items():
        plan.append((name, url, want, kind, dest, version, commit))
    fl = FLATC.get(system) if (system, machine) != ("Linux", "aarch64") else None
    if fl:
        plan.append(("flatc", fl[0], fl[1], "zip", "flatc", "24.3.25", ""))
    elif not os.environ.get("E8_FLATC"):
        missing.append("flatc (no prebuilt for this host: build flatc 24.3.25 and set E8_FLATC)")

    versions = {}
    for name, url, want, kind, dest_rel, version, commit in plan:
        env = OVERRIDES[name]
        if os.environ.get(env):
            log(f"skip    {name}: {env} is set")
            continue
        dest = DEPS / dest_rel
        pin = {"version": version, "commit": commit, "url": url, "sha256": want}
        if done(dest, want):
            versions[name] = pin
            log(f"ok      {name}")
            continue
        if not fetch:
            log(f"missing {name}")
            missing.append(name)
            continue
        DEPS.mkdir(parents=True, exist_ok=True)
        archive = _fetch(url, want, url.rsplit("/", 1)[-1] if kind == "zip" or name == "toolchain"
                         else f"{name}-{commit[:12]}.tar.gz")
        # The nested sources must survive a re-unpack of ExecuTorch: keep them aside.
        keep = {}
        if name == "executorch" and dest.exists():
            for n2 in ("ethos-u-core-driver", "flatbuffers"):
                d2 = DEPS / SOURCES[n2][3]
                if d2.exists():
                    keep[d2] = DEPS / f".keep-{n2}"
                    shutil.rmtree(keep[d2], ignore_errors=True)
                    os.replace(d2, keep[d2])
        unpack(archive, kind, dest, strip_top=(kind == "tar"))
        for d2, kept in keep.items():
            shutil.rmtree(d2, ignore_errors=True)
            os.replace(kept, d2)
        if name == "flatc":
            f = dest / "flatc"
            f.chmod(f.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
        mark(dest, want, url)
        versions[name] = pin
        log(f"ok      {name} -> {dest.relative_to(DEPS.parent)}")

    vfile = DEPS / "versions.json"
    old = json.loads(vfile.read_text()) if vfile.exists() else {}
    if fetch and {**old, **versions} != old:
        # What deps/ holds, at which commit: build.py records it in each image's sidecar.
        old.update(versions)
        tmp = vfile.with_name(vfile.name + ".tmp")
        tmp.write_text(json.dumps(old, indent=1, sort_keys=True) + "\n")
        os.replace(tmp, vfile)
    return missing
