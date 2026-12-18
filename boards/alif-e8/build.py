#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Analog Devices, Inc.
"""Build a catalog entry's DK-E8 firmware image from source.

    python3 boards/alif-e8/build.py audio/ds-cnn-s
    python3 boards/alif-e8/build.py audio/ds-cnn-s --out /tmp/ds-cnn-s
    python3 boards/alif-e8/build.py audio/ds-cnn-s --npu u55
    python3 boards/alif-e8/build.py --fetch-deps     # fetch the dependencies only
    python3 boards/alif-e8/build.py --check-deps     # report them, fetch nothing
    python3 boards/alif-e8/build.py --list           # the entries that have an image

Run it from the repository root. For an entry with no DK-E8 image it prints
why (no_image.json next to this file) and exits 1.

The image is one ELF for the Alif Ensemble E8 Cortex-M55-HP. It links:
  - the entry's own C sources, the ones its arm/CMakeLists.txt names,
    compiled with -DE8_SAMPLE_MODE
  - the entry's Ethos-U85 program (.pte), byte for byte; with --npu u55, its
    Ethos-U55-256 program (arm/npu/<entry>_ethosu55-256.pte) for the M55-HP's
    core-local Ethos-U55-256 instead
  - the ExecuTorch runtime, the Ethos-U delegate and driver, and the CPU
    kernels the program needs, compiled from ExecuTorch source
  - the sample-mode board support in firmware/ next to this file
  - the Alif DFP system files (SystemInit, vectors, MPU, clocks)

An entry whose app drives the Ethos-U85 itself (sidecar "runtime": "none")
links no ExecuTorch: its program (the sidecar's "pte", a command-stream blob of
its own format) is placed in zone A byte for byte as usual, and the image links
the Ethos-U core driver, the board support and the entry's sources. A sidecar
"psram" list names entry files the image keeps in the DK-E8's external PSRAM:
the image links firmware/psram/ and the DFP's OSPI drivers, checks each file's
CRC-32 at every run and has the host stage the files when one differs (run.py
does that; see README.md, "External memory"). An ExecuTorch image with
"pte_in_psram" keeps its program there as the first of those files and reads
it in place; one with "input_in_psram" takes the host's input in zone B and
copies it into the PSRAM past the files before the pools take zone B
(firmware/psram/e8fw_psram_image.c).

The build settings (program, memory layout, defines, run settings) come from
the entry's shipped sidecar, arm/prebuilt/<entry>_alif-e8.json, so the build
reproduces the shipped image. The output goes to the entry's
arm/build/alif-e8/ unless --out names another directory; the shipped image in
arm/prebuilt/ is not touched. The script prints the image's sha256 and whether
it equals the shipped one.

No Ethos-U55 image ships. `--npu u55` builds one from the same sidecar (the
same app, defines and run settings) around the entry's Ethos-U55-256 program,
in the layout the sidecar names for it (u55_memory_map), else the shipped
image's layout or the next larger one the program needs, into
arm/build/alif-e8-u55/;
`run.py --npu u55` runs it from there.

The compiler, ExecuTorch and the CMSIS packs come from deps/ next to this file.
Before building, the script fetches whatever of them is missing (deps.py: each
download pinned by sha256 and checked before it is unpacked). Point at existing
installs instead with E8_GCC_BIN (the toolchain's bin directory),
E8_EXECUTORCH, E8_CMSIS_PACKS, E8_FLATC and E8_CMSIS_DSP.

The build is deterministic: fixed source order, -ffile-prefix-map for every
source root, no timestamps in the image. Standard library only.
"""
from __future__ import annotations

import argparse
import ast
import contextlib
import hashlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CATALOG = ROOT / "catalog"
FW = HERE / "firmware"
sys.path.insert(0, str(HERE))
import deps as pinned_deps  # noqa: E402
import gen_kernels  # noqa: E402
import memmaps  # noqa: E402
import pteinfo  # noqa: E402

DEPS = Path(os.environ.get("E8_DEPS", HERE / "deps")).resolve()


def _toolchain_bin() -> Path:
    if os.environ.get("E8_GCC_BIN"):
        return Path(os.environ["E8_GCC_BIN"]).resolve()
    found = sorted(DEPS.glob("arm-gnu-toolchain-14.2.rel1-*/bin"))
    return found[0] if found else DEPS / "arm-gnu-toolchain-14.2.rel1/bin"


TC_BIN = _toolchain_bin()
ET_SRC = Path(os.environ.get("E8_EXECUTORCH", DEPS / "executorch")).resolve()
PACKS = Path(os.environ.get("E8_CMSIS_PACKS", DEPS / "packs")).resolve()
FLATC = Path(os.environ.get("E8_FLATC", DEPS / "flatc" / "flatc")).resolve()
CMSIS_DSP = Path(os.environ.get("E8_CMSIS_DSP", DEPS / "CMSIS-DSP")).resolve()
BUILD_ROOT = Path(os.environ.get("E8_BUILD_DIR", HERE / "build")).resolve()

CMSIS_CORE = PACKS / "ARM/CMSIS/6.3.0/CMSIS/Core/Include"
DFP = PACKS / "AlifSemiconductor/Ensemble/2.1.0"
DFP_DEV = DFP / "Device"
SOC = "AE822FA0E5597"
DRIVER = ET_SRC / "backends/arm/third-party/ethos-u-core-driver"
RTE_CFG = FW / "rte"
# The DFP's device configuration headers for the M55-HP, unmodified; build()
# copies them here so the include path holds exactly these four.
RTE_DEV = BUILD_ROOT / "rte" / f"{SOC}LS0_M55_HP"
RTE_DEV_FILES = {
    "RTE_Device.h": f"Device/soc/{SOC}/rte/RTE_Device.h",
    "app_mem_regions.h": f"Device/soc/{SOC}/config/app_mem_regions.h",
    "core_config.h": "Device/core/rtss_hp/config/core_config.h",
    "app_tz.h": "Device/core/common/config/app_tz.h",
}

LINKER_SCRIPT = FW / "link/e8_hp_sample.ld"
MEMMAPS = HERE / "memmaps.py"
E8LINK = HERE / "e8link.py"

# Method pool = planned buffers (16-byte aligned each) + unplanned inputs +
# runtime structures. The structures (EValues, TensorImpls, the delegate's
# handles, instruction tables) are estimated per value and per delegate, and
# the pool is never smaller than the program manifest's measured runtime_bytes
# + 4 KiB. The image logs what it used ("method pool used N B").
POOL_FIXED = 8 * 1024
POOL_PER_VALUE = 128
POOL_PER_DELEGATE = 2 * 1024
TEMP_MIN = 16 * 1024
DEFAULT_OUTPUT_RESERVE = 0x10000
CONTRACT_VERSION = 2   # the mailbox version in firmware/hal/e8fw_mailbox.h

ARCH = ["-mcpu=cortex-m55", "-mthumb", "-mfloat-abi=hard", "-mlittle-endian"]
COMMON = ARCH + ["-O2", "-g0", "-ffunction-sections", "-fdata-sections", "-fno-common",
                 "-Wno-psabi"]
DEFS = ["-DRTSS_HP", "-D_RTE_",
        "-DE8_SAMPLE_MODE", "-DETHOSU_LOG_ENABLE=1", "-DETHOSU_LOG_SEVERITY=1",
        "-DC10_USING_CUSTOM_GENERATED_MACROS", "-DET_LOG_ENABLED=1", "-DET_MIN_LOG_LEVEL=Info",
        "-DET_ENABLE_PROGRAM_VERIFICATION=0", "-DET_ENABLE_DEPRECATED_CONSTANT_BUFFER=0"]
CXX_ONLY = ["-std=gnu++17", "-fno-exceptions", "-fno-rtti", "-fno-unwind-tables",
            "-fno-asynchronous-unwind-tables", "-fno-threadsafe-statics"]
C_ONLY = ["-std=gnu11"]

# DFP system files; startup.c is replaced by firmware/hal/e8fw_startup.c.
DFP_SRCS = [
    DFP_DEV / "core/common/source/system.c",
    DFP_DEV / "core/common/source/vectors.c",
    DFP_DEV / "core/common/source/mpu.c",
    DFP_DEV / "core/common/source/cache.c",
    DFP_DEV / "core/common/source/pm.c",
    DFP_DEV / "core/common/source/tgu.c",
    DFP_DEV / "core/common/source/sau_tcm_ns_setup.c",
    DFP_DEV / "system/source/sys_clocks.c",
    DFP_DEV / "system/source/sys_utils.c",
]

FW_SRCS = [
    FW / "hal/e8fw_startup.c",
    FW / "hal/board_hal_e8.c",
    FW / "runtime/ethosu_glue.c",
    FW / "runtime/et_pal_e8.cpp",
    FW / "runtime/executorch_runtime_e8.cpp",
    FW / "runtime/register_qdq.cpp",
]

# An image whose app drives the NPU itself (sidecar "runtime": "none"): the board
# support without the ExecuTorch runtime and its NPU glue, and the core driver.
NATIVE_FW_SRCS = [FW / "hal/e8fw_startup.c", FW / "hal/board_hal_e8.c"]
DRIVER_SRCS = ["src/ethosu_driver.c", "src/ethosu_pmu.c"]

# External PSRAM (sidecar "psram"): the APS512 bring-up and the staging session,
# and the DFP drivers they call.
PSRAM_DIR = FW / "psram"
PSRAM_SRCS = [PSRAM_DIR / "e8fw_psram.c", PSRAM_DIR / "e8fw_stage.c"]
PSRAM_HDRS = [PSRAM_DIR / "e8fw_psram.h"]
PSRAM_DFP_SRCS = [DFP / "drivers/source/ospi_psram_xip.c", DFP / "drivers/source/ospi.c",
                  DFP / "drivers/source/pinconf.c"]
PSRAM_ALIGN = 0x1000
PSRAM_BYTES = 64 * 1024 * 1024
PSRAM_MAX_FILES = 8
PSRAM_BASE = 0xA0000000
# An ExecuTorch image that keeps its program (sidecar pte_in_psram) or its input
# (input_in_psram) in PSRAM: the bring-up before main() and the input move, and
# the staging landing buffer at the top of zone B.
PSRAM_IMAGE_SRC = PSRAM_DIR / "e8fw_psram_image.c"
PSRAM_LANDING_BYTES = 2 * 1024 * 1024

FW_HDRS = [FW / "hal/e8fw_mailbox.h", FW / "hal/e8fw_sample.h", FW / "hal/e8fw_internal.h",
           FW / "include/board_hal.h", FW / "include/executorch_runtime.h",
           RTE_CFG / "RTE_Components.h", RTE_CFG / "Pre_Include_Global.h"]

# The two NPUs a DK-E8 image can drive from the M55-HP: the global Ethos-U85-256
# and the core-local Ethos-U55-256. `suffix` names the image files, `pte` the
# program file ending, `device` the core driver's register-level source.
NPUS = {
    "u85": {"name": "Ethos-U85-256", "defs": ["-DETHOSU85", "-DETHOSU_ARCH=u85", "-DETHOSU_MACS=256"],
            "device": "ethosu_device_u85.c", "pte": "_ethosu85.pte", "suffix": ""},
    "u55": {"name": "Ethos-U55-256", "defs": ["-DETHOSU55", "-DETHOSU_ARCH=u55", "-DETHOSU_MACS=256"],
            "device": "ethosu_device_u55_u65.c", "pte": "_ethosu55-256.pte", "suffix": "-u55"},
}
JLINK_DEVICE = "AE822FA0E5597LS0_M55_HP"   # e8link.py falls back to "Cortex-M55" on older J-Link
# Sidecar "link" keys and the linker-script symbols they set.
LINK_SYMBOLS = {"stack_bytes": "E8FW_STACK_SIZE", "heap_bytes": "E8FW_HEAP_SIZE"}

ET_EXTRA_SRCS = [
    "kernels/quantized/cpu/op_quantize.cpp",
    "kernels/quantized/cpu/op_dequantize.cpp",
    "kernels/portable/cpu/util/reduce_util.cpp",
    "backends/arm/runtime/EthosUBackend.cpp",
    "backends/arm/runtime/EthosUBackend_Cortex_M.cpp",
    "backends/arm/runtime/EthosUBackend_IoMemcpy.cpp",
    "backends/arm/runtime/VelaBinStream.cpp",
    "backends/arm/third-party/ethos-u-core-driver/src/ethosu_driver.c",
    "backends/arm/third-party/ethos-u-core-driver/src/ethosu_pmu.c",
]


class BuildError(SystemExit):
    pass


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run(cmd: list[str], **kw) -> str:
    r = subprocess.run([str(c) for c in cmd], capture_output=True, text=True, **kw)
    if r.returncode != 0:
        src = next((c for c in reversed(cmd) if str(c).endswith((".c", ".cpp", ".cc"))), cmd[0])
        raise BuildError(f"command failed ({r.returncode}): {src}\n{r.stdout}{r.stderr[-6000:]}")
    return r.stdout


@contextlib.contextmanager
def locked(name: str):
    """Serialise work on a shared cache directory between concurrent builds."""
    BUILD_ROOT.mkdir(parents=True, exist_ok=True)
    with open(BUILD_ROOT / f".{name}.lock", "w") as lk:
        try:
            import fcntl
            fcntl.flock(lk, fcntl.LOCK_EX)
        except ImportError:
            pass
        yield


def pinned_versions() -> dict:
    """What deps.py fetched (deps/versions.json), when the deps came from it."""
    p = DEPS / "versions.json"
    return json.loads(p.read_text()) if p.exists() else {}


def source_commit(path: Path, name: str) -> str:
    if (path / ".git").exists():
        r = subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"], capture_output=True, text=True)
        if r.returncode == 0:
            return r.stdout.strip()
    return pinned_versions().get(name, {}).get("commit", "unknown")


def source_label(p: Path, entry_dir: Path) -> str:
    """A name for a build input that does not depend on where the tree lives."""
    # The fetched dependencies sit under boards/alif-e8/deps/ by default, so they are
    # matched before HERE: the label is the same wherever E8_DEPS points.
    for root, label in ((entry_dir, "entry"), (BUILD_ROOT, "gen"), (ET_SRC, "executorch"),
                        (CMSIS_DSP, "cmsis-dsp"), (PACKS, "packs"), (HERE, "alif-e8")):
        if p.is_relative_to(root):
            return f"{label}/{p.relative_to(root)}"
    return p.name


def tool_versions() -> dict:
    gcc = TC_BIN / "arm-none-eabi-gcc"
    return {
        "gcc": "arm-none-eabi-gcc " + run([gcc, "-dumpfullversion"]).strip() + " (Arm GNU Toolchain 14.2.rel1)",
        "executorch_version": (ET_SRC / "version.txt").read_text().strip(),
        "executorch_commit": source_commit(ET_SRC, "executorch"),
        "ethos_u_driver_commit": source_commit(DRIVER, "ethos-u-core-driver"),
        "cmsis": "ARM::CMSIS 6.3.0",
        "dfp": "AlifSemiconductor::Ensemble 2.1.0",
        "flatc": run([FLATC, "--version"]).strip(),
    }


def et_core_sources() -> list[str]:
    """EXECUTORCH_CORE_SRCS from the tree's own build_variables.bzl, minus the
    default PALs. The file is Starlark data; only list and string literals,
    `+`, names of earlier lists, one-loop list comprehensions and sorted() are
    evaluated."""
    bzl = ET_SRC / "shim_et/xplat/executorch/build/build_variables.bzl"
    names: dict = {}

    def value(n):
        if isinstance(n, (ast.List, ast.Tuple)):
            return [value(x) for x in n.elts]
        if isinstance(n, ast.Constant):
            return n.value
        if isinstance(n, ast.BinOp) and isinstance(n.op, ast.Add):
            return value(n.left) + value(n.right)
        if isinstance(n, ast.Name):
            return names[n.id]
        if isinstance(n, ast.Call) and getattr(n.func, "id", "") == "sorted" and len(n.args) == 1:
            return sorted(value(n.args[0]))
        if (isinstance(n, ast.ListComp) and len(n.generators) == 1 and not n.generators[0].ifs
                and isinstance(n.generators[0].target, ast.Name)):
            var, out = n.generators[0].target.id, []
            for item in value(n.generators[0].iter):
                names[var] = item
                out.append(value(n.elt))
            names.pop(var, None)
            return out
        raise ValueError(ast.dump(n)[:80])

    for node in ast.parse(bzl.read_text()).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            try:
                names[node.targets[0].id] = value(node.value)
            except (ValueError, KeyError):
                continue
    if "EXECUTORCH_CORE_SRCS" not in names:
        raise BuildError(f"no EXECUTORCH_CORE_SRCS in {bzl}")
    return sorted(s for s in names["EXECUTORCH_CORE_SRCS"] if not re.match(r"runtime/platform/default/", s))


def check_deps() -> None:
    need = [(TC_BIN / "arm-none-eabi-gcc", "Arm GNU Toolchain 14.2.rel1", "E8_GCC_BIN"),
            (ET_SRC / "version.txt", "ExecuTorch", "E8_EXECUTORCH"),
            (DRIVER / "src/ethosu_driver.c", "Ethos-U core driver (in ExecuTorch)", "E8_EXECUTORCH"),
            (CMSIS_CORE, "ARM::CMSIS 6.3.0 pack", "E8_CMSIS_PACKS"),
            (DFP_DEV, "AlifSemiconductor::Ensemble 2.1.0 pack", "E8_CMSIS_PACKS"),
            (FLATC, "flatc 24.3.25", "E8_FLATC")]
    for path, what, env in need:
        if not path.exists():
            raise BuildError(f"missing {what} at {path}. Run `python3 boards/alif-e8/build.py --fetch-deps` "
                             f"from the repository root, or set {env}.")


# ---------------------------------------------------------------- entry sources

def cmake_entry(arm_dir: Path, cmake_vars: dict | None = None) -> dict:
    """What the entry's arm/CMakeLists.txt builds: the sources of the target
    named like the project, in the order listed, its include directories and
    compile definitions, and the static libraries it links that the same file
    builds.

    Reads `set(VAR value)`, `add_library` / `add_executable`,
    `target_include_directories`, `target_compile_definitions`,
    `add_compile_definitions`, `add_definitions`, `target_link_libraries`, the
    COMPILE_OPTIONS of `set_source_files_properties` (per-source flags, added
    after the build's own) and, for a library the target links,
    `target_compile_options` (code-generation flags, `-f...`, applied to that
    library's sources only; warning flags, `-W...`, change no generated code and
    are skipped).
    `cmake_vars` (e.g. {"NPU_SIZE": "320"}) override `set()` as -D would;
    CMSIS_DSP_DIR, CMSIS_CORE_DIR, ALIF_DFP_DIR and ETHOSU_DRIVER_DIR are this
    build's CMSIS-DSP, CMSIS-Core, Alif Ensemble pack and Ethos-U core driver.
    A definition whose value stays unexpanded is skipped.
    """
    arm_dir = arm_dir.resolve()
    cml = arm_dir / "CMakeLists.txt"
    text = re.sub(r"#.*", "", cml.read_text())
    vars_ = {"CMAKE_SOURCE_DIR": str(arm_dir), "CMAKE_CURRENT_SOURCE_DIR": str(arm_dir),
             "CMAKE_CURRENT_LIST_DIR": str(arm_dir)}
    for m in re.finditer(r"\bset\(\s*(\w+)\s+\"?([^\s\")]+)\"?\s*\)", text):
        if not m.group(1).startswith("CMAKE_"):
            vars_[m.group(1)] = m.group(2)
    vars_["CMSIS_DSP_DIR"] = str(CMSIS_DSP)
    vars_["CMSIS_CORE_DIR"] = str(CMSIS_CORE)
    vars_["ALIF_DFP_DIR"] = str(DFP)
    vars_["ETHOSU_DRIVER_DIR"] = str(DRIVER)
    for k, v in (cmake_vars or {}).items():
        vars_[k] = str(v)

    def expand(tok: str) -> str:
        for _ in range(5):
            tok = re.sub(r"\$\{(\w+)\}", lambda m: vars_.get(m.group(1), m.group(0)), tok)
        return tok

    def path_of(tok: str) -> Path:
        p = Path(expand(tok))
        return (p if p.is_absolute() else arm_dir / p).resolve()

    mp = re.search(r"\bproject\(\s*([\w.+-]+)", text)
    target = mp.group(1) if mp else None
    mt = None
    if target:
        mt = re.search(r"\badd_(?:library|executable)\(\s*" + re.escape(target) + r"\s+(.*?)\)", text, re.S)
    if not mt:
        raise BuildError(f"{cml}: no add_library or add_executable for the project's target {target}")
    srcs = [path_of(t) for t in mt.group(1).split()
            if t not in ("STATIC", "OBJECT", "SHARED") and expand(t).endswith((".c", ".cc", ".cpp"))]
    incs = [arm_dir]
    mi = re.search(r"target_include_directories\(\s*" + re.escape(target) + r"\s+(?:PRIVATE|PUBLIC)?(.*?)\)", text, re.S)
    if mi:
        incs += [path_of(t) for t in mi.group(1).split() if t not in ("PRIVATE", "PUBLIC", "INTERFACE")]
    defines: dict[str, str] = {}
    pats = [r"target_compile_definitions\(\s*" + re.escape(target) + r"\s+(.*?)\)",
            r"add_compile_definitions\((.*?)\)", r"add_definitions\((.*?)\)"]
    for pat in pats:
        for md in re.finditer(pat, text, re.S):
            for tok in md.group(1).split():
                if tok in ("PRIVATE", "PUBLIC", "INTERFACE"):
                    continue
                tok = expand(tok.strip('"'))
                if tok.startswith("-D"):
                    tok = tok[2:]
                if "${" in tok or "$<" in tok or not tok:
                    continue
                k, _, v = tok.partition("=")
                defines[k] = v
    libs = []
    ml = re.search(r"target_link_libraries\(\s*" + re.escape(target) + r"\s+(.*?)\)", text, re.S)
    for lib in (ml.group(1).split() if ml else []):
        mlib = re.search(r"add_library\(\s*" + re.escape(lib) + r"\s+(?:STATIC|OBJECT)?(.*?)\)", text, re.S)
        if not mlib:
            continue
        lsrcs = [path_of(t) for t in mlib.group(1).split() if expand(t).endswith((".c", ".cc", ".cpp"))]
        linc = {"PUBLIC": [], "PRIVATE": []}
        for mi2 in re.finditer(r"target_include_directories\(\s*" + re.escape(lib) + r"\s+(PUBLIC|PRIVATE|INTERFACE)(.*?)\)", text, re.S):
            linc["PRIVATE" if mi2.group(1) == "PRIVATE" else "PUBLIC"] += [path_of(t) for t in mi2.group(2).split()]
        ldef = {"PUBLIC": {}, "PRIVATE": {}}
        for md2 in re.finditer(r"target_compile_definitions\(\s*" + re.escape(lib) + r"\s+(PUBLIC|PRIVATE|INTERFACE)(.*?)\)", text, re.S):
            for tok in md2.group(2).split():
                k, _, v = expand(tok).partition("=")
                ldef["PRIVATE" if md2.group(1) == "PRIVATE" else "PUBLIC"][k] = v
        lopt = []
        for mo2 in re.finditer(r"target_compile_options\(\s*" + re.escape(lib) + r"\s+(PUBLIC|PRIVATE|INTERFACE)(.*?)\)", text, re.S):
            for tok in mo2.group(2).split():
                tok = expand(tok.strip('"'))
                if tok.startswith("-W"):
                    continue  # a diagnostic: changes no generated code
                if not tok.startswith("-f"):
                    raise BuildError(f"{cml}: target_compile_options({lib}) takes -f flags only, not {tok}")
                lopt.append(tok)
        missing = [p for p in lsrcs + linc["PUBLIC"] + linc["PRIVATE"] if not p.exists()]
        if missing:
            raise BuildError(f"{cml}: library {lib} names {missing[0]}, which does not exist"
                             + ("; run `python3 boards/alif-e8/build.py --fetch-deps`"
                                if missing[0].is_relative_to(DEPS) else ""))
        libs.append({"name": lib, "sources": lsrcs, "includes": linc, "defines": ldef, "options": lopt})
        defines.update(ldef["PUBLIC"])
    options: dict[Path, list[str]] = {}
    for mp in re.finditer(r"\bset_source_files_properties\((.*?)\)", text, re.S):
        toks = re.findall(r'"[^"]*"|\S+', mp.group(1))
        if "PROPERTIES" not in toks:
            continue
        k = toks.index("PROPERTIES")
        props = toks[k + 1:]
        for name, value in zip(props[::2], props[1::2]):
            if name != "COMPILE_OPTIONS":
                continue
            opts = [o for o in re.split(r"[;\s]+", expand(value.strip('"'))) if o]
            for t in toks[:k]:
                options.setdefault(path_of(t), []).extend(opts)
    unknown = [p for p in options if p not in srcs]
    if unknown:
        raise BuildError(f"{cml}: set_source_files_properties names {unknown[0]}, which the target does not build")
    for p in srcs + incs:
        if not p.exists():
            raise BuildError(f"{cml} names {p}, which does not exist")
    return {"target": target, "sources": srcs, "includes": incs, "defines": defines, "libraries": libs,
            "options": options}


def cmake_entry_sources(arm_dir: Path) -> tuple[list[Path], list[Path]]:
    """The C sources and include dirs the entry's arm/CMakeLists.txt names."""
    r = cmake_entry(arm_dir)
    return r["sources"], r["includes"]


def pte_source(pte: Path, out: Path, in_psram: bool = False) -> None:
    """The program as model_pte[] in .model_pte (SRAM0 zone A) plus model_pte_len.
    With in_psram only model_pte_len: the link defines model_pte at the
    program's PSRAM address."""
    data = pte.read_bytes()
    if in_psram:
        out.write_text("\n".join([
            "/* Generated by build.py from the entry's program, which the image keeps in PSRAM. */",
            "#include <stdint.h>",
            f"/* {pte.name} sha256 {hashlib.sha256(data).hexdigest()} */",
            f"const uint32_t model_pte_len = {len(data)}u;", ""]))
        return
    lines = [
        "/* Generated by build.py from the entry's program. */",
        "#include <stdint.h>",
        f"/* {pte.name} sha256 {hashlib.sha256(data).hexdigest()} */",
        "__attribute__((section(\".model_pte\"), aligned(64), used))",
        f"const uint8_t model_pte[{len(data)}] = {{",
    ]
    for i in range(0, len(data), 16):
        lines.append("  " + ",".join(f"0x{b:02x}" for b in data[i:i + 16]) + ",")
    lines += ["};", f"const uint32_t model_pte_len = {len(data)}u;", ""]
    out.write_text("\n".join(lines))


def psram_plan(entry_dir: Path, files: list) -> list[dict]:
    """The sidecar's psram list: each file at the next 4 KiB boundary from the
    start of PSRAM, with its size, sha256 and zlib CRC-32."""
    import zlib
    out, off = [], 0
    if len(files) > PSRAM_MAX_FILES:
        raise BuildError(f"psram lists {len(files)} files; the image takes at most {PSRAM_MAX_FILES}")
    for item in files:
        rel = item["file"] if isinstance(item, dict) else str(item)
        p = entry_dir / rel
        if not p.is_file():
            raise BuildError(f"psram names {rel}, which is not a file in the entry")
        data = p.read_bytes()
        if data[:40].startswith(b"version https://git-lfs"):
            raise BuildError(f"{rel} is a git-lfs pointer; run `git lfs pull` first")
        out.append({"file": rel, "offset": off, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(),
                    "crc32": f"0x{zlib.crc32(data) & 0xFFFFFFFF:08x}"})
        off = memmaps.align_up(off + len(data), PSRAM_ALIGN)
    if off > PSRAM_BYTES:
        raise BuildError(f"the psram files take {off:,} B; the DK-E8's PSRAM holds {PSRAM_BYTES:,}")
    return out


def psram_source(regions: list[dict], out: Path) -> None:
    """e8fw_psram_regions[]: what firmware/psram/e8fw_stage.c checks at every run."""
    lines = ["/* Generated by build.py from the sidecar's psram list. */", '#include "e8fw_psram.h"',
             "const e8fw_psram_region_t e8fw_psram_regions[] = {"]
    lines += [f"    {{0x{r['offset']:08X}u, {r['bytes']}u, {r['crc32']}u}},   /* {r['file']} */" for r in regions]
    lines += ["};", f"const uint32_t e8fw_psram_region_count = {len(regions)}u;", ""]
    out.write_text("\n".join(lines))


# ---------------------------------------------------------------- compile

def include_flags(extra: list[Path], gen: Path, tail: list[Path] | None = None) -> list[str]:
    incs = [
        FW / "hal",
        FW / "include",
        *extra,
        gen,
        ET_SRC.parent,
        ET_SRC / "runtime/core/portable_type/c10",
        ET_SRC / "third-party/flatbuffers/include",
        DRIVER / "include",
        DRIVER / "src",
        RTE_CFG,
        RTE_DEV,
        CMSIS_CORE,
        DFP_DEV / "core/common/include",
        DFP_DEV / f"soc/{SOC}/include",
        DFP_DEV / f"soc/{SOC}/include/rtss_hp",
        DFP_DEV / "system/include",
        *(tail or []),
    ]
    return [f"-I{p}" for p in incs]


def prefix_maps() -> list[str]:
    """Source paths as they appear in the image (__FILE__ strings).

    GCC applies the last matching map, so the most specific roots come last:
    firmware/ and the build directory both become `e8fw` wherever they live,
    and the dependencies become their own short names even when they sit
    inside the repository."""
    return [f"-ffile-prefix-map={ROOT}=.", f"-ffile-prefix-map={ET_SRC}=executorch",
            f"-ffile-prefix-map={PACKS}=packs", f"-ffile-prefix-map={CMSIS_DSP}=cmsis-dsp",
            f"-ffile-prefix-map={FW}=e8fw", f"-ffile-prefix-map={BUILD_ROOT}=e8fw"]


def npu_defs(npu: str) -> list[str]:
    return NPUS[npu]["defs"]


def et_extra_sources(npu: str) -> list[str]:
    return ET_EXTRA_SRCS + [f"backends/arm/third-party/ethos-u-core-driver/src/{NPUS[npu]['device']}"]


def image_stem(slug: str, npu: str = "u85") -> str:
    return f"{slug}_alif-e8{NPUS[npu]['suffix']}"


def compile_one(src: Path, obj: Path, flags: list[str]) -> None:
    is_cxx = src.suffix in (".cpp", ".cc")
    tool = TC_BIN / ("arm-none-eabi-g++" if is_cxx else "arm-none-eabi-gcc")
    lang = CXX_ONLY if is_cxx else C_ONLY
    obj.parent.mkdir(parents=True, exist_ok=True)
    pre = ["-include", str(RTE_CFG / "Pre_Include_Global.h")]
    run([tool, *COMMON, *lang, *DEFS, *pre, *flags, "-c", src, "-o", obj])   # flags carry the NPU defines


def compile_all(jobs: list[tuple[Path, Path, list[str]]]) -> None:
    with ThreadPoolExecutor(max_workers=os.cpu_count() or 4) as ex:
        list(ex.map(lambda j: compile_one(*j), jobs))


def prepare_rte() -> None:
    RTE_DEV.mkdir(parents=True, exist_ok=True)
    for name, rel in RTE_DEV_FILES.items():
        src, dst = DFP / rel, RTE_DEV / name
        if not dst.exists() or dst.read_bytes() != src.read_bytes():
            shutil.copyfile(src, dst)


def gen_schema(gen: Path) -> None:
    out = gen / "executorch/schema"
    if (out / "program_generated.h").exists() and (out / "scalar_type_generated.h").exists():
        return
    out.mkdir(parents=True, exist_ok=True)
    run([FLATC, "--cpp", "--cpp-std", "c++11", "--gen-mutable", "--scoped-enums", "-o", out,
         ET_SRC / "schema/program.fbs", ET_SRC / "schema/scalar_type.fbs"])


def cached_objects(kind: str, srcs: list[Path], flags: list[str]) -> list[Path]:
    """Objects for ExecuTorch sources, cached by source content and flags."""
    key = hashlib.sha256()
    for s in srcs:
        key.update(str(s.relative_to(ET_SRC)).encode())
        key.update(sha256(s).encode())
    key.update(" ".join(COMMON + DEFS + CXX_ONLY + C_ONLY + flags).encode())
    key.update(" ".join(prefix_maps()).encode())
    out = BUILD_ROOT / kind / key.hexdigest()[:16]
    objs = [out / (str(s.relative_to(ET_SRC)).replace("/", "__") + ".o") for s in srcs]
    if not (out / ".complete").exists():
        compile_all([(s, o, flags + prefix_maps()) for s, o in zip(srcs, objs)])
        (out / ".complete").write_text("ok\n")
    return objs


def runtime_objects(gen: Path, npu: str = "u85") -> list[Path]:
    """ExecuTorch core, q/dq kernels, the delegate and driver."""
    return cached_objects("runtime", [ET_SRC / s for s in et_core_sources() + et_extra_sources(npu)],
                          include_flags([], gen) + npu_defs(npu))


def kernel_objects(gen: Path, extra_ops: list[str], reg_cpp: Path, npu: str = "u85") -> tuple[list[Path], list[str]]:
    """Objects for CPU kernels beyond quantize/dequantize: the op sources and
    the portable util/pattern sources. The registration file is written to reg_cpp."""
    op_files = gen_kernels.generate(ET_SRC, extra_ops, reg_cpp)
    have = {ET_SRC / s for s in ET_EXTRA_SRCS}
    op_files = [f for f in op_files if f not in have]
    support = (sorted((ET_SRC / "kernels/portable/cpu/util").glob("*.cpp"))
               + sorted((ET_SRC / "kernels/portable/cpu/pattern").glob("*.cpp")))
    srcs = sorted(set(op_files + support) - have)
    return (cached_objects("kernels", srcs, include_flags([], gen) + npu_defs(npu)),
            [str(f.relative_to(ET_SRC)) for f in op_files])


# ---------------------------------------------------------------- sizing

def pools_for(info: dict) -> dict:
    """ExecuTorch pool sizes for one program (see POOL_*), rounded up to 4 KiB."""
    planned = sum(memmaps.align_up(int(n), 16) for n in info["planned"][1:])
    method = (planned + memmaps.align_up(info["unplanned_input_bytes"], 16) + POOL_FIXED
              + POOL_PER_VALUE * info["values"] + POOL_PER_DELEGATE * len(info["delegates"]))
    temp = max(TEMP_MIN, info["scratch_max"] + 64)
    # the program's manifest states the method memory ExecuTorch measured; never go below it
    man = Path(info["path"]).with_name(Path(info["path"]).stem + "_manifest.json")
    if man.exists():
        rt = int((json.loads(man.read_text()).get("sizes") or {}).get("runtime_bytes") or 0)
        method = max(method, rt + 4096)
    return {"method_pool": memmaps.align_up(method, 4096), "temp_pool": memmaps.align_up(temp, 4096),
            "planned_bytes": planned, "scratch_bytes": info["scratch_max"]}


def default_input_bytes(entry_dir: Path, run_cfg: dict) -> int:
    """Bytes of the entry's default input as the host writes it (0 if none)."""
    inp = entry_dir / run_cfg.get("default_input", "")
    if not run_cfg.get("default_input") or not inp.is_file():
        return 0
    spec = importlib.util.spec_from_file_location("e8link_for_build", E8LINK)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    data = mod.read_input(inp, run_cfg["input_kind"], run_cfg.get("sample_rate", 16000),
                          columns=run_cfg.get("columns"), npz_key=run_cfg.get("npz_key"),
                          channels=run_cfg.get("channels"))
    pre = run_cfg.get("prescale")
    if pre and run_cfg["input_kind"] == "rgb888":
        # run.py shrinks such an image on the host to the size the entry's C resize makes
        import prescale
        tw, th = prescale.target_size(pre, data.width, data.height)
        if tw * th < data.width * data.height:
            return tw * th * 3
    return len(data.data)


def plan_memory(cfg: dict, info: dict, entry_dir: Path) -> dict:
    """Pool sizes, zone sizes and the reserves the build checks after linking.

    cfg["output_bytes"] is the output reserve in zone B (default 64 KiB)."""
    name = cfg.get("memory_map", memmaps.DEFAULT_MAP)
    if name not in memmaps.MAPS:
        raise BuildError(f"memory_map {name!r} is not one of {', '.join(memmaps.MAPS)}")
    pools = pools_for(info) if info is not None else {
        "method_pool": 0, "temp_pool": 0, "planned_bytes": 0, "scratch_bytes": 0}
    run_cfg = cfg["run"]
    # A rebuild from the shipped sidecar skips the default-input check: the
    # image it reproduces already passed it, and the check would need Pillow
    # to measure an image input.
    in_bytes = int(run_cfg.get("input_bytes", 0))
    if cfg.get("check_default_input", True):
        in_bytes = max(in_bytes, default_input_bytes(entry_dir, run_cfg))
    out_bytes = int(cfg.get("output_bytes", run_cfg.get("output_bytes", DEFAULT_OUTPUT_RESERVE)))
    zone_b_need = pools["method_pool"] + pools["temp_pool"] + memmaps.CYCLE_LOG_BYTES + out_bytes
    if cfg.get("input_in_psram"):
        # the host writes the input below the landing buffer, before the pools are used
        zone_b_need = max(zone_b_need, memmaps.align_up(in_bytes, 64) + 64 + PSRAM_LANDING_BYTES)
    elif cfg.get("pte_in_psram"):
        zone_b_need = max(zone_b_need, PSRAM_LANDING_BYTES)
    (a0, an), (b0, bn) = memmaps.zones(name, zone_b_need)
    if zone_b_need > bn:
        raise BuildError(
            f"memory map {name}: zone B is {bn:,} B but the pools need {pools['method_pool']:,} (method) + "
            f"{pools['temp_pool']:,} (temp) + {memmaps.CYCLE_LOG_BYTES:,} (cycle log) + {out_bytes:,} (output) B"
            + ("; the full8 map has room" if name == "zoneAB" else ""))
    return {"map": name, "pools": pools, "input_bytes": in_bytes, "output_bytes": out_bytes,
            "zone_a": (a0, an), "zone_b": (b0, bn), "zone_b_need": zone_b_need}


# ---------------------------------------------------------------- entry config

def resolve_entry(entry: str) -> str:
    entry = entry.strip().rstrip("/")
    p = Path(entry)
    if p.is_absolute() or p.exists():
        p = p.resolve()
        if p.is_relative_to(CATALOG):
            entry = str(p.relative_to(CATALOG))
    entry = entry.removeprefix("catalog/")
    if not (CATALOG / entry / "metadata.yaml").is_file():
        raise BuildError(f"no catalog entry {entry}")
    return entry


def sidecar_path(entry: str) -> Path:
    slug = entry.split("/")[-1]
    return CATALOG / entry / "arm" / "prebuilt" / f"{slug}_alif-e8.json"


def no_image_reason(entry: str) -> str | None:
    """Why an entry has no DK-E8 image (no_image.json), or None if it has one."""
    if sidecar_path(entry).exists():
        return None
    data = json.loads((HERE / "no_image.json").read_text())
    return data["reasons"].get(data["entries"].get(entry, ""))


def u55_program(pte: str) -> str:
    """The Ethos-U55-256 program beside an entry's Ethos-U85 program."""
    if not pte.endswith(NPUS["u85"]["pte"]):
        raise BuildError(f"{pte} is not an Ethos-U85 program; no Ethos-U55-256 program to pair it with")
    return pte[: -len(NPUS["u85"]["pte"])] + NPUS["u55"]["pte"]


def config_from_sidecar(entry: str, npu: str = "u85") -> dict:
    """The build settings the shipped image was made with. For npu "u55", the
    same settings around the entry's Ethos-U55-256 program, whose memory plan
    is its own (build_any_map picks the layout)."""
    side_p = sidecar_path(entry)
    if not side_p.exists():
        raise BuildError(f"{entry} has no DK-E8 image (no arm/prebuilt/{side_p.name})")
    side = json.loads(side_p.read_text())
    cfg = {k: side[k] for k in ("pte", "memory_map", "run") if k in side}
    cfg["defines"] = side.get("defines", {})
    cfg["cmake_vars"] = side.get("cmake_vars", {})
    cfg["bulk_sources"] = side.get("bulk_sources", [])
    for k in ("runtime", "link", "pte_in_psram", "input_in_psram"):
        if k in side:
            cfg[k] = side[k]
    if side.get("runtime") == "none":
        cfg["program"] = {"ethosu_delegates": side["program"]["ethosu_delegates"]}
    if side.get("psram"):
        cfg["psram"] = [{"file": r["file"]} for r in side["psram"]]
    cfg["check_default_input"] = False
    # Zone B holds the pools, the cycle log and the output; the output room the
    # image was built with is what sizes zone B in the full8 layout.
    cfg["output_bytes"] = side["memory"]["output_cap"]
    # The reserve the image asked for, which --npu u55 builds from. Rebuilding
    # with the whole output room reproduces the image; the sidecar keeps the
    # reserve it recorded, so a rebuilt sidecar is the shipped one.
    cfg["output_reserve"] = side["memory"].get("output_reserve", side["memory"]["output_cap"])
    if npu != "u85":
        cfg["pte"] = u55_program(cfg["pte"])
        # the reserve the image asked for, not the room its own pools left over
        cfg["output_bytes"] = side["memory"].get("output_reserve", side["memory"]["output_cap"])
        # a smaller layout the sidecar names for the Ethos-U55-256 program, so that
        # image runs on a board whose SRAM1 is off
        cfg["memory_map"] = side.get("u55_memory_map", cfg["memory_map"])
    cfg["npu"] = npu
    return cfg


def build_any_map(entry: str, cfg: dict, out_dir: Path) -> tuple[dict, dict]:
    """build() in the configured memory layout, or, for an Ethos-U55 image whose
    program does not fit it, in the next larger one."""
    maps = [cfg.get("memory_map", memmaps.DEFAULT_MAP)]
    if cfg.get("npu", "u85") != "u85":
        maps += [m for m in memmaps.MAPS if m not in maps]
    for i, name in enumerate(maps):
        try:
            return build(entry, {**cfg, "memory_map": name}, out_dir)
        except BuildError:
            if i == len(maps) - 1:
                raise
    raise BuildError("no memory layout")


# ---------------------------------------------------------------- image

def build(entry: str, cfg: dict, out_dir: Path) -> tuple[dict, dict]:
    """Build one image into out_dir as <slug>_alif-e8.elf, .json (sidecar) and
    .map (<slug>_alif-e8-u55.* for cfg["npu"] == "u55"). Returns the sidecar and
    every build input with its sha256."""
    check_deps()
    npu = cfg.get("npu", "u85")
    if npu not in NPUS:
        raise BuildError(f"npu {npu!r} is not one of {', '.join(NPUS)}")
    entry_dir = CATALOG / entry
    arm_dir = entry_dir / "arm"
    slug = entry.split("/")[-1]
    pte = entry_dir / cfg["pte"]
    if not pte.exists():
        raise BuildError(f"missing program {pte}")
    runtime = cfg.get("runtime", "executorch")
    if runtime not in ("executorch", "none"):
        raise BuildError(f"runtime {runtime!r} is not executorch or none")
    native = runtime == "none"          # the app drives the Ethos-U85 itself; no ExecuTorch
    if native and npu != "u85":
        raise BuildError("an image with runtime none is built for the Ethos-U85 only")
    unknown_link = set(cfg.get("link") or {}) - set(LINK_SYMBOLS)
    if unknown_link:
        raise BuildError(f"link names {sorted(unknown_link)}; known: {', '.join(LINK_SYMBOLS)}")

    pte_in_psram, input_in_psram = bool(cfg.get("pte_in_psram")), bool(cfg.get("input_in_psram"))
    if (pte_in_psram or input_in_psram) and native:
        raise BuildError("pte_in_psram and input_in_psram are for ExecuTorch images; "
                         "an app that drives the NPU itself places its own PSRAM files")
    info = None if native else pteinfo.read(pte)
    mem = plan_memory(cfg, info, entry_dir)
    psram_files = list(cfg.get("psram") or [])
    if pte_in_psram:   # the program is PSRAM file 0
        psram_files = [{"file": cfg["pte"]}] + [f for f in psram_files if (f["file"] if isinstance(f, dict) else str(f)) != cfg["pte"]]
    psram = psram_plan(entry_dir, psram_files)
    psram_image = pte_in_psram or input_in_psram
    psram_in_off = memmaps.align_up(psram[-1]["offset"] + psram[-1]["bytes"], PSRAM_ALIGN) if psram else 0

    stem = image_stem(slug, npu)
    build_dir = BUILD_ROOT / (slug + NPUS[npu]["suffix"])
    gen = BUILD_ROOT / "gen"
    driver_srcs = [DRIVER / s for s in DRIVER_SRCS + [f"src/{NPUS[npu]['device']}"]]
    with locked("cache"):
        prepare_rte()
        if native:
            rt_objs = cached_objects("driver", driver_srcs, include_flags([], gen) + npu_defs(npu))
        else:
            gen_schema(gen)
            rt_objs = runtime_objects(gen, npu)

    ce = cmake_entry(arm_dir, cfg.get("cmake_vars"))
    app_srcs = ce["sources"]
    if build_dir.exists():
        shutil.rmtree(build_dir / "obj", ignore_errors=True)
    (build_dir / "obj").mkdir(parents=True, exist_ok=True)
    pte_c = build_dir / f"{slug}_pte.c"
    pte_source(pte, pte_c, in_psram=pte_in_psram)
    fw_srcs = NATIVE_FW_SRCS if native else FW_SRCS
    psram_c = build_dir / f"{slug}_psram.c"
    psram_srcs, psram_incs = [], []
    if psram or psram_image:
        psram_source(psram, psram_c)
        psram_srcs = PSRAM_SRCS + PSRAM_DFP_SRCS + ([PSRAM_IMAGE_SRC] if psram_image else []) + [psram_c]
        psram_incs = [PSRAM_DIR, DFP / "drivers/include"]
    extra_ops = sorted(set(info["cpu_operators"])) if info else []
    k_objs, k_files, extra_srcs = [], [], []
    if extra_ops:
        reg_cpp = build_dir / "e8fw_extra_kernels.cpp"
        with locked("cache"):
            k_objs, k_files = kernel_objects(gen, extra_ops, reg_cpp, npu)
        extra_srcs = [reg_cpp]

    pool_defs = {"E8FW_METHOD_POOL": f"0x{mem['pools']['method_pool']:08X}u",
                 "E8FW_TEMP_POOL": f"0x{mem['pools']['temp_pool']:08X}u"}
    if psram_image:
        pool_defs["E8FW_LANDING_BYTES"] = f"0x{PSRAM_LANDING_BYTES:08X}u"
    if input_in_psram:
        pool_defs["E8FW_PSRAM_INPUT"] = "1"
        pool_defs["E8FW_PSRAM_INPUT_OFFSET"] = f"0x{psram_in_off:08X}u"
    all_defs = {**ce["defines"], **cfg.get("defines", {})}       # the image's settings win over CMakeLists
    entry_defs = ([f"-DE8FW_ENTRY=\"{entry}\""] + [f"-D{k}={v}" for k, v in sorted(pool_defs.items())]
                  + [f"-D{k}={v}" if v != "" else f"-D{k}" for k, v in sorted(all_defs.items())])
    libs = ce["libraries"]
    lib_pub = [p for lib in libs for p in lib["includes"]["PUBLIC"]]
    flags = include_flags(ce["includes"] + psram_incs, gen, lib_pub) + npu_defs(npu) + entry_defs + prefix_maps()
    lib_flags = {}
    for lib in libs:
        lf = (include_flags(ce["includes"], gen, lib["includes"]["PUBLIC"] + lib["includes"]["PRIVATE"])
              + npu_defs(npu) + entry_defs
              + [f"-D{k}={v}" if v != "" else f"-D{k}" for k, v in sorted(lib["defines"]["PRIVATE"].items())]
              + lib.get("options", []) + prefix_maps())
        for src in lib["sources"]:
            lib_flags[src] = lf
    lib_srcs = [src for lib in libs for src in lib["sources"]]
    bulk = set(cfg.get("bulk_sources", []))
    unknown = bulk - {p.name for p in app_srcs}
    if unknown:
        raise BuildError(f"bulk_sources names {sorted(unknown)}, which are not among the entry's sources")
    jobs, objs = [], []
    for i, s in enumerate(app_srcs + fw_srcs + DFP_SRCS + psram_srcs + extra_srcs + lib_srcs + [pte_c]):
        # an app source listed in bulk_sources keeps its rodata and zero-initialised
        # data in SRAM zone A (.e8_bulk_ro / .e8_bulk) instead of DTCM
        tag = ".bulk" if s in app_srcs and s.name in bulk else ""
        o = build_dir / "obj" / f"{i:03d}_{s.stem}{tag}.o"
        jobs.append((s, o, lib_flags.get(s, flags) + ce["options"].get(s, [])))
        objs.append(o)
    compile_all(jobs)
    if psram_image:
        # The NPU reaches the PSRAM only through its external AXI port: this image's
        # ethosu_config_select (firmware/psram/e8fw_psram_image.c) picks the port per
        # address, so the glue's SRAM-only one becomes weak in this image's object.
        glue = next(o for (s, o, _f) in jobs if s == FW / "runtime/ethosu_glue.c")
        run([TC_BIN / "arm-none-eabi-objcopy", "--weaken-symbol=ethosu_config_select", glue])

    out_dir.mkdir(parents=True, exist_ok=True)
    elf = out_dir / f"{stem}.elf"
    tmp_elf = build_dir / elf.name
    map_file = build_dir / f"{stem}.map"
    mem_ld = build_dir / "e8fw_memory.ld"
    mem_ld.write_text(memmaps.memory_ld(mem["map"], mem["zone_b_need"]))
    run([TC_BIN / "arm-none-eabi-g++", *ARCH, f"-L{build_dir}", "-T", LINKER_SCRIPT,
         "--specs=nano.specs", "--specs=nosys.specs", "-Wl,--gc-sections", "-Wl,--no-warn-rwx-segments",
         "-Wl,--build-id=none", f"-Wl,-Map={map_file}", "-u", "_printf_float",
         *(f"-Wl,--defsym={LINK_SYMBOLS[k]}={int(v)}" for k, v in sorted((cfg.get("link") or {}).items())),
         *([f"-Wl,--defsym=model_pte=0x{PSRAM_BASE + psram[0]['offset']:08X}"] if pte_in_psram else []),
         *(["-Wl,--wrap=e8fw_npu_init"] if psram_image else []),
         *objs, *rt_objs, *k_objs, "-lstdc++", "-lm", "-o", tmp_elf])
    shutil.copyfile(tmp_elf, elf)

    sections = {}
    for line in run([TC_BIN / "arm-none-eabi-size", "-A", elf]).splitlines():
        parts = line.split()
        if len(parts) == 3 and parts[1].isdigit():
            sections[parts[0]] = {"size": int(parts[1]), "addr": int(parts[2])}
    syms = {}
    for line in run([TC_BIN / "arm-none-eabi-nm", elf]).splitlines():
        parts = line.split()
        if len(parts) == 3:
            syms[parts[2]] = int(parts[0], 16)

    in_start, in_end = syms["__e8_input_start"], syms["__e8_input_end"]
    if input_in_psram:
        # the host writes the input at the start of zone B, below the landing buffer
        in_start, in_end = syms["__e8_zone_b_start"], syms["__e8_zone_b_end"] - PSRAM_LANDING_BYTES
    room = in_end - ((in_start + 63) & ~63)
    if room < mem["input_bytes"]:
        raise BuildError(f"memory map {mem['map']}: zone A leaves {room:,} B for the input after the program "
                         f"and bulk buffers; the default input needs {mem['input_bytes']:,} B"
                         + ("; the full8 map has room" if mem["map"] == "zoneAB" else ""))
    out_cap = syms["__e8_zone_b_end"] - syms["__e8_zone_b_start"] - mem["zone_b_need"] + mem["output_bytes"]

    sidecar = {
        "contract": CONTRACT_VERSION,
        "entry": entry,
        "image": elf.name,
        "image_sha256": sha256(elf),
        "pte": str(pte.relative_to(entry_dir)),
        "pte_sha256": sha256(pte),
        "pte_bytes": pte.stat().st_size,
        "npu": npu,
        "target": {"board": "Alif DK-E8", "core": "Cortex-M55 HP", "npu": NPUS[npu]["name"], "jlink_device": JLINK_DEVICE},
        "memory_map": mem["map"],
        "needs_sram1": memmaps.MAPS[mem["map"]]["needs_sram1"],
        "memory": {
            "map": mem["map"],
            "mailbox": syms["e8fw_mailbox"],
            "pte": syms["model_pte"],
            "input_start": in_start,
            "input_end": in_end,
            "zone_b_start": syms["__e8_zone_b_start"],
            "zone_b_end": syms["__e8_zone_b_end"],
            "stack_top": syms["__StackTop"],
            "bulk_bytes": syms["__e8_bulk_end"] - syms["__e8_bulk_start"] + sections.get(".e8_bulk_ro", {}).get("size", 0),
            "method_pool": mem["pools"]["method_pool"],
            "temp_pool": mem["pools"]["temp_pool"],
            "output_cap": out_cap,
            "output_reserve": cfg.get("output_reserve", mem["output_bytes"]),
        },
        "sections": {k: v for k, v in sections.items() if v["size"] and k in
                     (".vectors", ".text", ".rodata", ".data", ".bss", ".heap", ".stack", ".model_pte",
                      ".e8_bulk_ro", ".e8_bulk", ".ARM.exidx")},
        "program": ({"planned_bytes": 0, "scratch_bytes": 0,
                     "ethosu_delegates": int((cfg.get("program") or {}).get("ethosu_delegates", 1)),
                     "cpu_operators": []} if native else
                    {"planned_bytes": mem["pools"]["planned_bytes"], "scratch_bytes": info["scratch_max"],
                     "ethosu_delegates": info["ethosu_delegates"], "cpu_operators": info["cpu_operators"]}),
        "run": cfg["run"],
        "defines": cfg.get("defines", {}),
        "cmake_defines": ce["defines"],
        "cmake_vars": cfg.get("cmake_vars", {}),
        "bulk_sources": sorted(bulk),
    }
    if native:
        sidecar["runtime"] = "none"
    if psram:
        sidecar["psram"] = psram
        sidecar["memory"]["stage"] = syms["e8fw_stage"]
    if pte_in_psram:
        sidecar["pte_in_psram"] = True
    if input_in_psram:
        sidecar["input_in_psram"] = True
        sidecar["memory"]["psram_input"] = PSRAM_BASE + psram_in_off
    if psram_image:
        sidecar["memory"]["landing"] = syms["__e8_zone_b_end"] - PSRAM_LANDING_BYTES
    if cfg.get("link"):
        sidecar["link"] = {k: int(v) for k, v in sorted(cfg["link"].items())}
    if npu == "u85" and cfg.get("u55_memory_map"):
        sidecar["u55_memory_map"] = cfg["u55_memory_map"]
    # Every build input with its sha256. The sidecar names only the entry's own
    # files (paths relative to the entry) and carries the digest of the full list.
    inputs = {source_label(p, entry_dir): sha256(p)
              for p in app_srcs + lib_srcs + fw_srcs + FW_HDRS + [LINKER_SCRIPT, MEMMAPS]}
    if native:   # named from the ExecuTorch tree, wherever deps/ sits (as the kernel sources below)
        inputs.update({f"executorch/{p.relative_to(ET_SRC)}": sha256(p) for p in driver_srcs})
    if psram or psram_image:
        inputs.update({source_label(p, entry_dir): sha256(p) for p in PSRAM_SRCS + PSRAM_HDRS + [psram_c]
                       + ([PSRAM_IMAGE_SRC] if psram_image else [])})
    inputs.update({f"executorch/{k}": sha256(ET_SRC / k) for k in k_files})
    if extra_ops:   # the generator writes the registration those kernels are called through
        inputs[source_label(HERE / "gen_kernels.py", entry_dir)] = sha256(HERE / "gen_kernels.py")
    sidecar["sources"] = {k[len("entry/"):]: v for k, v in inputs.items() if k.startswith("entry/")}
    sidecar["build_inputs_sha256"] = inputs_digest(inputs)
    sidecar["tools"] = tool_versions()
    if out_dir.resolve() != (arm_dir / "prebuilt").resolve():
        shutil.copyfile(map_file, out_dir / map_file.name)
    (out_dir / f"{stem}.json").write_text(json.dumps(sidecar, indent=2) + "\n")
    return sidecar, inputs


def inputs_digest(inputs: dict) -> str:
    return hashlib.sha256(json.dumps(sorted(inputs.items()), separators=(",", ":")).encode()).hexdigest()


def entries_with_images() -> list[str]:
    return sorted(str(p.parents[2].relative_to(CATALOG)) for p in CATALOG.glob("*/*/arm/prebuilt/*_alif-e8.json"))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("entry", nargs="?", help="catalog entry, e.g. audio/ds-cnn-s")
    ap.add_argument("--out", type=Path, help="output directory (default: the entry's arm/build/alif-e8/)")
    ap.add_argument("--into-prebuilt", action="store_true",
                    help="write the image and sidecar into the entry's arm/prebuilt/, replacing the shipped ones")
    ap.add_argument("--npu", default="u85", choices=sorted(NPUS),
                    help="u85: the global Ethos-U85-256 (the shipped image); u55: the M55-HP's core-local "
                         "Ethos-U55-256, around the entry's _ethosu55-256.pte")
    ap.add_argument("--list", action="store_true", help="list the entries that have a DK-E8 image")
    ap.add_argument("--fetch-deps", action="store_true",
                    help="fetch the missing pinned dependencies into boards/alif-e8/deps/ and stop "
                         "(a build does this itself)")
    ap.add_argument("--check-deps", action="store_true",
                    help="report which pinned dependencies are in place, fetch nothing; exit 1 if any is missing")
    a = ap.parse_args()
    if a.into_prebuilt and a.npu != "u85":
        print("error: only the Ethos-U85 image ships in arm/prebuilt/", file=sys.stderr)
        return 2
    if a.fetch_deps or a.check_deps:
        if a.entry or a.list:
            ap.error("--fetch-deps and --check-deps take no entry")
        missing = pinned_deps.ensure(fetch=not a.check_deps)
        if missing:
            print("missing: " + "; ".join(missing))
            return 1
        print(f"deps ready in {pinned_deps.DEPS}")
        return 0
    if a.list or not a.entry:
        print("\n".join(entries_with_images()))
        return 0
    try:
        entry = resolve_entry(a.entry)
        if not sidecar_path(entry).exists():
            why = no_image_reason(entry)
            if why is None:
                raise BuildError(f"{entry} has no DK-E8 image (no arm/prebuilt/{sidecar_path(entry).name})")
            print(f"{entry} has no DK-E8 image: {why}.", file=sys.stderr)
            return 1
        cfg = config_from_sidecar(entry, a.npu)
        # Fetch what is missing; say nothing about what is already in place.
        missing = pinned_deps.ensure(fetch=True, log=lambda line: None)
        if missing:
            raise BuildError("missing " + "; ".join(missing))
        slug = entry.split("/")[-1]
        shipped = CATALOG / entry / "arm" / "prebuilt" / f"{image_stem(slug, a.npu)}.elf"
        shipped_sha = sha256(shipped) if shipped.exists() else None
        out = (CATALOG / entry / "arm" / "prebuilt") if a.into_prebuilt else (
            a.out or CATALOG / entry / "arm" / "build" / f"alif-e8{NPUS[a.npu]['suffix']}")
        s, _ = build_any_map(entry, cfg, out.resolve())
    except BuildError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    t, m = s["sections"], s["memory"]
    img = (out / s["image"]).resolve()
    print(f"image   {img.relative_to(ROOT) if img.is_relative_to(ROOT) else img}")
    print(f"sha256  {s['image_sha256']}")
    if a.into_prebuilt:
        print("        written into arm/prebuilt/")
    elif shipped_sha == s["image_sha256"]:
        print("        identical to the shipped arm/prebuilt/" + s["image"])
    elif shipped_sha:
        print(f"        differs from the shipped arm/prebuilt/{s['image']} (sha256 {shipped_sha})")
    print(f"program {s['pte']}  ({s['pte_bytes']:,} B)" + ("  (no ExecuTorch: the app drives the NPU)"
                                                            if s.get("runtime") == "none" else ""))
    for r in s.get("psram", []):
        print(f"psram   {r['file']}  ({r['bytes']:,} B at 0x{0xA0000000 + r['offset']:08X}, CRC-32 {r['crc32']})")
    print(f"layout  {s['memory_map']}  method pool {m['method_pool']:,} B, temp pool {m['temp_pool']:,} B, "
          f"input room {m['input_end'] - m['input_start']:,} B, output room {m['output_cap']:,} B")
    print("itcm    {:,} of 262,144 B".format(t.get(".text", {}).get("size", 0) + t.get(".vectors", {}).get("size", 0)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
