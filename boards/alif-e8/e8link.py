# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Analog Devices, Inc.
"""Load and run a sample-mode firmware image on an Alif DK-E8 over J-Link.

Standard library plus `pylink-square`. Nothing here computes a feature or
touches a model: the host reads the input file's samples or pixels, writes them
to the board, starts the image and reads back one result line.

The memory contract (the 4 KiB mailbox at the start of DTCM) is described in
README.md next to this file.
"""
from __future__ import annotations

import ctypes
import hashlib
import json
import struct
import time
import wave
import zlib
from dataclasses import dataclass, field
from pathlib import Path

# ---- mailbox layout (version 2) ------------------------------------------------

MAGIC = 0x57463845          # 'E8FW'
VERSION = 2
GO = 0xC0DE0001
STATE_NAMES = {0: "boot", 1: "waiting", 2: "running", 3: "done", 4: "error", 5: "staging"}
STATE_STAGING = 5           # firmware/psram/e8fw_psram.h: the image waits for the host to fill its PSRAM
IN_PCM16, IN_RGB888, IN_F32, IN_BYTES = 1, 2, 3, 4
OUT_NONE, OUT_PCM16, OUT_F32, OUT_TEXT, OUT_BYTES = 0, 1, 2, 3, 4
MAILBOX_BYTES = 0x1000
ERRORS = {0: "none", 1: "no go", 2: "input", 3: "program load", 4: "method", 5: "execute",
          6: "npu init", 7: "cpu fault", 8: "app exited", 9: "runtime abort",
          10: "external memory", 11: "staging"}

# name: (offset, struct format)
FIELDS = {
    "magic": (0x000, "<I"), "version": (0x004, "<I"), "state": (0x008, "<I"), "go": (0x00C, "<I"),
    "pte_addr": (0x010, "<I"), "pte_len": (0x014, "<I"),
    "in_addr": (0x018, "<I"), "in_len": (0x01C, "<I"), "in_format": (0x020, "<I"),
    "in_w": (0x024, "<I"), "in_h": (0x028, "<I"), "in_rate": (0x02C, "<I"),
    "out_addr": (0x030, "<I"), "out_cap": (0x034, "<I"), "out_len": (0x038, "<I"),
    "out_format": (0x03C, "<I"), "out_lead": (0x040, "<I"), "pte_crc32": (0x044, "<I"),
    "npu_invocations": (0x048, "<I"), "npu_cycles_last": (0x04C, "<I"),
    "npu_cycles_total": (0x050, "<Q"), "npu_cycles_min": (0x058, "<I"), "npu_cycles_max": (0x05C, "<I"),
    "npu_active_last": (0x060, "<I"), "mac_active_last": (0x064, "<I"),
    "error": (0x068, "<I"), "et_error": (0x06C, "<I"), "cpu_cycles_total": (0x070, "<Q"),
    "fault_pc": (0x078, "<I"), "log_len": (0x07C, "<I"),
    "cycles_log_addr": (0x080, "<I"), "cycles_log_n": (0x084, "<I"), "cycles_log_cap": (0x088, "<I"),
    "npu_active_total": (0x090, "<Q"), "mac_active_total": (0x098, "<Q"),
    "exec_calls": (0x0A0, "<I"), "exec_cycles_last": (0x0A4, "<I"), "exec_cycles_total": (0x0A8, "<Q"),
    "exec_cycles_min": (0x0B0, "<I"), "exec_cycles_max": (0x0B4, "<I"),
    "exec_log_addr": (0x0B8, "<I"), "exec_log_n": (0x0BC, "<I"), "exec_log_cap": (0x0C0, "<I"),
    "warm_req": (0x08C, "<I"), "timing": (0x0C4, "<I"), "exec_cold_cycles": (0x0C8, "<I"),
    "warm_calls": (0x0CC, "<I"), "warm_cycles_p50": (0x0D0, "<I"), "warm_cycles_min": (0x0D4, "<I"),
    "warm_cycles_max": (0x0D8, "<I"), "warm_npu_calls": (0x0DC, "<I"), "warm_npu_cycles_total": (0x0E0, "<Q"),
}
# warm_req: 0 = the image's default number of warm calls, WARM_OFF = none.
WARM_OFF = 0xFFFFFFFF
# timing flags (the image sets them after its first call)
TIMING_FLAGS = {1: "warm", 2: "same_output", 4: "input_not_restorable", 8: "budget", 16: "output_differed",
                32: "saturated"}


def timing_flags(v: int) -> list[str]:
    return [name for bit, name in TIMING_FLAGS.items() if v & bit]
RESULT_OFF, RESULT_CAP = 0x100, 512
LOG_OFF, LOG_CAP = 0x300, 3328

# SRAM1, which an image built for the "full8" memory map needs powered.
SRAM1_PROBES = (0x02400000, 0x025FFFF0, 0x027FFFF0)

# Where an image may put anything, per memory map: [start, end) ranges. ITCM and
# DTCM, then the SRAM windows of the map. Every loadable segment, the mailbox,
# the input and zone B must sit inside one of them, or nothing is written.
ITCM_RANGE = (0x00000000, 0x00040000)
DTCM_RANGE = (0x20000000, 0x20100000)
MAP_RANGES = {
    "zoneAB": (ITCM_RANGE, DTCM_RANGE, (0x02020000, 0x02130000), (0x02200000, 0x02400000)),
    "full8": (ITCM_RANGE, DTCM_RANGE, (0x02001000, 0x02800000)),
}

# Cortex-M system registers the loader writes before starting the image.
VTOR, MPU_CTRL, CFSR = 0xE000ED08, 0xE000ED94, 0xE000ED28
SYST_CSR, NVIC_ICER, NVIC_ICPR, NVIC_WORDS = 0xE000E010, 0xE000E180, 0xE000E280, 16
# Data cache geometry (CSSELR selects, CCSIDR describes) and clean+invalidate by set/way.
CSSELR, CCSIDR, DCCISW = 0xE000ED84, 0xE000ED80, 0xE000EF74


# ---- external memory (firmware/psram/e8fw_psram.h) --------------------------------

PSRAM_BASE = 0xA0000000
STAGE_MAGIC = 0x52533845    # 'E8SR'
STAGE_CMD_CHUNK, STAGE_CMD_DONE, STAGE_CMD_ABORT = 1, 2, 3
STAGE_FIELDS = {"magic": 0x00, "version": 0x04, "need": 0x08, "buf": 0x0C, "buf_len": 0x10, "dst_base": 0x14,
                "timeout_s": 0x18, "ack_seq": 0x1C, "ack_rc": 0x20, "ack_fnv": 0x24, "bytes": 0x28,
                "staged": 0x2C, "cmd": 0x30, "seq": 0x34, "dst_off": 0x38, "len": 0x3C, "fnv": 0x40,
                "device_id": 0x44}
STAGE_CRC_OFF, STAGE_MAX_REGIONS = 0x48, 8
STAGE_BYTES = STAGE_CRC_OFF + 4 * STAGE_MAX_REGIONS
STAGE_ERRORS = {-1: "the device timed out waiting for the host", -2: "aborted",
                -3: "a chunk did not fit the landing buffer or the PSRAM", -4: "PSRAM read back differently"}


def parse_stage(raw: bytes) -> dict:
    st = {k: struct.unpack_from("<I", raw, off)[0] for k, off in STAGE_FIELDS.items()}
    st["crc"] = list(struct.unpack_from(f"<{STAGE_MAX_REGIONS}I", raw, STAGE_CRC_OFF))
    return st


def fnv1a32(data: bytes) -> int:
    h = 2166136261
    for b in data:
        h = ((h ^ b) * 16777619) & 0xFFFFFFFF
    return h


def parse_mailbox(raw: bytes) -> dict:
    mb = {k: struct.unpack_from(fmt, raw, off)[0] for k, (off, fmt) in FIELDS.items()}
    mb["result"] = raw[RESULT_OFF:RESULT_OFF + RESULT_CAP].split(b"\0", 1)[0].decode("utf-8", "replace")
    n = mb["log_len"]
    ring = raw[LOG_OFF:LOG_OFF + LOG_CAP]
    if n <= LOG_CAP:
        log = ring[:n]
    else:
        start = n % LOG_CAP
        log = ring[start:] + ring[:start]
    mb["log"] = log.decode("utf-8", "replace")
    return mb


# ---- ELF32 PT_LOAD reader --------------------------------------------------------

@dataclass
class Segment:
    addr: int
    data: bytes


def elf_segments(path: Path) -> tuple[list[Segment], int]:
    """Loadable segments with file bytes (physical address, bytes) and the entry point."""
    b = path.read_bytes()
    if b[:4] != b"\x7fELF" or b[4] != 1 or b[5] != 1:
        raise ValueError(f"{path} is not a little-endian ELF32 file")
    e_entry, e_phoff = struct.unpack_from("<II", b, 0x18)
    e_phentsize, e_phnum = struct.unpack_from("<HH", b, 0x2A)
    segs = []
    for i in range(e_phnum):
        p_type, p_offset, _vaddr, p_paddr, p_filesz, _memsz, _flags, _align = struct.unpack_from(
            "<8I", b, e_phoff + i * e_phentsize)
        if p_type == 1 and p_filesz:
            segs.append(Segment(p_paddr, b[p_offset:p_offset + p_filesz]))
    return segs, e_entry


# ---- inputs ----------------------------------------------------------------------

@dataclass
class Input:
    path: Path
    fmt: int
    data: bytes
    rate: int = 0
    width: int = 0
    height: int = 0
    note: str = ""

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.path.read_bytes()).hexdigest()


def _npy_floats(raw: bytes, where: str) -> tuple[list[float], list[int]]:
    """Values (C order) and shape of a .npy array of a numeric dtype, standard library only."""
    import array
    import ast
    if raw[:6] != b"\x93NUMPY":
        raise ValueError(f"{where}: not a .npy array")
    major = raw[6]
    if major == 1:
        hlen, hstart = struct.unpack_from("<H", raw, 8)[0], 10
    else:
        hlen, hstart = struct.unpack_from("<I", raw, 8)[0], 12
    hdr = ast.literal_eval(raw[hstart:hstart + hlen].decode("latin1"))
    descr, shape = hdr["descr"], list(hdr["shape"])
    codes = {"f4": "f", "f8": "d", "i1": "b", "u1": "B", "i2": "h", "u2": "H", "i4": "i", "u4": "I",
             "i8": "q", "u8": "Q"}
    if descr[0] not in "<|=" or descr[1:] not in codes:
        raise ValueError(f"{where}: dtype {descr} is not a little-endian numeric type")
    a = array.array(codes[descr[1:]])
    if a.itemsize != int(descr[2:]):
        raise ValueError(f"{where}: dtype {descr} has no matching array type on this host")
    data = raw[hstart + hlen:]
    n = 1
    for d in shape:
        n *= d
    a.frombytes(data[:n * a.itemsize])
    vals = [float(v) for v in a]
    if hdr.get("fortran_order") and len(shape) > 1:
        # Stored first axis fastest: gather into C order (last axis fastest).
        fstride, k = [], 1
        for d in shape:
            fstride.append(k)
            k *= d
        out = []
        for i in range(n):
            off, rem = 0, i
            for ax in range(len(shape) - 1, -1, -1):
                off += (rem % shape[ax]) * fstride[ax]
                rem //= shape[ax]
            out.append(vals[off])
        vals = out
    return vals, shape


def _rows_to_f32(rows: list[list[float]], path: Path, note: str) -> "Input":
    import array
    if not rows or not rows[0]:
        raise ValueError(f"{path}: no numeric values")
    w = len(rows[0])
    if any(len(r) != w for r in rows):
        raise ValueError(f"{path}: rows have different lengths")
    a = array.array("f", [v for r in rows for v in r])
    if a.itemsize != 4:
        raise ValueError("this host has no 4-byte float array type")
    if struct.pack("=I", 1) != struct.pack("<I", 1):
        a.byteswap()
    return Input(path, IN_F32, a.tobytes(), width=w, height=len(rows), note=f"{len(rows)} x {w} float32 {note}")


def read_f32(path: Path, columns: list | None = None, npz_key: str | None = None) -> "Input":
    """Numeric rows as float32: .npy / .npz (last axis = channels), .csv (numeric
    columns, or the `columns` named or numbered; a negative number counts from
    the last column, and a column may repeat), .f32 (raw little-endian float32,
    one channel)."""
    import csv as _csv
    import io
    import zipfile
    suffix = path.suffix.lower()
    if suffix in (".npy", ".npz"):
        raw = path.read_bytes()
        if suffix == ".npz":
            with zipfile.ZipFile(io.BytesIO(raw)) as z:
                names = [n for n in z.namelist() if n.endswith(".npy")]
                key = (npz_key + ".npy") if npz_key else (names[0] if len(names) == 1 else None)
                if key not in names:
                    raise ValueError(f"{path}: name the array to use (one of {', '.join(n[:-4] for n in names)})")
                raw = z.read(key)
        vals, shape = _npy_floats(raw, str(path))
        w = shape[-1] if len(shape) > 1 else 1
        rows = [vals[i:i + w] for i in range(0, len(vals), w)]
        if columns:
            rows = [[r[int(c)] for c in columns] for r in rows]
        return _rows_to_f32(rows, path, "from " + suffix[1:])
    if suffix == ".f32":
        raw = path.read_bytes()
        if len(raw) % 4:
            raise ValueError(f"{path}: byte count is not a multiple of 4")
        return Input(path, IN_F32, raw, width=1, height=len(raw) // 4, note=f"{len(raw) // 4} float32 values")
    if suffix in (".csv", ".txt"):
        with open(path, newline="") as f:
            table = [r for r in _csv.reader(f) if r and not r[0].lstrip().startswith("#")]
        header = None
        try:
            [float(v) for v in table[0]]
        except ValueError:
            header, table = table[0], table[1:]
        if columns:
            idx = [header.index(c) if (header and not str(c).lstrip("-").isdigit()) else int(c) for c in columns]
        else:
            idx = []
            for j in range(len(table[0])):
                try:
                    float(table[0][j])
                    idx.append(j)
                except ValueError:
                    pass
        rows = [[float(r[j]) for j in idx] for r in table]
        return _rows_to_f32(rows, path, "from csv")
    raise ValueError(f"{path}: need .npy, .npz, .csv or .f32 for float input")


def read_input(path: Path, kind: str, rate: int = 16000, **opts) -> Input:
    """WAV via `wave` (mono int16 at the entry's rate, no resampling), raw
    little-endian int16 (.raw/.pcm), an image via Pillow (RGB bytes, no
    resizing: the firmware resizes), numeric rows as float32 (`f32`), or the
    file's bytes as they are (`bytes`)."""
    suffix = path.suffix.lower()
    if kind == "f32":
        return read_f32(path, opts.get("columns"), opts.get("npz_key"))
    if kind == "bytes":
        data = path.read_bytes()
        return Input(path, IN_BYTES, data, note=f"{len(data)} bytes")
    if kind == "pcm16":
        want_ch = int(opts.get("channels") or 1)
        if suffix in (".raw", ".pcm"):
            data = path.read_bytes()
            if len(data) % 2:
                raise ValueError(f"{path}: odd byte count for int16 samples")
            return Input(path, IN_PCM16, data, rate=rate, note="raw int16")
        try:
            w = wave.open(str(path), "rb")
        except (wave.Error, EOFError) as e:
            raise ValueError(f"{path}: not a PCM WAV file ({e}); pass a 16-bit mono WAV or raw int16 .raw") from None
        with w:
            ch, width, fr, n = w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes()
            if ch != want_ch or width != 2:
                need = "mono" if want_ch == 1 else f"{want_ch}-channel"
                raise ValueError(f"{path}: need {need} 16-bit PCM, got {ch} channel(s) of {8 * width}-bit")
            if fr != rate:
                raise ValueError(f"{path}: need {rate} Hz, got {fr} Hz (resample it first)")
            note = f"{n} samples at {fr} Hz" + (f", {ch} channels interleaved" if ch > 1 else "")
            return Input(path, IN_PCM16, w.readframes(n), rate=fr, width=ch if ch > 1 else 0, note=note)
    if kind == "rgb888":
        try:
            from PIL import Image
        except ImportError as e:
            raise SystemExit("image inputs need Pillow: pip install Pillow") from e
        with Image.open(path) as im:
            rgb = im.convert("RGB")
            return Input(path, IN_RGB888, rgb.tobytes(), width=rgb.width, height=rgb.height,
                         note=f"{rgb.width}x{rgb.height} RGB")
    raise ValueError(f"unknown input kind {kind!r}")


def write_wav(path: Path, pcm: bytes, rate: int) -> None:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm)


# ---- J-Link session --------------------------------------------------------------

def default_jlink_lib() -> str | None:
    import os
    return os.environ.get("JLINK_LIB") or None


class BoardError(RuntimeError):
    """The host cannot reach the board: no probe, no J-Link software, no core."""


# SEGGER's name for the E8's Cortex-M55-HP, known to J-Link from V8.86. Older
# J-Link software, or one that rejects the name, connects as a generic Cortex-M55.
JLINK_DEVICE = "AE822FA0E5597LS0_M55_HP"
JLINK_DEVICE_GENERIC = "Cortex-M55"
JLINK_DEVICE_MIN_DLL = 88600     # JLINKARM_GetDLLVersion() of V8.86


class Board:
    """One J-Link session on the DK-E8's M55-HP."""

    def __init__(self, serial: int | None = None, lib: str | None = None, device: str = JLINK_DEVICE,
                 speed_khz: int = 4000):
        try:
            import pylink
        except ImportError:
            raise BoardError("pylink-square is not installed: pip install pylink-square") from None
        self._pylink = pylink
        try:
            self.jl = pylink.JLink(lib=pylink.Library(lib)) if lib else pylink.JLink()
        except (TypeError, OSError) as e:
            where = f" at {lib}" if lib else ""
            raise BoardError(
                f"SEGGER J-Link software not found{where} ({e}). Install the J-Link Software and "
                "Documentation Pack from segger.com, or set JLINK_LIB (or --jlink-lib) to libjlinkarm") from None
        try:
            if serial:
                self.jl.open(serial_no=int(serial))
            else:
                self.jl.open()
        except pylink.errors.JLinkException as e:
            which = f"J-Link {serial}" if serial else "a J-Link probe"
            raise BoardError(f"no DK-E8 found: could not open {which} ({e}). Connect the kit's debug USB "
                             "port and power the board; with several probes attached pass --serial") from None
        self.serial = self.jl.serial_number
        try:
            self.jl.set_tif(pylink.enums.JLinkInterfaces.SWD)
            self.jl.set_speed(speed_khz)
            self.device = self._connect(device or JLINK_DEVICE)
        except pylink.errors.JLinkException as e:
            self.close()
            raise BoardError(f"J-Link {self.serial} is attached but cannot reach the M55-HP core ({e}). "
                             "Check the board is powered and nothing else (a debugger, JLinkExe) holds the probe") from None
        self.dll_version = self.jl.version

    def _connect(self, device: str) -> str:
        """Connect as `device`, or as a generic Cortex-M55 when this J-Link is older
        than V8.86 or does not know the name. Returns the name it connected as."""
        if device != JLINK_DEVICE_GENERIC:
            try:
                new_enough = int(self.jl._dll.JLINKARM_GetDLLVersion()) >= JLINK_DEVICE_MIN_DLL
            except Exception:
                new_enough = False
            if new_enough:
                try:
                    self.jl.connect(device)
                    return device
                except self._pylink.errors.JLinkException:
                    pass
        self.jl.connect(JLINK_DEVICE_GENERIC)
        return JLINK_DEVICE_GENERIC

    def close(self) -> None:
        try:
            self.jl.close()
        except Exception:
            pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def reset_core(self, settle_s: float = 0.05) -> None:
        """Core reset: the board's own boot image runs again from MRAM (nothing is
        written there). The image is loaded onto a core that image just set up."""
        self.jl.reset(ms=10, halt=False)
        time.sleep(settle_s)
        self.jl.halt()

    def clean_invalidate_dcache(self) -> int:
        """Clean and invalidate the halted core's data cache by set/way, through its
        own DCCISW register. The boot code leaves the cache on, and lines it holds
        for the SRAM an image is about to occupy (dirty data of an earlier run) would
        otherwise be written back over what the host writes next. Returns the
        number of lines."""
        self.write32(CSSELR, 0)                  # level 1 data cache
        c = self.read32(CCSIDR)
        line, ways, sets = 1 << ((c & 7) + 4), ((c >> 3) & 0x3FF) + 1, ((c >> 13) & 0x7FFF) + 1
        way_shift, set_shift = 32 - (ways - 1).bit_length(), (line - 1).bit_length()
        for w in range(ways):
            for s in range(sets):
                self.write32(DCCISW, (w << way_shift) | (s << set_shift))
        return ways * sets

    def write(self, addr: int, data: bytes, chunk: int = 0x8000) -> None:
        dll = self.jl._dll
        for off in range(0, len(data), chunk):
            part = data[off:off + chunk]
            buf = (ctypes.c_uint8 * len(part)).from_buffer_copy(part)
            n = dll.JLINKARM_WriteMem(ctypes.c_uint32(addr + off), ctypes.c_uint32(len(part)), buf)
            if n < 0:
                raise RuntimeError(f"J-Link write failed at 0x{addr + off:08X} ({n})")

    def read(self, addr: int, n: int, chunk: int = 0x8000) -> bytes:
        dll = self.jl._dll
        out = bytearray()
        for off in range(0, n, chunk):
            m = min(chunk, n - off)
            buf = (ctypes.c_uint8 * m)()
            rc = dll.JLINKARM_ReadMem(ctypes.c_uint32(addr + off), ctypes.c_uint32(m), buf)
            if rc != 0:     # 0 = all bytes read; 1 or negative = the access failed
                raise RuntimeError(f"J-Link read failed at 0x{addr + off:08X} ({rc})")
            out += bytes(buf)
        return bytes(out)

    def readable(self, addr: int, n: int = 16) -> bool:
        """True when the debug port can read `n` bytes at `addr`."""
        dll = self.jl._dll
        buf = (ctypes.c_uint8 * n)()
        try:
            return dll.JLINKARM_ReadMem(ctypes.c_uint32(addr), ctypes.c_uint32(n), buf) == 0
        except Exception:
            return False

    def sram1_powered(self) -> bool:
        """SRAM1 (0x02400000-0x027FFFFF) answers reads. On a board whose boot
        configuration leaves it powered off, every read of it fails."""
        return all(self.readable(a) for a in SRAM1_PROBES)

    def write32(self, addr: int, value: int) -> None:
        self.write(addr, struct.pack("<I", value & 0xFFFFFFFF))

    def read32(self, addr: int) -> int:
        return struct.unpack("<I", self.read(addr, 4))[0]

    def set_reg(self, name: str, value: int) -> None:
        for i in self.jl.register_list():
            n = self.jl.register_name(i)
            if n.split(" ")[0].upper() == name.upper():
                self.jl.register_write(i, value & 0xFFFFFFFF)
                return
        raise KeyError(f"no register {name}")

    def get_reg(self, name: str) -> int:
        for i in self.jl.register_list():
            if self.jl.register_name(i).split(" ")[0].upper() == name.upper():
                return self.jl.register_read(i) & 0xFFFFFFFF
        raise KeyError(f"no register {name}")

    def start(self, sp: int, pc: int) -> None:
        """Point the halted core at the image's reset handler.

        The board's own image leaves peripherals running (the audio front end
        keeps raising interrupts), so every interrupt line is disabled and
        unpended and PRIMASK is set before the core resumes; otherwise the first
        thing it does is take a pending interrupt into the new vector table."""
        self.write32(SYST_CSR, 0)
        self.write(NVIC_ICER, b"\xff" * 4 * NVIC_WORDS)
        self.write(NVIC_ICPR, b"\xff" * 4 * NVIC_WORDS)
        for reg, val in (("PRIMASK", 1), ("FAULTMASK", 0), ("BASEPRI", 0), ("CONTROL", 0),
                         ("MSPLIM", 0), ("PSPLIM", 0)):
            try:
                self.set_reg(reg, val)
            except KeyError:
                pass
        self.set_reg("R13", sp)
        try:
            self.set_reg("MSP", sp)
        except KeyError:
            pass
        self.set_reg("R15", pc & ~1)
        self.set_reg("XPSR", 0x01000000)
        self.write32(VTOR, 0)
        self.write32(MPU_CTRL, 0)
        self.write32(CFSR, 0xFFFFFFFF)

    def go(self) -> None:
        self.jl.restart()


# ---- one run -------------------------------------------------------------------------

@dataclass
class RunResult:
    mailbox: dict
    result: dict
    output: bytes = b""
    cycles_log: list[int] = field(default_factory=list)
    exec_log: list[int] = field(default_factory=list)
    seconds: float = 0.0
    serial: int = 0
    dll_version: str = ""
    jlink_device: str = ""
    psram: dict = field(default_factory=dict)   # an image with psram files: what the device found


class NeedsSram1(BoardError):
    """A full8 image on a board whose SRAM1 is powered off."""


def input_too_big(inp: Input, room: int) -> str:
    """The refusal for an input that does not fit, in the input's own units."""
    have = f"{inp.path.name} is {len(inp.data):,} bytes as the board takes it; the image has room for {room:,}"
    if inp.fmt == IN_RGB888 and inp.width and inp.height:
        return (f"{have}, which is {room // 3:,} RGB pixels; this image is {inp.width}x{inp.height} "
                f"({inp.width * inp.height:,} pixels). Pass a smaller copy of it; the board resizes it to the "
                "model's input itself.")
    if inp.fmt == IN_PCM16 and inp.rate:
        ch = max(1, inp.width)
        per_s = 2 * ch * inp.rate
        what = f"{ch}-channel " if ch > 1 else ""
        return (f"{have}, about {room / per_s:.1f} s of {what}{inp.rate} Hz 16-bit audio; "
                f"this clip is {len(inp.data) / per_s:.1f} s. Pass a shorter clip.")
    if inp.fmt == IN_F32 and inp.width:
        row = 4 * inp.width
        return (f"{have}, which is {room // row:,} rows of {inp.width} float32 values; this input has "
                f"{inp.height:,} rows. Pass fewer rows.")
    return f"{have}. Pass a smaller input."


def check_placement(sidecar: dict, segs: list[Segment], in_addr: int, in_len: int) -> None:
    """Refuse an image that would write outside its memory map: every ELF
    segment, the mailbox, the input and zone B must lie inside one range of the
    map the sidecar names."""
    mem = sidecar["memory"]
    name = sidecar.get("memory_map", mem.get("map"))
    if name not in MAP_RANGES or mem.get("map", name) != name:
        raise ValueError(f"{sidecar.get('entry')}: unknown or inconsistent memory map {name!r} in the sidecar")
    ranges = MAP_RANGES[name]

    def inside(lo: int, n: int) -> bool:
        return any(a <= lo and lo + n <= b for a, b in ranges)

    spans = [(f"segment at 0x{s.addr:08X}", s.addr, len(s.data)) for s in segs]
    spans += [("mailbox", mem["mailbox"], MAILBOX_BYTES), ("input", in_addr, in_len),
              ("zone B", mem["zone_b_start"], mem["zone_b_end"] - mem["zone_b_start"])]
    for what, lo, n in spans:
        if n < 0 or not inside(lo, n):
            raise ValueError(f"{sidecar.get('entry')}: the image's {what} (0x{lo:08X}, {n:,} bytes) lies outside "
                             f"memory map {name}; nothing was written to the board")


def stage_psram(board: Board, sidecar: dict, entry_dir: Path, progress=None) -> dict:
    """Fill the image's PSRAM regions that differ from the sidecar's files, through
    the landing buffer the image published (protocol: firmware/psram/e8fw_psram.h).
    `progress(done_bytes, total_bytes)` is called after every chunk."""
    base = sidecar["memory"]["stage"]
    st = parse_stage(board.read(base, STAGE_BYTES))
    if st["magic"] != STAGE_MAGIC:
        raise BoardError("the image asked for its PSRAM to be staged but published no staging block")
    regions = sidecar.get("psram", [])
    todo = [(i, r) for i, r in enumerate(regions) if st["need"] >> i & 1]
    total = sum(r["bytes"] for _, r in todo)
    buf, cap, seq, done, t0 = st["buf"], st["buf_len"], 0, 0, time.monotonic()
    for _i, r in todo:
        data = (entry_dir / r["file"]).read_bytes()
        if hashlib.sha256(data).hexdigest() != r["sha256"]:
            board.write32(base + STAGE_FIELDS["cmd"], STAGE_CMD_ABORT)
            raise ValueError(f"{r['file']} is not the file the image was built with (sha256 differs)")
        for off in range(0, len(data), cap):
            chunk = data[off:off + cap]
            board.write(buf, chunk)
            board.write(base + STAGE_FIELDS["dst_off"], struct.pack("<III", r["offset"] + off, len(chunk), fnv1a32(chunk)))
            seq += 1
            board.write32(base + STAGE_FIELDS["seq"], seq)
            board.write32(base + STAGE_FIELDS["cmd"], STAGE_CMD_CHUNK)
            t_chunk = time.monotonic()
            while board.read32(base + STAGE_FIELDS["ack_seq"]) != seq:
                if time.monotonic() - t_chunk > 60:
                    raise BoardError(f"the image did not acknowledge PSRAM chunk {seq} within 60 s")
                time.sleep(0.002)
            rc = struct.unpack("<i", struct.pack("<I", board.read32(base + STAGE_FIELDS["ack_rc"])))[0]
            if rc:
                raise BoardError(f"PSRAM staging failed at {r['file']} offset {off:,}: "
                                 f"{STAGE_ERRORS.get(rc, rc)}")
            done += len(chunk)
            if progress:
                progress(done, total)
    board.write32(base + STAGE_FIELDS["cmd"], STAGE_CMD_DONE)
    return {"regions": st["need"], "bytes": total, "seconds": round(time.monotonic() - t0, 1)}


def run_image(board: Board, sidecar: dict, elf: Path, inp: Input, timeout_s: float = 30.0,
              settle_s: float = 0.05, reset: bool = True, warm_calls: int | None = None,
              entry_dir: Path | None = None, progress=None) -> RunResult:
    """Reset the core, load the image and input, start, wait, read back, reset again.

    The image times its first call cold and then repeats it `warm_calls` times
    on the same input (None: the image's default; 0: no repeats).

    An image whose sidecar lists `psram` files checks them in the board's PSRAM
    and, when one differs, waits in state "staging" until the host has written
    them (stage_psram, from `entry_dir`); `timeout_s` counts from the end of that.

    With reset=False the core is only halted before the load and left halted
    afterwards, for boards where a debug reset is not safe; whoever runs it then
    resets the board its own way."""
    mem = sidecar["memory"]
    if sidecar.get("needs_sram1") and not board.sram1_powered():
        raise NeedsSram1(
            f"{sidecar['entry']}'s image uses all 8 MiB of on-chip SRAM (memory map "
            f"{sidecar.get('memory_map', 'full8')}), but this board's SRAM1 (0x02400000-0x027FFFFF) reads back "
            "as powered off. The board's boot configuration (its Secure Enclave run profile) decides that; "
            "this tool does not change it. Run this image on a DK-E8 whose boot image powers SRAM1.")
    mb_addr = mem["mailbox"]
    segs, _entry = elf_segments(elf)
    in_addr = (mem["input_start"] + 63) & ~63
    if in_addr + len(inp.data) > mem["input_end"]:
        raise ValueError(input_too_big(inp, mem["input_end"] - in_addr))
    check_placement(sidecar, segs, in_addr, len(inp.data))

    if reset:
        board.reset_core(settle_s)
    else:
        board.jl.halt()
    # Before the first write: no data cache line may be left to land on the image.
    board.clean_invalidate_dcache()
    for s in segs:
        board.write(s.addr, s.data)
    vt = next(s for s in segs if s.addr == 0)
    sp, pc = struct.unpack_from("<II", vt.data, 0)
    board.write(mb_addr, bytes(MAILBOX_BYTES))
    board.write(in_addr, inp.data)
    host = struct.pack("<6I", in_addr, len(inp.data), inp.fmt, inp.width, inp.height, inp.rate)
    board.write(mb_addr + FIELDS["in_addr"][0], host)
    if warm_calls is not None:
        board.write32(mb_addr + FIELDS["warm_req"][0], WARM_OFF if warm_calls <= 0 else warm_calls)
    board.start(sp, pc)
    board.write32(mb_addr + FIELDS["go"][0], GO)
    t0 = time.monotonic()
    board.go()

    state = 0
    staged = None
    while time.monotonic() - t0 < timeout_s:
        state = board.read32(mb_addr + FIELDS["state"][0])
        if state in (3, 4):
            break
        if state == STATE_STAGING and staged is None and sidecar.get("psram") and entry_dir is not None:
            staged = stage_psram(board, sidecar, entry_dir, progress)
            t0 = time.monotonic()
            continue
        time.sleep(0.005)
    elapsed = time.monotonic() - t0
    try:
        board.jl.halt()
    except Exception:
        pass
    raw = board.read(mb_addr, MAILBOX_BYTES)
    mb = parse_mailbox(raw)
    pc_now = None
    try:
        pc_now = board.get_reg("R15")
    except Exception:
        pass
    out = b""
    if mb["out_len"] and mb["out_addr"]:
        out = board.read(mb["out_addr"], min(mb["out_len"], mb["out_cap"]))
    cyc = []
    if mb["cycles_log_n"] and mb["cycles_log_addr"]:
        n = min(mb["cycles_log_n"], mb["cycles_log_cap"])
        cyc = list(struct.unpack(f"<{n}I", board.read(mb["cycles_log_addr"], 4 * n)))
    ex = []
    if mb["exec_log_n"] and mb["exec_log_addr"]:
        n = min(mb["exec_log_n"], mb["exec_log_cap"])
        ex = list(struct.unpack(f"<{n}I", board.read(mb["exec_log_addr"], 4 * n)))
    psram = {}
    if sidecar.get("psram"):
        st = parse_stage(board.read(mem["stage"], STAGE_BYTES))
        psram = {"device_id": st["device_id"], "staged": st["staged"],
                 "crc32_device": [f"0x{c:08x}" for c in st["crc"][:len(sidecar["psram"])]],
                 "staging": staged}
    if reset:
        board.jl.reset(ms=10, halt=False)   # hand the core back to the board's own image

    if state not in (3, 4):
        res = {"status": "timeout", "state": STATE_NAMES.get(state, str(state)), "pc": pc_now}
    else:
        try:
            res = json.loads(mb["result"]) if mb["result"] else {"status": "no result line"}
        except json.JSONDecodeError:
            res = {"status": "bad result line", "raw": mb["result"]}
    if mb["magic"] != MAGIC:
        res.setdefault("status", "no firmware")
    return RunResult(mb, res, out, cyc, ex, elapsed, board.serial, board.dll_version,
                     getattr(board, "device", ""), psram)


def file_crc32(path: Path) -> int:
    return zlib.crc32(path.read_bytes()) & 0xFFFFFFFF


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()
