#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Analog Devices, Inc.
"""What an ExecuTorch program needs at run time, read from the .pte bytes alone.

    python boards/alif-e8/pteinfo.py catalog/audio/ds-cnn-s/arm/npu/ds-cnn-s_ethosu85.pte [--json]

Standard library only (no executorch, no flatbuffers package): a minimal
flatbuffer reader over the fields of schema/program.fbs that sizing needs.

Reports, for the first method (`forward`):
  - planned: the memory-planned buffer sizes (non_const_buffer_sizes, index 0 is unused)
  - operators: the kernels the CPU must provide (outside every delegate)
  - delegates: one row per BackendDelegate, with the Vela blob it carries
    (command stream, weights, scratch) for Ethos-U delegates
  - inputs / outputs: dtype, shape, bytes, and whether the planner placed them
  - values: how many EValues the method has (the runtime allocates one each)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
from pathlib import Path

SCALAR = {0: "uint8", 1: "int8", 2: "int16", 3: "int32", 4: "int64", 5: "float16", 6: "float32",
          7: "float64", 11: "bool", 15: "bfloat16"}
SCALAR_BYTES = {"uint8": 1, "int8": 1, "int16": 2, "int32": 4, "int64": 8, "float16": 2,
                "float32": 4, "float64": 8, "bool": 1, "bfloat16": 2}
# KernelTypes union member index -> name (0 = NONE)
KTYPES = {1: "Null", 2: "Int", 3: "Bool", 4: "Double", 5: "Tensor", 6: "String", 7: "IntList",
          8: "DoubleList", 9: "BoolList", 10: "TensorList", 11: "OptionalTensorList"}
# The two kernels every e8fw image registers (runtime/register_qdq.cpp).
BUILTIN_OPS = {"quantized_decomposed::quantize_per_tensor.out",
               "quantized_decomposed::dequantize_per_tensor.out"}


class FB:
    """Read-only access to flatbuffer tables in `buf`."""

    def __init__(self, buf: bytes):
        self.b = buf

    def u8(self, o): return self.b[o]
    def i8(self, o): return struct.unpack_from("<b", self.b, o)[0]
    def u32(self, o): return struct.unpack_from("<I", self.b, o)[0]
    def i32(self, o): return struct.unpack_from("<i", self.b, o)[0]
    def i64(self, o): return struct.unpack_from("<q", self.b, o)[0]
    def u64(self, o): return struct.unpack_from("<Q", self.b, o)[0]

    def root(self) -> int:
        return self.u32(0)

    def field(self, table: int, idx: int) -> int | None:
        """Absolute offset of field `idx` of the table at `table`, or None when absent."""
        vt = table - self.i32(table)
        vt_len = struct.unpack_from("<H", self.b, vt)[0]
        slot = 4 + 2 * idx
        if slot >= vt_len:
            return None
        off = struct.unpack_from("<H", self.b, vt + slot)[0]
        return table + off if off else None

    def ref(self, o: int) -> int:
        return o + self.u32(o)

    def table(self, table: int, idx: int) -> int | None:
        f = self.field(table, idx)
        return self.ref(f) if f is not None else None

    def vector(self, table: int, idx: int) -> tuple[int, int]:
        """(start of elements, count)"""
        f = self.field(table, idx)
        if f is None:
            return 0, 0
        v = self.ref(f)
        return v + 4, self.u32(v)

    def tables(self, table: int, idx: int) -> list[int]:
        s, n = self.vector(table, idx)
        return [self.ref(s + 4 * i) for i in range(n)]

    def string(self, table: int, idx: int) -> str | None:
        f = self.field(table, idx)
        if f is None:
            return None
        s = self.ref(f)
        n = self.u32(s)
        return self.b[s + 4:s + 4 + n].decode("utf-8", "replace")

    def scalar(self, table: int, idx: int, fmt: str, default=0):
        f = self.field(table, idx)
        return struct.unpack_from("<" + fmt, self.b, f)[0] if f is not None else default

    def ints(self, table: int, idx: int, fmt: str) -> list:
        s, n = self.vector(table, idx)
        w = struct.calcsize(fmt)
        return [struct.unpack_from("<" + fmt, self.b, s + w * i)[0] for i in range(n)]

    def bytes_vec(self, table: int, idx: int) -> bytes:
        s, n = self.vector(table, idx)
        return self.b[s:s + n]


def vela_blob(data: bytes) -> dict:
    """Sizes in one Vela bin stream: cmd_data, weight_data, scratch_size, and the
    count of inputs/outputs blocks."""
    out = {"cmd_bytes": 0, "weights_bytes": 0, "scratch_bytes": 0}
    i = data.find(b"vela_bin_stream\0")
    if i < 0:
        return out
    j = i
    while j + 32 <= len(data):
        name = data[j:j + 16].rstrip(b"\0")
        size = struct.unpack("<I", data[j + 16:j + 20])[0]
        body = data[j + 32:j + 32 + size]
        if name == b"cmd_data":
            out["cmd_bytes"] += size
        elif name == b"weight_data":
            out["weights_bytes"] += size
        elif name == b"scratch_size" and len(body) >= 4:
            out["scratch_bytes"] = struct.unpack("<I", body[:4])[0]
        j += 32 + ((size + 15) // 16) * 16
        if name == b"vela_end_stream":
            break
    return out


def tensor_info(fb: FB, t: int) -> dict:
    st = SCALAR.get(fb.scalar(t, 0, "b"), f"type{fb.scalar(t, 0, 'b')}")
    sizes = fb.ints(t, 2, "i")
    n = 1
    for s in sizes:
        n *= s
    planned = fb.table(t, 6) is not None
    return {"dtype": st, "shape": sizes, "numel": n, "bytes": n * SCALAR_BYTES.get(st, 4),
            "planned": planned}


def read(path: Path) -> dict:
    b = path.read_bytes()
    fb = FB(b)
    if b[4:8] != b"ET12":
        raise ValueError(f"{path}: not an ExecuTorch ET12 program (identifier {b[4:8]!r})")
    seg_base = 0
    if b[8:12] == b"eh00":
        # extended header: magic, length (u32), program_size (u64), segment_base_offset (u64)
        seg_base = struct.unpack_from("<Q", b, 8 + 16)[0]
    prog = fb.root()
    plans = fb.tables(prog, 1)
    if not plans:
        raise ValueError(f"{path}: no execution plan")
    ep = plans[0]
    name = fb.string(ep, 0)
    values = fb.tables(ep, 2)
    inputs = fb.ints(ep, 3, "i")
    outputs = fb.ints(ep, 4, "i")
    ops = []
    for o in fb.tables(ep, 6):
        n, ov = fb.string(o, 0), fb.string(o, 1)
        ops.append(f"{n}.{ov}" if ov else n)
    planned = fb.ints(ep, 8, "q")

    # inline delegate data and segments, for the Vela blobs
    inline = [fb.table(t, 0) for t in fb.tables(prog, 3)]
    inline = [fb.bytes_vec(t, 0) if t is not None else b"" for t in fb.tables(prog, 3)]
    segs = []
    for s in fb.tables(prog, 4):
        segs.append((fb.scalar(s, 0, "Q"), fb.scalar(s, 1, "Q")))
    dels = []
    for d in fb.tables(ep, 7):
        did = fb.string(d, 0)
        ref = fb.table(d, 1)
        loc = fb.scalar(ref, 0, "b") if ref is not None else 0
        idx = fb.scalar(ref, 1, "I") if ref is not None else 0
        if loc == 0:
            blob = inline[idx] if idx < len(inline) else b""
        else:
            off, size = segs[idx]
            blob = b[seg_base + off:seg_base + off + size]
        row = {"id": did, "location": "inline" if loc == 0 else "segment", "bytes": len(blob)}
        if did and "EthosU" in did:
            row.update(vela_blob(blob))
        dels.append(row)

    def value_info(i: int) -> dict:
        v = values[i]
        vt = fb.scalar(v, 0, "B")
        if KTYPES.get(vt) == "Tensor":
            t = fb.table(v, 1)
            return tensor_info(fb, t)
        return {"kind": KTYPES.get(vt, str(vt))}

    io_in = [value_info(i) for i in inputs]
    io_out = [value_info(i) for i in outputs]
    planned_total = sum(planned[1:]) if planned else 0
    eth = [d for d in dels if "scratch_bytes" in d]
    return {
        "path": str(path),
        "bytes": len(b),
        "sha256": hashlib.sha256(b).hexdigest(),
        "method": name,
        "values": len(values),
        "operators": ops,
        "cpu_operators": sorted(set(ops) - BUILTIN_OPS),
        "delegates": dels,
        "ethosu_delegates": len(eth),
        "other_delegates": sorted({d["id"] for d in dels if "scratch_bytes" not in d}),
        "scratch_max": max((d["scratch_bytes"] for d in eth), default=0),
        "cmd_total": sum(d["cmd_bytes"] for d in eth),
        "weights_total": sum(d["weights_bytes"] for d in eth),
        "planned": planned,
        "planned_total": planned_total,
        "inputs": io_in,
        "outputs": io_out,
        "unplanned_input_bytes": sum(x.get("bytes", 0) for x in io_in if x.get("planned") is False),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("pte", nargs="+", type=Path)
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    for p in a.pte:
        r = read(p)
        if a.json:
            print(json.dumps(r))
            continue
        print(f"{p}  {r['bytes']:,} B  sha256 {r['sha256'][:16]}")
        print(f"  method {r['method']}, {r['values']} values, planned {r['planned']} (total {r['planned_total']:,} B)")
        print(f"  cpu operators {r['cpu_operators'] or 'none beyond q/dq'}")
        for d in r["delegates"]:
            print(f"  delegate {d}")
        print(f"  inputs  {[(x.get('dtype'), x.get('shape'), x.get('planned')) for x in r['inputs']]}")
        print(f"  outputs {[(x.get('dtype'), x.get('shape'), x.get('planned')) for x in r['outputs']]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
