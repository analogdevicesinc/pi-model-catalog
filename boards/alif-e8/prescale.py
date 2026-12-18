# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Analog Devices, Inc.
"""Resize an image input on the host to the size the entry's C code resizes it to.

An image entry's app resizes the host's image in C before the program runs, so
the whole image has to fit the input room the image leaves in SRAM. A photo of
a megapixel or more does not. For the resize kinds below, the host can do that
resize itself, bit for bit as the C code does it, and send the result: the C
resize then runs at scale 1, where it copies every pixel unchanged, so the
program sees exactly the tensor it would have seen from the original image.

The sidecar's `run.prescale` names the kind:

  {"resize": "short_side", "short_side": N, "crop": [W, H], "filter": "bilinear" | "bicubic"}
      imagenet_resize_crop: short side to N, then a W x H centre crop on the
      board. Only the crop the board reads is computed here.
  {"resize": "fixed", "size": [W, H], "filter": "bilinear" | "bicubic"}
      the whole image to W x H (l2cs_resize, nanodet_resize). A detector then
      reports boxes in the resized image's pixels; map_output() scales them back.
  {"resize": "letterbox", "size": N}
      yolo_letterbox: the long side to N with the aspect kept, a two-tap
      bilinear in fixed point. The board then reports boxes in the resized
      image's pixels; map_output() scales them back to the original image's.
  {"resize": "square_cubic", "size": N}
      xl_reference: the centre square, then OpenCV's INTER_CUBIC to N x N,
      as the entry's laptop demo computes it with OpenCV.

The first two are rs_resize_window, the entries' port of Pillow's antialiased
resampling; Pillow is not used, because its releases do not all round as that
C code does. Each resize below is ported operation for operation from the C,
including the fused multiply-adds the board's build makes (the letterbox sample
position, the cubic filter), so the host's pixels are the board's.

Only a resize that shrinks the image is done here; an image already at or below
the size the C code makes is sent as it is. Standard library only.
"""
from __future__ import annotations

import math
import re
import struct
from array import array
from dataclasses import dataclass, replace
from fractions import Fraction


@dataclass
class Prescaled:
    """What the host did to the image, for the report and for map_output()."""
    kind: str
    src_w: int
    src_h: int
    w: int
    h: int
    gain: float = 1.0       # letterbox: the factor from the original image to the resized one


def _f32(x: float) -> float:
    """x rounded to IEEE single precision, as a C float holds it."""
    return struct.unpack("<f", struct.pack("<f", x))[0]


def _fma(a: float, b: float, c: float) -> float:
    """a * b + c rounded once, as the board's vfma.f64 computes it."""
    return float(Fraction(a) * Fraction(b) + Fraction(c))


# ---- rs_resize_window ----------------------------------------------------------------------------
# The entry's port of Pillow's antialiased resampling. Pillow itself is not used:
# its releases do not all round as the C code does.

RS_PRECISION_BITS = 22
RS_KMAX = 41


def _rs_filter(x: float, bicubic: bool) -> float:
    """rs_filter, with the fused multiply-adds the board's build makes of the cubic."""
    x = abs(x)
    if not bicubic:
        return 1.0 - x if x < 1.0 else 0.0
    if x < 1.0:
        return _fma(x, x * _fma(x, 1.5, -2.5), 1.0)
    if x < 2.0:
        return _fma(x, _fma(x, x - 5.0, 8.0), -4.0) * -0.5
    return 0.0


def _rs_taps(n_in: int, n_out: int, i: int, bicubic: bool) -> tuple[int, list[int]]:
    """rs_taps: first source index and the fixed-point weights for output index i."""
    scale = n_in / n_out
    filterscale = 1.0 if scale < 1.0 else scale
    support = (2.0 if bicubic else 1.0) * filterscale
    if math.ceil(support) * 2 + 1 > RS_KMAX:
        raise ValueError(f"a {n_in} -> {n_out} resize needs more than {RS_KMAX} taps")
    center = (i + 0.5) * scale
    ss = 1.0 / filterscale
    xmin = max(int(center - support + 0.5), 0)
    xmax = min(int(center + support + 0.5), n_in) - xmin
    w = [_rs_filter(((x + xmin) - center + 0.5) * ss, bicubic) for x in range(xmax)]
    ww = 0.0
    for v in w:
        ww += v
    one = 1 << RS_PRECISION_BITS
    k = []
    for v in w:
        v = v / ww if ww != 0.0 else v
        k.append(int(-0.5 + v * one) if v < 0.0 else int(0.5 + v * one))
    return xmin, k


def _clip8(v: int) -> int:
    v >>= RS_PRECISION_BITS
    return 0 if v < 0 else (255 if v > 255 else v)


def _rs_resize(data: bytes, w: int, h: int, ow: int, oh: int, bicubic: bool,
               window: tuple[int, int, int, int]) -> bytes:
    """An ow x oh image whose pixels inside `window` (x, y, width, height) are
    rs_resize_window's, horizontal pass then vertical, each rounded to 8 bits.
    Pixels outside it are zero: the board's resize reads only the window, plus
    neighbours it weights by zero."""
    wx, wy, ww_, wh = window
    xs = [_rs_taps(w, ow, x, bicubic) for x in range(wx, wx + ww_)]
    ys = [_rs_taps(h, oh, y, bicubic) for y in range(wy, wy + wh)]
    half = 1 << (RS_PRECISION_BITS - 1)
    rows: dict[int, list[int]] = {}

    def hrow(r: int) -> list[int]:
        if r not in rows:
            base = r * w * 3
            line = []
            for first, k in xs:
                for c in range(3):
                    acc = half
                    p = base + first * 3 + c
                    for kv in k:
                        acc += data[p] * kv
                        p += 3
                    line.append(_clip8(acc))
            rows[r] = line
        return rows[r]

    out = bytearray(ow * oh * 3)
    for j, (first, k) in enumerate(ys):
        lines = [hrow(first + t) for t in range(len(k))]
        o = ((wy + j) * ow + wx) * 3
        for x in range(ww_ * 3):
            acc = half
            for t, kv in enumerate(k):
                acc += lines[t][x] * kv
            out[o + x] = _clip8(acc)
        for old in [r for r in rows if r < first]:
            del rows[old]
    return bytes(out)


def _half_even(d: int) -> int:
    """rs_half_even: the centre-crop offset, halves to the even neighbour."""
    q = d // 2
    return q + 1 if (d & 1) and (q & 1) else q


# ---- yolo_letterbox ------------------------------------------------------------------------------

LB_BITS = 11
LB_ONE = 1 << LB_BITS


def letterbox_size(w: int, h: int, size: int) -> tuple[int, int, float]:
    """The new_w, new_h and gain yolo_letterbox computes for a w x h image."""
    r = min(size / h, size / w)
    nw = min(max(round(w * r), 1), size)      # rint: halves to even, as Python's round()
    nh = min(max(round(h * r), 1), size)
    return nw, nh, r


def _lb_tap(n_src: int, n_dst: int, i: int) -> tuple[int, int, int]:
    """lb_tap: source pair and right-hand weight (of LB_ONE) for output index i."""
    scale = n_src / n_dst
    # (i + 0.5) * scale - 0.5 is one fused multiply-add on the board: exact, then
    # rounded once to double. Fraction gives the exact value; float() rounds it once.
    f = _f32(float((Fraction(i) + Fraction(1, 2)) * Fraction(scale) - Fraction(1, 2)))
    s = math.floor(f)                          # floorf: exact on a float
    f = _f32(f - s)
    if s < 0:
        s, f = 0, 0.0
    if s >= n_src - 1:
        s, f = n_src - 1, 0.0
    return s, (s + 1 if f > 0.0 else s), round(_f32(f * LB_ONE))


def _letterbox_resize(data: bytes, w: int, h: int, nw: int, nh: int) -> bytes:
    """The new_w x new_h image yolo_letterbox writes inside its padding."""
    xt = [_lb_tap(w, nw, x) for x in range(nw)]
    rows: dict[int, list[int]] = {}

    def hrow(y: int) -> list[int]:
        if y not in rows:
            base = y * w * 3
            out = []
            for x0, x1, a1 in xt:
                a0 = LB_ONE - a1
                p0, p1 = base + 3 * x0, base + 3 * x1
                out += [data[p0] * a0 + data[p1] * a1, data[p0 + 1] * a0 + data[p1 + 1] * a1,
                        data[p0 + 2] * a0 + data[p1 + 2] * a1]
            rows[y] = out
        return rows[y]

    rnd, shift = 1 << (2 * LB_BITS - 1), 2 * LB_BITS
    out = bytearray(nw * nh * 3)
    k = 0
    for y in range(nh):
        y0, y1, b1 = _lb_tap(h, nh, y)
        b0 = LB_ONE - b1
        r0, r1 = hrow(y0), hrow(y1)
        for a, b in zip(r0, r1):
            v = (a * b0 + b * b1 + rnd) >> shift
            out[k] = 0 if v < 0 else (255 if v > 255 else v)
            k += 1
        if len(rows) > 4:                     # only the two rows of the current pair are needed
            for old in [r for r in rows if r < y0]:
                del rows[old]
    return bytes(out)


# ---- xl_reference: OpenCV INTER_CUBIC ------------------------------------------------------------
# The entry's port of OpenCV's uint8 INTER_CUBIC: interpolateCubic's weights with the
# multiply-adds OpenCV fuses, on the 1/2048 grid; an integer horizontal pass with the
# edge pixel repeated; the vertical pass as OpenCV's vector path computes it, float
# with fused multiply-adds from the last row, rounded half to even.

def _f32_exact(v: Fraction) -> float:
    """v rounded once to IEEE single precision, half to even."""
    f = _f32(float(v))
    bits = struct.unpack("<I", struct.pack("<f", f))[0]
    best = f
    for nb in ((bits + 1) & 0xFFFFFFFF, (bits - 1) & 0xFFFFFFFF):
        g = struct.unpack("<f", struct.pack("<I", nb))[0]
        if not math.isfinite(g):
            continue
        dg, db = abs(Fraction(g) - v), abs(Fraction(best) - v)
        if dg < db or (dg == db and not (nb & 1)):
            best = g
    return best


def _fmaf(a: float, b: float, c: float) -> float:
    """fmaf: a * b + c rounded once to single precision."""
    return _f32_exact(Fraction(a) * Fraction(b) + Fraction(c))


def _cv_cubic_weights(x: float) -> list[int]:
    """cubic_weights: interpolateCubic at x (A = -0.75), rounded to 1/2048."""
    A = -0.75
    x1, y = _f32(x + 1.0), _f32(1.0 - x)
    c0 = _fmaf(_fmaf(_fmaf(A, x1, -5.0 * A), x1, 8.0 * A), x1, -4.0 * A)
    t = _fmaf(A + 2.0, x, -(A + 3.0))
    c1 = _fmaf(_f32(t * x), x, 1.0)
    t = _fmaf(A + 2.0, y, -(A + 3.0))
    c2 = _fmaf(_f32(t * y), y, 1.0)
    c3 = _f32(_f32(_f32(1.0 - c0) - c1) - c2)
    return [round(c * 2048.0) for c in (c0, c1, c2, c3)]   # rintf: halves to even


def _cv_cubic_table(s: int, d: int) -> list[tuple[int, list[int]]]:
    """cubic_table: each output index's source index (its first tap is one before) and weights."""
    scale = 1.0 / (d / s)
    out = []
    for i in range(d):
        f = _f32((i + 0.5) * scale - 0.5)
        k = math.floor(f)
        out.append((k, _cv_cubic_weights(_f32_exact(Fraction(f) - k))))
    return out


def _square_cubic(data: bytes, w: int, h: int, n: int) -> bytes:
    """The n x n image xl_reference makes of a w x h one."""
    s = min(w, h)
    x0, y0 = (w - s) // 2, (h - s) // 2
    xt, yt = _cv_cubic_table(s, n), _cv_cubic_table(s, n)
    clamp = lambda v: 0 if v < 0 else (s - 1 if v > s - 1 else v)
    cols = [[(x0 + clamp(k - 1 + m)) * 3 for m in range(4)] for k, _ in xt]
    rows: dict[int, list[int]] = {}

    def hrow(sy: int) -> list[int]:
        if sy not in rows:
            base = (y0 + sy) * w * 3
            line = []
            for (_, wt), cs in zip(xt, cols):
                for c in range(3):
                    line.append(sum(data[base + cs[m] + c] * wt[m] for m in range(4)))
            rows[sy] = line
        return rows[sy]

    sc = 1.0 / (2048.0 * 2048.0)
    out = bytearray()
    for k, wt in yt:
        S = [hrow(clamp(k - 1 + m)) for m in range(4)]
        b = [_f32(v * sc) for v in wt]
        # Each product and sum below is a multiple of 2^-22 under 2^11, so a double
        # holds it exactly and array('f') rounds it to single precision once: the
        # fused multiply-adds of the C code.
        t = array("f", [v * b[3] for v in S[3]])
        for m in (2, 1, 0):
            t = array("f", [v * b[m] + u for v, u in zip(S[m], t)])
        out += bytes(0 if v < 0 else (255 if v > 255 else v) for v in map(round, t))
        for old in [r for r in rows if r < clamp(k - 1)]:
            del rows[old]
    return bytes(out)


# ---- the host step -------------------------------------------------------------------------------

def target_size(spec: dict, w: int, h: int) -> tuple[int, int]:
    """The size the entry's C resize turns a w x h image into."""
    kind = spec["resize"]
    if kind == "short_side":
        s = int(spec["short_side"])
        # imagenet_resize_crop: the long side as (double)(s * long) / short, truncated
        return (s, int((s * h) / w)) if w <= h else (int((s * w) / h), s)
    if kind == "fixed":
        return int(spec["size"][0]), int(spec["size"][1])
    if kind == "letterbox":
        nw, nh, _ = letterbox_size(w, h, int(spec["size"]))
        return nw, nh
    if kind == "square_cubic":
        return int(spec["size"]), int(spec["size"])
    raise ValueError(f"unknown prescale resize {kind!r}")


def apply(data: bytes, w: int, h: int, spec: dict | None) -> tuple[bytes, Prescaled | None]:
    """Resize w x h RGB bytes on the host when the C code would shrink them.
    Returns the bytes to send and what was done (None: sent as they are)."""
    if not spec:
        return data, None
    ow, oh = target_size(spec, w, h)
    if ow * oh >= w * h:
        return data, None
    kind = spec["resize"]
    if kind == "letterbox":
        _, _, gain = letterbox_size(w, h, int(spec["size"]))
        return _letterbox_resize(data, w, h, ow, oh), Prescaled(kind, w, h, ow, oh, gain)
    if kind == "square_cubic":
        return _square_cubic(data, w, h, ow), Prescaled(kind, w, h, ow, oh)
    if spec.get("filter") not in ("bilinear", "bicubic"):
        raise ValueError(f"prescale filter {spec.get('filter')!r} is not bilinear or bicubic")
    bicubic = spec["filter"] == "bicubic"
    if kind == "short_side":
        cw, ch = (int(v) for v in spec["crop"])
        x0, y0 = _half_even(ow - cw), _half_even(oh - ch)
        # The crop, one pixel wider on each side for the neighbours a bicubic
        # copy reads; at scale 1 they carry zero weight.
        l, t = max(x0 - 1, 0), max(y0 - 1, 0)
        window = (l, t, min(x0 + cw + 2, ow) - l, min(y0 + ch + 2, oh) - t)
    else:
        window = (0, 0, ow, oh)
    return _rs_resize(data, w, h, ow, oh, bicubic, window), Prescaled(kind, w, h, ow, oh)


_BOX = re.compile(r'"box":\[([-0-9.eE]+),([-0-9.eE]+),([-0-9.eE]+),([-0-9.eE]+)\]')


def map_output(text: str | None, pre: Prescaled | None) -> str | None:
    """A detector's output text with every box corner in the original image's
    pixels: the board saw the resized image, so it reports boxes in its pixels.
    After a letterbox, corners are scaled by the letterbox gain and clipped to the
    original image, as yolo_unletterbox does; after a fixed resize, each axis is
    scaled by the original size over the resized one, unclipped, as nanodet's app
    scales them. Both are printed as the C code prints them. An output with no
    boxes is returned as it is."""
    if not text or not pre or pre.kind not in ("letterbox", "fixed"):
        return text

    if pre.kind == "fixed":
        sx, sy = _f32(pre.src_w / pre.w), _f32(pre.src_h / pre.h)

        def scaled(m: re.Match) -> str:
            x1, y1, x2, y2 = (float(v) for v in m.groups())
            return '"box":[%.2f,%.2f,%.2f,%.2f]' % (_f32(x1 * sx), _f32(y1 * sy),
                                                     _f32(x2 * sx), _f32(y2 * sy))

        return _BOX.sub(scaled, text)

    def back(m: re.Match) -> str:
        x1, y1, x2, y2 = (float(v) / pre.gain for v in m.groups())
        cx = lambda v: min(max(v, 0.0), float(pre.src_w))
        cy = lambda v: min(max(v, 0.0), float(pre.src_h))
        return '"box":[%.2f,%.2f,%.2f,%.2f]' % (cx(x1), cy(y1), cx(x2), cy(y2))

    return _BOX.sub(back, text)


def describe(pre: Prescaled | None) -> str:
    return f"resized on the host from {pre.src_w}x{pre.src_h} to {pre.w}x{pre.h}" if pre else ""


def prepare(inp, run_cfg: dict, enabled: bool = True):
    """An e8link Input with its pixels resized on the host when the sidecar's run
    settings name a prescale, and what was done (None: the input as it was)."""
    spec = run_cfg.get("prescale")
    if not enabled or not spec or run_cfg.get("input_kind") != "rgb888":
        return inp, None
    data, pre = apply(inp.data, inp.width, inp.height, spec)
    if pre is None:
        return inp, None
    return replace(inp, data=data, width=pre.w, height=pre.h, note=f"{inp.note}, {describe(pre)}"), pre


def record(pre: Prescaled | None) -> dict | None:
    """The host step as run.py's JSON record carries it."""
    return None if pre is None else {"kind": pre.kind, "from": [pre.src_w, pre.src_h], "to": [pre.w, pre.h]}
