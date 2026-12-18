# Copyright © 2026 Analog Devices, Inc.
"""XLSR -- x4 single-image super-resolution laptop demo.

XLSR is a tiny (28k-param) CNN super-resolver. This demo takes a sample image,
builds a 512x512 high-resolution reference from it, degrades that reference to a
128x128 low-resolution input (anti-aliased area downsample), then runs XLSR to
upscale x4 back to 512x512. It reports PSNR against the reference alongside
the bicubic-upscale baseline for context, and saves the super-resolved PNG
only when ``--out`` (or ``out_dir``) is supplied -- the default run is
print-only.

The shipped artifact is Qualcomm AI Hub's w8a8 (int8) ONNX: uint8 RGB CHW input
in [0,255], uint8 RGB CHW output. No mean/std normalization.

Usage:
    python demo.py                       # default sample (cat.jpg)
    python demo.py ../input/street.jpg   # super-resolve a different image
    python demo.py img.jpg --out sr.png
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


HERE = Path(__file__).resolve().parent
MODEL_DIR = HERE.parent

WEIGHTS = MODEL_DIR / "weights" / "xlsr_w8a8.onnx"
INPUT_DIR = MODEL_DIR / "input"
DEFAULT_INPUT = INPUT_DIR / "cat.jpg"

# XLSR w8a8 is a fixed-shape graph: 128x128 in, 512x512 out (scale 4).
LR_SIZE = 128
HR_SIZE = 512
SCALE = HR_SIZE // LR_SIZE

_SESSION = None


def _session():
    global _SESSION
    if _SESSION is None:
        import onnxruntime as ort

        if not WEIGHTS.exists():
            raise FileNotFoundError(
                f"weights missing: expected {WEIGHTS} (run: git lfs pull)"
            )
        _SESSION = ort.InferenceSession(str(WEIGHTS), providers=["CPUExecutionProvider"])
    return _SESSION


def _psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    if mse <= 0.0:
        return 99.0
    return float(20.0 * np.log10(255.0) - 10.0 * np.log10(mse))


def _super_resolve(lr_bgr: np.ndarray) -> np.ndarray:
    """Run XLSR on a 128x128 BGR crop, return the 512x512 BGR SR image."""
    sess = _session()
    name = sess.get_inputs()[0].name
    rgb = cv2.cvtColor(lr_bgr, cv2.COLOR_BGR2RGB)
    x = np.transpose(rgb, (2, 0, 1))[None].astype(np.uint8)
    y = sess.run(None, {name: x})[0][0]  # 3,512,512 uint8 RGB
    sr_rgb = np.transpose(y, (1, 2, 0)).astype(np.uint8)
    return cv2.cvtColor(sr_rgb, cv2.COLOR_RGB2BGR)


def infer(input_path: Path | None = None, out_dir: Path | None = None) -> dict:
    """Super-resolve the centre square of one image x4.

    Returns `input` and `output` (paths; `output` is None without `out_dir`),
    `hr` (the 512x512 reference built from the image), `lr` (its 128x128
    area-downsampled copy, the model input) and `sr` (the 512x512 output), all
    BGR uint8.
    """
    if input_path is None:
        input_path = DEFAULT_INPUT
    input_path = Path(input_path)

    img = cv2.imread(str(input_path))
    if img is None:
        raise ValueError(f"could not read image: {input_path}")

    # Centre square-crop, build the HR reference at the output resolution, and
    # area-downsample it to the LR input.
    h, w = img.shape[:2]
    s = min(h, w)
    y0, x0 = (h - s) // 2, (w - s) // 2
    crop = img[y0 : y0 + s, x0 : x0 + s]
    hr = cv2.resize(crop, (HR_SIZE, HR_SIZE), interpolation=cv2.INTER_CUBIC)
    lr = cv2.resize(hr, (LR_SIZE, LR_SIZE), interpolation=cv2.INTER_AREA)

    sr = _super_resolve(lr)

    # The PNG is written only when an output directory is given.
    out_path = None
    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / "output_sr.png"
        cv2.imwrite(str(out_path), sr)

    return {"input": str(input_path), "output": str(out_path) if out_path is not None else None,
            "hr": hr, "lr": lr, "sr": sr}


def summarize(raw: dict) -> dict:
    """The short answer: shapes and PSNR against the reference, beside bicubic."""
    bicubic = cv2.resize(raw["lr"], (HR_SIZE, HR_SIZE), interpolation=cv2.INTER_CUBIC)
    psnr_db = round(_psnr(raw["sr"], raw["hr"]), 3)
    bicubic_psnr_db = round(_psnr(bicubic, raw["hr"]), 3)
    return {
        "input": raw["input"],
        "output": raw["output"],
        "scale": SCALE,
        "in_shape": [LR_SIZE, LR_SIZE],
        "out_shape": [HR_SIZE, HR_SIZE],
        "psnr_db": psnr_db,
        "bicubic_psnr_db": bicubic_psnr_db,
        "psnr_gain_db": round(psnr_db - bicubic_psnr_db, 3),
    }


def run(input_path: Path | None = None, out_dir: Path | None = None) -> dict:
    """Super-resolve one image and return the short answer."""
    return summarize(infer(input_path, out_dir))


def main() -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n", 1)[0])
    ap.add_argument("input", nargs="?", default=None, help="image to super-resolve")
    ap.add_argument("--out", default=None, help="output PNG path")
    args = ap.parse_args()
    out_path = Path(args.out).resolve() if args.out else None
    r = run(
        Path(args.input) if args.input else None,
        out_dir=out_path.parent if out_path else None,
    )
    if out_path is not None and r["output"] and Path(r["output"]) != out_path:
        Path(r["output"]).replace(out_path)
        r["output"] = str(out_path)
    print(
        f"scale=x{r['scale']} in={r['in_shape']} out={r['out_shape']} "
        f"psnr={r['psnr_db']} dB (bicubic {r['bicubic_psnr_db']} dB, "
        f"gain {r['psnr_gain_db']:+} dB)"
        + (f" -> {r['output']}" if r["output"] else "")
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
