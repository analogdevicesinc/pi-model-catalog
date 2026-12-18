# Copyright © 2026 Analog Devices, Inc.
"""NanoDet-Plus-m: 80-class object detection laptop demo.

Usage:
    python demo.py                       # ../input/dog.jpg at score 0.35, IoU 0.6
    python demo.py path/to/image.jpg
    python demo.py --score 0.3 --iou 0.5  # lower score, more of the tail
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

HERE = Path(__file__).resolve().parent
MODEL_DIR = HERE.parent

DEFAULT_INPUT = MODEL_DIR / "input" / "dog.jpg"
ONNX_PATH = MODEL_DIR / "weights" / "nanodet-plus-m_320.onnx"
LABELS_PATH = MODEL_DIR / "weights" / "coco_classes.txt"

INPUT_HW = 320
NUM_CLASSES = 80
REG_MAX = 7
STRIDES = (8, 16, 32, 64)

# The one operating point: detect(), run() and the command line all use it.
DEFAULT_SCORE = 0.35
DEFAULT_IOU = 0.6

# NanoDet uses BGR mean/std in OpenCV [0..255] units.
BGR_MEAN = np.array([103.53, 116.28, 123.675], dtype=np.float32)
BGR_STD = np.array([57.375, 57.12, 58.395], dtype=np.float32)


@dataclass(frozen=True)
class Detection:
    class_idx: int
    label: str
    score: float
    bbox: tuple[float, float, float, float]  # x1, y1, x2, y2 in original-image pixels


def load_labels() -> list[str]:
    return [line.strip() for line in LABELS_PATH.read_text().splitlines() if line.strip()]


def build_anchors() -> np.ndarray:
    """(cx, cy, stride) for every feature-map cell, concatenated across strides.

    The prior for cell (gx, gy) sits at (gx * stride, gy * stride), the cell's
    top-left corner, not its centre. That is the convention the checkpoint was
    trained under and it is what its box distribution is regressed against; a
    half-cell offset here shifts every predicted box right and down by half a
    stride, which costs little at IoU 0.50 and most of the score at IoU 0.75.
    """
    grids = []
    for s in STRIDES:
        h = w = INPUT_HW // s
        yy, xx = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
        cx = xx * s
        cy = yy * s
        stride_col = np.full_like(cx, s)
        grids.append(np.stack([cx.ravel(), cy.ravel(), stride_col.ravel()], axis=1))
    return np.concatenate(grids, axis=0).astype(np.float32)


def preprocess(input_path: Path) -> tuple[np.ndarray, tuple[int, int]]:
    img = Image.open(str(input_path)).convert("RGB")
    orig_w, orig_h = img.size
    resized = img.resize((INPUT_HW, INPUT_HW))
    a = np.asarray(resized, dtype=np.float32)[..., ::-1]  # RGB -> BGR
    a = (a - BGR_MEAN) / BGR_STD
    a = np.ascontiguousarray(a.transpose(2, 0, 1)[None])
    return a, (orig_w, orig_h)


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    m = x.max(axis=axis, keepdims=True)
    e = np.exp(x - m)
    return e / e.sum(axis=axis, keepdims=True)


def _decode(raw: np.ndarray, anchors: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return per-anchor (scores[A,80], boxes[A,4] in input-image pixels)."""
    scores = raw[:, :NUM_CLASSES]                              # already sigmoid'd
    reg = raw[:, NUM_CLASSES:].reshape(-1, 4, REG_MAX + 1)
    bins = np.arange(REG_MAX + 1, dtype=np.float32)
    dist = (_softmax(reg, axis=-1) * bins).sum(axis=-1)        # [A,4] in stride units
    cx, cy, s = anchors[:, 0], anchors[:, 1], anchors[:, 2]
    x1 = cx - dist[:, 0] * s
    y1 = cy - dist[:, 1] * s
    x2 = cx + dist[:, 2] * s
    y2 = cy + dist[:, 3] * s
    return scores, np.stack([x1, y1, x2, y2], axis=1)


def _nms(boxes: np.ndarray, scores: np.ndarray, iou_thresh: float) -> list[int]:
    idx = np.argsort(-scores)
    keep: list[int] = []
    while idx.size > 0:
        i = int(idx[0])
        keep.append(i)
        if idx.size == 1:
            break
        others = idx[1:]
        xx1 = np.maximum(boxes[i, 0], boxes[others, 0])
        yy1 = np.maximum(boxes[i, 1], boxes[others, 1])
        xx2 = np.minimum(boxes[i, 2], boxes[others, 2])
        yy2 = np.minimum(boxes[i, 3], boxes[others, 3])
        w = np.clip(xx2 - xx1, 0, None)
        h = np.clip(yy2 - yy1, 0, None)
        inter = w * h
        area_i = (boxes[i, 2] - boxes[i, 0]) * (boxes[i, 3] - boxes[i, 1])
        area_o = (boxes[others, 2] - boxes[others, 0]) * (boxes[others, 3] - boxes[others, 1])
        iou = inter / (area_i + area_o - inter + 1e-9)
        idx = others[iou < iou_thresh]
    return keep


def detect(
    input_path: Path,
    *,
    score_thresh: float = DEFAULT_SCORE,
    iou_thresh: float = DEFAULT_IOU,
    max_detections: int = 100,
) -> list[Detection]:
    labels = load_labels()
    anchors = build_anchors()
    sess = ort.InferenceSession(str(ONNX_PATH), providers=["CPUExecutionProvider"])
    x, (orig_w, orig_h) = preprocess(input_path)
    raw = sess.run(None, {sess.get_inputs()[0].name: x})[0][0]
    scores, boxes = _decode(raw, anchors)

    # Rescale boxes from 320x320 input to original pixels.
    sx, sy = orig_w / INPUT_HW, orig_h / INPUT_HW
    boxes[:, 0::2] *= sx
    boxes[:, 1::2] *= sy

    dets: list[Detection] = []
    for c in range(NUM_CLASSES):
        sc = scores[:, c]
        mask = sc > score_thresh
        if not mask.any():
            continue
        bb = boxes[mask]
        ss = sc[mask]
        for k in _nms(bb, ss, iou_thresh):
            x1, y1, x2, y2 = (float(v) for v in bb[k])
            dets.append(Detection(c, labels[c], float(ss[k]), (x1, y1, x2, y2)))
    dets.sort(key=lambda d: -d.score)
    return dets[:max_detections]


def infer(input_path: Path | None = None, score: float = DEFAULT_SCORE,
          iou: float = DEFAULT_IOU) -> dict:
    """Detect objects on one image.

    Returns `input` (the image path), `detections` (a list of `Detection`),
    `score` (the score threshold) and `iou` (the NMS IoU threshold).
    """
    if input_path is None:
        input_path = DEFAULT_INPUT
    dets = detect(input_path, score_thresh=score, iou_thresh=iou)
    return {"input": Path(input_path), "detections": dets, "score": score, "iou": iou}


def summarize(raw: dict) -> dict:
    """The short answer: the input path, rounded boxes and the thresholds."""
    detections = [
        {
            "class_idx": d.class_idx,
            "label": d.label,
            "score": round(d.score, 4),
            "bbox": [round(v, 1) for v in d.bbox],
        }
        for d in raw["detections"]
    ]
    return {
        "input": str(raw["input"]),
        "detections": detections,
        "threshold": raw["score"],
        "nms_iou_threshold": raw["iou"],
    }


def run(input_path: Path | None = None, score: float = DEFAULT_SCORE,
        iou: float = DEFAULT_IOU) -> dict:
    """Detections on one image as a JSON-ready dict."""
    return summarize(infer(input_path, score, iou))


def _display(path: str | Path) -> str:
    """A path to print: entry-relative when it is one of the bundled files.

    The bundled default resolves to wherever this catalog was unpacked, and the
    absolute form of it says more about the machine than about the run.
    """
    try:
        return str(Path(path).resolve().relative_to(MODEL_DIR))
    except ValueError:
        return str(path)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("input", nargs="?", default=str(DEFAULT_INPUT))
    parser.add_argument("--score", type=float, default=DEFAULT_SCORE)
    parser.add_argument("--iou", type=float, default=DEFAULT_IOU)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    result = run(Path(args.input), args.score, args.iou)
    if args.json:
        print(json.dumps(result, indent=2))
        return 0
    print(f"input:      {_display(result['input'])}")
    print(f"detections: {len(result['detections'])}")
    for d in result["detections"]:
        x1, y1, x2, y2 = d["bbox"]
        print(f"  {d['label']:<18s} score={d['score']:.3f}  bbox=({x1:.0f},{y1:.0f},{x2:.0f},{y2:.0f})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
