"""yolov11n-seg: COCO instance segmentation laptop demo.

Runs the bundled `weights/yolo11n-seg_dynamic.onnx` (the Ultralytics checkpoint
exported to ONNX) with onnxruntime; the letterbox, decode, NMS and mask build are
in `model.py`. It runs instance segmentation on the supplied image, prints each
instance with its COCO class, confidence and mask coverage, and writes a
colorized mask-overlay PNG when ``--out`` (or ``out_dir``) is supplied --
the default run is print-only. The result dict also carries the free-space
fraction and a 64x64 obstacle occupancy grid, the same grid arm/pre_post.c
builds on the Cortex-M55.

Usage:
    python demo.py                            # use ../input/street_654e1dbd150d1887.jpg
    python demo.py path/to/image.jpg
    python demo.py path/to/image.jpg --conf 0.3
    python demo.py --out /tmp/seg_out         # overlay PNG destination
    python demo.py --json                     # machine-readable output
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MODEL_DIR = HERE.parent
sys.path.insert(0, str(HERE))

DEFAULT_INPUT = MODEL_DIR / "input" / "street_654e1dbd150d1887.jpg"
WEIGHTS_DIR = MODEL_DIR / "weights"
WEIGHTS_PATH = WEIGHTS_DIR / "yolo11n-seg_dynamic.onnx"

# Occupancy grid resolution (matches the 64x64 grid arm/pre_post.c builds
# from the masks on the Cortex-M55).
GRID_H, GRID_W = 64, 64


@dataclass(frozen=True)
class Instance:
    x1: float
    y1: float
    x2: float
    y2: float
    score: float
    class_id: int
    label: str
    mask_area_pct: float


def _load_model():
    """The bundled ONNX graph under onnxruntime, with its class names."""
    from model import YoloOnnx
    return YoloOnnx(WEIGHTS_PATH)


def segment(input_path: Path, conf: float = 0.25, iou: float = 0.7, model=None):
    """Run the model; return (instances, per-instance boolean masks, hw).

    Masks are at the source resolution with the letterbox padding cropped, so free
    space and the occupancy grid are not computed against padding. Pass ``model``
    to reuse a loaded model.
    """
    if model is None:
        model = _load_model()
    boxes, masks, (h, w) = model.run(Path(input_path), conf=conf, iou=iou, masks=True)
    instances = [Instance(
        x1=b.x1, y1=b.y1, x2=b.x2, y2=b.y2, score=b.score, class_id=b.class_id,
        label=model.names.get(b.class_id, f"class_{b.class_id}"),
        mask_area_pct=round(float(m.mean()) * 100.0, 3),
    ) for b, m in zip(boxes, masks)]
    return instances, list(masks), (h, w)


def _write_overlay(input_path: Path, instances: list[Instance],
                   masks: list[np.ndarray], out_dir: Path) -> Path:
    """Colourise each instance mask, alpha-blend onto the source image."""
    import cv2

    img = cv2.imread(str(input_path))
    if img is None:
        raise ValueError(f"could not read image: {input_path}")
    h, w = img.shape[:2]
    rng = np.random.default_rng(11)
    color = np.zeros((h, w, 3), dtype=np.uint8)
    for inst, m in zip(instances, masks):
        c = rng.integers(64, 255, size=3, dtype=np.uint8)
        mask_full = cv2.resize(m.astype(np.uint8), (w, h),
                               interpolation=cv2.INTER_NEAREST).astype(bool)
        color[mask_full] = c
        cv2.rectangle(img, (int(inst.x1), int(inst.y1)),
                      (int(inst.x2), int(inst.y2)), tuple(int(v) for v in c), 2)
        cv2.putText(img, f"{inst.label} {inst.score:.2f}",
                    (int(inst.x1), max(int(inst.y1) - 4, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    overlay = cv2.addWeighted(img, 0.6, color, 0.4, 0.0)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_png = out_dir / "yolov11n_seg_overlay.png"
    cv2.imwrite(str(out_png), overlay)
    return out_png


def infer(input_path: Path | None = None, conf: float = 0.25, iou: float = 0.7,
          out_dir: Path | None = None) -> dict:
    """Segment one image; write the overlay PNG only when ``out_dir`` is given.

    Returns `input` (the image path), `instances` (a list of `Instance`), `masks` (one boolean
    (h, w) mask per instance), `image_shape` ((h, w)), `conf`, `iou` and `overlay_path` (the PNG
    written, or None).
    """
    if input_path is None:
        input_path = DEFAULT_INPUT
    input_path = Path(input_path)
    out_dir = Path(out_dir) if out_dir is not None else None
    instances, masks, hw = segment(input_path, conf=conf, iou=iou)
    overlay_path = (_write_overlay(input_path, instances, masks, out_dir)
                    if out_dir is not None else None)
    return {
        "input": input_path,
        "instances": instances,
        "masks": masks,
        "image_shape": hw,
        "conf": conf,
        "iou": iou,
        "overlay_path": overlay_path,
    }


def summarize(raw: dict) -> dict:
    """The short answer: the instances, free space and the 64x64 occupancy grid."""
    instances, masks = raw["instances"], raw["masks"]
    h, w = raw["image_shape"]
    detections = [
        {
            "class_id": inst.class_id,
            "label": inst.label,
            "score": round(inst.score, 4),
            "bbox": [round(inst.x1, 1), round(inst.y1, 1),
                     round(inst.x2, 1), round(inst.y2, 1)],
            "mask_area_pct": inst.mask_area_pct,
        }
        for inst in instances
    ]

    # Union of all instance masks = occupied pixels; the complement is the
    # free space.
    if masks:
        union = np.zeros_like(masks[0], dtype=bool)
        for m in masks:
            union |= m
        occupied_pct = float(union.mean()) * 100.0
        # 64x64 occupancy grid (fraction of each cell covered, thresholded).
        import cv2
        grid = cv2.resize(union.astype(np.float32), (GRID_W, GRID_H),
                          interpolation=cv2.INTER_AREA)
        occupancy = (grid > 0.25).astype(int).tolist()
    else:
        occupied_pct = 0.0
        occupancy = [[0] * GRID_W for _ in range(GRID_H)]

    overlay_path = raw["overlay_path"]
    return {
        "input": str(raw["input"]),
        "image_shape": [h, w],
        "detections": detections,
        "free_space_pct": round(100.0 - occupied_pct, 3),
        "occupied_pct": round(occupied_pct, 3),
        "mask": occupancy,
        "mask_shape": [GRID_H, GRID_W],
        "mask_path": str(overlay_path) if overlay_path is not None else None,
        "score_threshold": raw["conf"],
    }


def run(input_path: Path | None = None, conf: float = 0.25, iou: float = 0.7,
        out_dir: Path | None = None) -> dict:
    """Segment one image and return the short answer; write the overlay when ``out_dir`` is given."""
    return summarize(infer(input_path, conf=conf, iou=iou, out_dir=out_dir))


def _shown(path) -> str:
    """A path inside this entry, shown relative to the entry; any other path as given."""
    p = Path(path).resolve()
    try:
        return str(p.relative_to(MODEL_DIR))
    except ValueError:
        return str(path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("input", nargs="?", default=str(DEFAULT_INPUT))
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.7)
    parser.add_argument("--out", default=None,
                        help="overlay PNG directory (print-only when omitted)")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    result = run(Path(args.input), conf=args.conf, iou=args.iou,
                 out_dir=Path(args.out) if args.out else None)
    if args.json:
        print(json.dumps(result, indent=2))
        return 0
    print(f"input:       {_shown(result['input'])}")
    print(f"instances:   {len(result['detections'])}")
    for i, d in enumerate(result["detections"], 1):
        x1, y1, x2, y2 = d["bbox"]
        print(f"  {i:>2}. {d['label']:<15s}  conf={d['score']:.3f}  "
              f"mask={d['mask_area_pct']:.1f}%  "
              f"bbox=({x1:.0f}, {y1:.0f}, {x2:.0f}, {y2:.0f})")
    print(f"free space:  {result['free_space_pct']:.1f}%")
    if result["mask_path"]:
        print(f"overlay:     {result['mask_path']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
