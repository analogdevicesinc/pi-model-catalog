"""yolov26n: COCO object detection laptop demo.

Runs the bundled `weights/yolo26n_dynamic.onnx` (the Ultralytics checkpoint exported
to ONNX) with onnxruntime, then detects objects on the supplied image and prints
each bounding box with its COCO class and confidence. The letterbox, decode and
NMS are in `model.py`.

Usage:
    python demo.py                            # use ../input/street_654e1dbd150d1887.jpg
    python demo.py path/to/image.jpg
    python demo.py path/to/image.jpg --conf 0.3
    python demo.py --json                     # machine-readable output
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODEL_DIR = HERE.parent
sys.path.insert(0, str(HERE))

DEFAULT_INPUT = MODEL_DIR / "input" / "street_654e1dbd150d1887.jpg"
WEIGHTS_DIR = MODEL_DIR / "weights"
WEIGHTS_PATH = WEIGHTS_DIR / "yolo26n_dynamic.onnx"


@dataclass(frozen=True)
class Detection:
    x1: float
    y1: float
    x2: float
    y2: float
    score: float
    class_id: int
    label: str


def _load_model():
    """The bundled ONNX graph under onnxruntime, with its class names."""
    from model import YoloOnnx
    return YoloOnnx(WEIGHTS_PATH)


def detect(input_path: Path, conf: float = 0.25, iou: float = 0.7,
           model=None) -> list[Detection]:
    """Boxes on one image. Pass `model` to reuse a loaded model.

    The checkpoint's end-to-end one-to-one head returns boxes without NMS, so
    `iou` does not change the result; it is accepted so callers can pass the
    same arguments as to the other YOLO entries.
    """
    if model is None:
        model = _load_model()
    boxes, _, _ = model.run(Path(input_path), conf=conf, iou=iou)
    return [Detection(x1=b.x1, y1=b.y1, x2=b.x2, y2=b.y2, score=b.score,
                      class_id=b.class_id,
                      label=model.names.get(b.class_id, f"class_{b.class_id}"))
            for b in boxes]


def infer(input_path: Path | None = None, conf: float = 0.25, iou: float = 0.7) -> dict:
    """Detect objects on one image.

    Returns `input` (the image path), `detections` (a list of `Detection`),
    `conf` (the score threshold) and `iou` (passed through; the end-to-end head runs no NMS).
    """
    if input_path is None:
        input_path = DEFAULT_INPUT
    input_path = Path(input_path)
    return {
        "input": input_path,
        "detections": detect(input_path, conf=conf, iou=iou),
        "conf": conf,
        "iou": iou,
    }


def summarize(raw: dict) -> dict:
    """The short answer: the input path, rounded boxes and the thresholds."""
    return {
        "input": str(raw["input"]),
        "detections": [
            {
                "class_id": d.class_id,
                "label": d.label,
                "score": round(d.score, 4),
                "bbox": [round(d.x1, 1), round(d.y1, 1), round(d.x2, 1), round(d.y2, 1)],
            }
            for d in raw["detections"]
        ],
        "threshold": raw["conf"],
        "nms_iou_threshold": raw["iou"],
    }


def run(input_path: Path | None = None, conf: float = 0.25, iou: float = 0.7) -> dict:
    """Detections on one image as a JSON-ready dict."""
    return summarize(infer(input_path, conf=conf, iou=iou))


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
    parser.add_argument("--iou", type=float, default=0.7,
                        help="accepted for parity with the other YOLO entries; the end-to-end head runs no NMS, so it does not change the boxes")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    result = run(Path(args.input), conf=args.conf, iou=args.iou)
    if args.json:
        print(json.dumps(result, indent=2))
        return 0
    print(f"input:       {_shown(result['input'])}")
    print(f"detections:  {len(result['detections'])}")
    for i, d in enumerate(result["detections"], 1):
        x1, y1, x2, y2 = d["bbox"]
        print(f"  {i:>2}. {d['label']:<15s}  conf={d['score']:.3f}  "
              f"bbox=({x1:.0f}, {y1:.0f}, {x2:.0f}, {y2:.0f})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
