"""The YOLO ONNX graph under onnxruntime, with the steps around it in numpy and OpenCV.

The graph in `weights/` is the Ultralytics checkpoint exported to ONNX with a
variable input height and width. This module does what the Ultralytics predictor
does around it, so no Ultralytics or PyTorch code is needed:

- read the image as OpenCV does (BGR, EXIF orientation applied);
- letterbox it: scale the long side to 640, keep the aspect ratio, resize with
  bilinear interpolation, and pad the short side with grey 114 only up to the next
  multiple of the stride (32), evenly on both sides (a 4:3 photo runs at 640x480);
- RGB, CHW, float32 in [0, 1];
- decode the output:
  - a `[1, 4 + nc (+ 32), anchors]` head: the best class per anchor above the
    score threshold, then per-class NMS, at most `max_det` boxes, highest score
    first;
  - a `[1, 300, 6]` end-to-end head (already one box per object): the score
    threshold only;
- scale the boxes back to the image's own pixels and clip them to it;
- for a segmentation graph, build each instance mask at the image's resolution
  from the 32 prototypes, crop it to its box and threshold it.
"""
from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

PAD_VALUE = 114
MAX_WH = 7680       # class offset that keeps NMS per class
MAX_NMS = 30000     # boxes kept for NMS, by score


@dataclass(frozen=True)
class Box:
    """One kept box in the image's own pixels."""
    x1: float
    y1: float
    x2: float
    y2: float
    score: float
    class_id: int


def read_bgr(path: Path) -> np.ndarray:
    """The image as an HxWx3 uint8 BGR array."""
    img = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"could not read image: {path}")
    return img


def letterbox(img: np.ndarray, size: int, stride: int) -> np.ndarray:
    """Resize `img` to fit a `size` square with its aspect ratio kept, padded evenly
    to the next multiple of `stride` on each side."""
    h0, w0 = img.shape[:2]
    r = min(size / h0, size / w0)
    new_w, new_h = round(w0 * r), round(h0 * r)
    dw, dh = ((size - new_w) % stride) / 2, ((size - new_h) % stride) / 2
    if (w0, h0) != (new_w, new_h):
        img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    top, bottom = round(dh - 0.1), round(dh + 0.1)
    left, right = round(dw - 0.1), round(dw + 0.1)
    return cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT,
                              value=(PAD_VALUE,) * 3)


def to_input(img: np.ndarray) -> np.ndarray:
    """A letterboxed BGR image as the graph's [1, 3, h, w] float32 RGB input."""
    x = img[..., ::-1].transpose(2, 0, 1)[None]
    return np.ascontiguousarray(x).astype(np.float32) / 255.0


def scale_boxes(boxes: np.ndarray, in_shape: tuple[int, int],
                img_shape: tuple[int, int]) -> np.ndarray:
    """xyxy boxes on the letterboxed input, mapped back to the image and clipped."""
    gain = min(in_shape[0] / img_shape[0], in_shape[1] / img_shape[1])
    pad_x = round((in_shape[1] - round(img_shape[1] * gain)) / 2 - 0.1)
    pad_y = round((in_shape[0] - round(img_shape[0] * gain)) / 2 - 0.1)
    boxes = boxes.copy()
    boxes[:, [0, 2]] -= pad_x
    boxes[:, [1, 3]] -= pad_y
    boxes[:, :4] /= gain
    boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, img_shape[1])
    boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, img_shape[0])
    return boxes


def nms(boxes: np.ndarray, scores: np.ndarray, iou: float) -> np.ndarray:
    """Greedy NMS: indices kept, highest score first; a box is dropped above `iou`."""
    order = np.argsort(-scores, kind="stable")
    x1, y1, x2, y2 = boxes.T
    area = (x2 - x1) * (y2 - y1)
    keep = []
    while order.size:
        i = order[0]
        keep.append(i)
        rest = order[1:]
        w = np.clip(np.minimum(x2[i], x2[rest]) - np.maximum(x1[i], x1[rest]), 0, None)
        h = np.clip(np.minimum(y2[i], y2[rest]) - np.maximum(y1[i], y1[rest]), 0, None)
        inter = w * h
        order = rest[inter / (area[i] + area[rest] - inter) <= iou]
    return np.asarray(keep, dtype=np.int64)


def decode(pred: np.ndarray, nc: int, conf: float, iou: float,
           max_det: int = 300) -> np.ndarray:
    """One image's head output to kept rows (x1, y1, x2, y2, score, class, *mask coefs),
    on the letterboxed input."""
    if pred.ndim == 2 and pred.shape[-1] == 6:            # end-to-end head, [300, 6]
        return pred[pred[:, 4] > conf][:max_det]
    x = pred.T                                            # [anchors, 4 + nc + extra]
    cls = x[:, 4:4 + nc]
    j = cls.argmax(1)
    score = cls[np.arange(len(x)), j]
    sel = score > conf
    x, j, score = x[sel], j[sel], score[sel]
    if not len(x):
        return np.zeros((0, 6 + x.shape[1] - 4 - nc), np.float32)
    cx, cy, w, h = x[:, 0], x[:, 1], x[:, 2], x[:, 3]
    xyxy = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1)
    rows = np.concatenate([xyxy, score[:, None], j[:, None].astype(np.float32),
                           x[:, 4 + nc:]], 1)
    if len(rows) > MAX_NMS:
        rows = rows[np.argsort(-rows[:, 4], kind="stable")[:MAX_NMS]]
    keep = nms(rows[:, :4] + rows[:, 5:6] * MAX_WH, rows[:, 4], iou)[:max_det]
    return rows[keep]


def masks_for(protos: np.ndarray, coefs: np.ndarray, boxes: np.ndarray,
              img_shape: tuple[int, int]) -> np.ndarray:
    """Boolean [n, h, w] instance masks at the image's resolution.

    Each mask is the prototype mix, cropped to the letterboxed image area, resized
    bilinearly to the image, cut to its own box (pixels rounded) and kept above 0."""
    c, mh, mw = protos.shape
    h0, w0 = img_shape
    gain = min(mh / h0, mw / w0)
    pad_w, pad_h = (mw - round(w0 * gain)) / 2, (mh - round(h0 * gain)) / 2
    top, left = round(pad_h - 0.1), round(pad_w - 0.1)
    bottom, right = mh - round(pad_h + 0.1), mw - round(pad_w + 0.1)
    with np.errstate(all="ignore"):   # some BLAS builds flag a finite float32 product
        mix = (coefs @ protos.reshape(c, -1)).reshape(-1, mh, mw)
    out = np.zeros((len(coefs), h0, w0), bool)
    small = len(coefs) < 50
    for i, (m, b) in enumerate(zip(mix, boxes)):
        m = cv2.resize(m[top:bottom, left:right], (w0, h0), interpolation=cv2.INTER_LINEAR)
        if small:
            x1, y1, x2, y2 = (int(v) for v in np.round(np.clip(b, 0, None)))
            keep = np.zeros_like(m, bool)
            keep[y1:y2, x1:x2] = True
        else:
            cols, rows_ = np.arange(w0)[None, :], np.arange(h0)[:, None]
            keep = (cols >= b[0]) & (cols < b[2]) & (rows_ >= b[1]) & (rows_ < b[3])
        out[i] = (m > 0) & keep
    return out


class YoloOnnx:
    """The exported graph and its class names, run one image at a time."""

    def __init__(self, path: Path):
        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        self.session = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
        meta = self.session.get_modelmeta().custom_metadata_map
        self.names = {int(k): str(v) for k, v in ast.literal_eval(meta["names"]).items()}
        self.size = max(ast.literal_eval(meta["imgsz"]))
        self.stride = int(meta["stride"])
        self.input_name = self.session.get_inputs()[0].name

    def run(self, path: Path, conf: float, iou: float, masks: bool = False):
        """Boxes on one image, in its own pixels, highest score first; with `masks`,
        also the boolean [n, h, w] instance masks. Returns (boxes, masks, (h, w))."""
        img = read_bgr(path)
        hw = img.shape[:2]
        x = to_input(letterbox(img, self.size, self.stride))
        outs = self.session.run(None, {self.input_name: x})
        rows = decode(outs[0][0], len(self.names), conf, iou)
        boxes = scale_boxes(rows[:, :4], x.shape[2:], hw)
        kept = None
        if masks:
            kept = masks_for(outs[1][0], rows[:, 6:], boxes, hw)
            has = kept.any(axis=(1, 2))
            rows, boxes, kept = rows[has], boxes[has], kept[has]
        found = [Box(float(b[0]), float(b[1]), float(b[2]), float(b[3]), float(r[4]), int(r[5]))
                 for b, r in zip(boxes, rows)]
        return found, kept, hw
