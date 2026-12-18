# Copyright © 2026 Analog Devices, Inc.
"""MobileNetV4-Conv-S: image classification laptop demo.

Loads the published timm checkpoint `mobilenetv4_conv_small.e2400_r224_in1k`
from the committed local file `weights/mobilenetv4-conv-s.pth` (15 MB, offline),
then classifies the supplied image into ImageNet-1K classes.

Usage:
    python demo.py                       # use ../input/golden-retriever.jpg
    python demo.py path/to/image.jpg
    python demo.py path/to/image.jpg --k 5
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import timm
import torch
from PIL import Image

HERE = Path(__file__).resolve().parent
MODEL_DIR = HERE.parent

DEFAULT_INPUT = MODEL_DIR / "input" / "golden-retriever.jpg"
LABELS_CACHE = MODEL_DIR / "weights" / "imagenet_classes.txt"
LABELS_URL = "https://raw.githubusercontent.com/pytorch/hub/master/imagenet_classes.txt"

MODEL_NAME = "mobilenetv4_conv_small.e2400_r224_in1k"
WEIGHTS = MODEL_DIR / "weights" / "mobilenetv4-conv-s.pth"


@dataclass(frozen=True)
class Prediction:
    class_idx: int
    label: str
    probability: float


def load_model() -> torch.nn.Module:
    print(f"loading {MODEL_NAME} from {WEIGHTS} ...", file=sys.stderr)
    model = timm.create_model(MODEL_NAME, pretrained=False)
    model.load_state_dict(torch.load(WEIGHTS, map_location="cpu", weights_only=True))
    model.eval()
    return model


def labels() -> list[str]:
    # The label list is committed, not fetched. A demo that downloads works
    # on the machine that built it and fails in a customer's air-gapped tree,
    # so an absent file is an error with the path in it, not a network call.
    if not LABELS_CACHE.exists():
        raise FileNotFoundError(
            f"expected the committed class list at {LABELS_CACHE} "
            f"(a copy of {LABELS_URL}); run `git lfs pull` from the repo root")
    return [line.strip() for line in LABELS_CACHE.read_text().splitlines() if line.strip()]


_TRANSFORM: object | None = None


def transform(model: torch.nn.Module | None = None):
    """The resize, crop and normalisation this checkpoint was trained under.

    Read off the architecture's own timm data config: 224x224 at crop_pct 0.875,
    bicubic, ImageNet mean and standard deviation. `model` is optional and only
    saves constructing the architecture a second time; the config is a property
    of the architecture, so both paths return the same transform.
    """
    global _TRANSFORM
    if _TRANSFORM is None:
        if model is None:
            model = timm.create_model(MODEL_NAME, pretrained=False)
        cfg = timm.data.resolve_model_data_config(model)
        _TRANSFORM = timm.data.create_transform(**cfg, is_training=False)
    return _TRANSFORM


def preprocess(input_path: Path, model: torch.nn.Module | None = None) -> torch.Tensor:
    """The (1, 3, 224, 224) float tensor the network takes, from an image file.

    This is the front end. Its output is what the int8 activation scales in the
    Ethos-U programs under `arm/npu/` are set from, and what `arm/pre_post.c`
    reproduces in C on the device, so the same photograph gives the same tensor
    on a laptop and on a board.
    """
    img = Image.open(str(input_path)).convert("RGB")
    return transform(model)(img).unsqueeze(0)


@torch.inference_mode()
def predict(input_path: Path, k: int = 3) -> tuple[list[Prediction], np.ndarray, list[str]]:
    """Return (top-K Prediction list, full softmax probs, class labels)."""
    model = load_model()
    x = preprocess(input_path, model)
    logits = model(x).cpu().numpy().squeeze()
    probs = _softmax(logits)
    top = np.argsort(-probs)[:k]
    names = labels()
    preds = [
        Prediction(int(i), names[int(i)] if int(i) < len(names) else f"class_{int(i)}", float(probs[int(i)]))
        for i in top
    ]
    return preds, probs, names


def _softmax(x: np.ndarray) -> np.ndarray:
    z = x - x.max()
    e = np.exp(z)
    return e / e.sum()


def infer(input_path: Path | None = None, k: int = 3) -> dict:
    """Classify one image.

    Returns `input` (the image path), `top` (the top-k `Prediction` list),
    `probs` (softmax over the 1000 classes) and `labels` (the class names).
    """
    input_path = Path(input_path or DEFAULT_INPUT)
    preds, probs, names = predict(input_path, k=k)
    return {"input": input_path, "top": preds, "probs": probs, "labels": names}


def summarize(raw: dict) -> dict:
    """The short answer: the input path and the ranked top-k classes."""
    return {
        "input": str(raw["input"]),
        "top": [
            {"rank": i + 1, "class_idx": p.class_idx, "label": p.label,
             "probability": round(p.probability, 4)}
            for i, p in enumerate(raw["top"])
        ],
    }


def run(input_path: Path | None = None, k: int = 3) -> dict:
    """Classify one image and return the ranked top-k classes."""
    return summarize(infer(input_path, k=k))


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
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    result = run(Path(args.input), k=args.k)
    if args.json:
        print(json.dumps(result, indent=2))
        return 0
    print(f"input:        {_shown(result['input'])}")
    print(f"top-{len(result['top'])}:")
    for entry in result["top"]:
        print(f"  {entry['class_idx']:>4}  {entry['label']:<20s}  p={entry['probability']:.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
