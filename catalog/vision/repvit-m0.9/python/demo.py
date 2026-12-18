# Copyright © 2026 Analog Devices, Inc.
"""RepViT-M0.9 - image classification laptop demo.

Loads the published timm checkpoint `repvit_m0_9.dist_300e_in1k` from the
committed local file `weights/repvit-m0.9.pth` (22 MB, offline), fuses the
RepVGG-style branches into the deploy graph, then classifies the supplied image
into ImageNet-1K classes.

Usage:
    python demo.py                       # use ../input/dog.jpg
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

DEFAULT_INPUT = MODEL_DIR / "input" / "dog.jpg"
LABELS_CACHE = MODEL_DIR / "weights" / "imagenet_classes.txt"
LABELS_URL = "https://raw.githubusercontent.com/pytorch/hub/master/imagenet_classes.txt"

MODEL_NAME = "repvit_m0_9.dist_300e_in1k"
WEIGHTS = MODEL_DIR / "weights" / "repvit-m0.9.pth"


@dataclass(frozen=True)
class Prediction:
    class_idx: int
    label: str
    probability: float


def load_model() -> torch.nn.Module:
    print(f"loading {MODEL_NAME} from {WEIGHTS} ...", file=sys.stderr)
    # Same rule as the class list below: an absent checkpoint is an error naming
    # the path, not a network call. Fetching would give a customer with no
    # network a connection error instead of the one fact they need, and a
    # customer with network a silent swap to weights this entry did not measure.
    if not WEIGHTS.exists():
        raise FileNotFoundError(
            f"expected the committed checkpoint at {WEIGHTS}; "
            f"run `git lfs pull` from the repo root")
    model = timm.create_model(MODEL_NAME, pretrained=False)
    model.load_state_dict(torch.load(WEIGHTS, map_location="cpu", weights_only=True))
    model.eval()
    # Reparameterize the multi-branch blocks into single convs (the deploy
    # graph, identical numerics, and what the shipped int8 ONNX contains).
    model.fuse()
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


def preprocess(input_path: Path, model: torch.nn.Module) -> torch.Tensor:
    cfg = timm.data.resolve_model_data_config(model)
    transform = timm.data.create_transform(**cfg, is_training=False)
    img = Image.open(str(input_path)).convert("RGB")
    return transform(img).unsqueeze(0)


def _softmax(x: np.ndarray) -> np.ndarray:
    z = x - x.max()
    e = np.exp(z)
    return e / e.sum()


@torch.inference_mode()
def predict(input_path: Path, k: int = 5) -> tuple[list[Prediction], np.ndarray, list[str]]:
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


def infer(input_path: Path | None = None, k: int = 5) -> dict:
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


def run(input_path: Path | None = None, k: int = 5) -> dict:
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
    parser.add_argument("--k", type=int, default=5)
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
