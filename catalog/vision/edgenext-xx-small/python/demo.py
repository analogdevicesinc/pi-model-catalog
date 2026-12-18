# Copyright © 2026 Analog Devices, Inc.
"""edgenext-xx-small: image classification laptop demo.

Loads the bundled timm `edgenext_xx_small.in1k` ImageNet-1K checkpoint from
`weights/edgenext-xx-small.pth` (5.3 MB), then classifies the supplied image
into ImageNet-1K classes.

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

MODEL_NAME = "edgenext_xx_small.in1k"
WEIGHTS = MODEL_DIR / "weights" / "edgenext-xx-small.pth"

# The shipped front end, the same one `arm/pre_post.h` (`IMAGENET_H`) and
# `metadata.yaml` (`input.shape`) use.
INPUT_SIZE = 224
CROP_PCT = 0.9
INTERPOLATION = "bicubic"
INPUT_MEAN = (0.485, 0.456, 0.406)
INPUT_STD = (0.229, 0.224, 0.225)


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


def build_transform():
    """The shipped front end, from the constants above and nothing else."""
    return timm.data.create_transform(
        input_size=(3, INPUT_SIZE, INPUT_SIZE),
        crop_pct=CROP_PCT,
        interpolation=INTERPOLATION,
        mean=INPUT_MEAN,
        std=INPUT_STD,
        crop_mode="center",
        is_training=False,
    )


def preprocess(input_path: Path, model: torch.nn.Module | None = None) -> torch.Tensor:
    """Image file to the (1, 3, INPUT_SIZE, INPUT_SIZE) tensor the model takes.

    `model` is accepted so callers can pass the loaded network, and unused: the
    front end is a property of the shipped configuration, not of the weights.
    """
    transform = build_transform()
    img = Image.open(str(input_path)).convert("RGB")
    return transform(img).unsqueeze(0)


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

    Returns `input` (path), `top` (the top-k Prediction list), `probs` (the
    softmax over all classes) and `labels` (class names in `probs` order).
    """
    if input_path is None:
        input_path = DEFAULT_INPUT
    preds, probs, names = predict(input_path, k=k)
    return {"input": str(input_path), "top": preds, "probs": probs, "labels": names}


def summarize(raw: dict) -> dict:
    """The short answer: the top-k classes with their probabilities."""
    return {
        "input": raw["input"],
        "top": [
            {"rank": i + 1, "class_idx": p.class_idx, "label": p.label, "probability": round(p.probability, 4)}
            for i, p in enumerate(raw["top"])
        ],
    }


def run(input_path: Path | None = None, k: int = 3) -> dict:
    """Classify one image and return the short answer."""
    return summarize(infer(input_path, k))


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
