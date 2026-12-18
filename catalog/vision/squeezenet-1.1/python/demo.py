# Copyright © 2026 Analog Devices, Inc.
"""SqueezeNet 1.1: image classification laptop demo.

Usage:
    python demo.py                    # use ../input/golden-retriever.jpg
    python demo.py path/to/image.jpg
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torchvision.models as tvm
import torchvision.transforms as T
from PIL import Image

HERE = Path(__file__).resolve().parent
MODEL_DIR = HERE.parent

DEFAULT_INPUT = MODEL_DIR / "input" / "golden-retriever.jpg"
LABELS_CACHE = MODEL_DIR / "weights" / "imagenet_classes.txt"
LABELS_URL = "https://raw.githubusercontent.com/pytorch/hub/master/imagenet_classes.txt"


@dataclass(frozen=True)
class Prediction:
    class_idx: int
    label: str
    probability: float


def load_model() -> torch.nn.Module:
    model = tvm.squeezenet1_1(weights=None)
    model.load_state_dict(torch.load(MODEL_DIR / "weights" / "squeezenet-1.1.pth", map_location="cpu", weights_only=True))
    model.eval()
    return model


def preprocess(input_path: Path) -> torch.Tensor:
    transform = T.Compose([
        T.Resize(256),
        T.CenterCrop(224),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    img = Image.open(str(input_path)).convert("RGB")
    return transform(img).unsqueeze(0)


def labels() -> list[str]:
    # The label list is committed, not fetched. A demo that downloads works
    # on the machine that built it and fails in a customer's air-gapped tree,
    # so an absent file is an error with the path in it, not a network call.
    if not LABELS_CACHE.exists():
        raise FileNotFoundError(
            f"expected the committed class list at {LABELS_CACHE} "
            f"(a copy of {LABELS_URL}); run `git lfs pull` from the repo root")
    return [line.strip() for line in LABELS_CACHE.read_text().splitlines() if line.strip()]


def _softmax(x: np.ndarray) -> np.ndarray:
    z = x - x.max()
    e = np.exp(z)
    return e / e.sum()


@torch.inference_mode()
def predict(input_path: Path, k: int = 3) -> tuple[list[Prediction], np.ndarray, list[str]]:
    """Return (top-K Prediction list, full softmax probs, class labels)."""
    model = load_model()
    x = preprocess(input_path)
    logits = model(x).cpu().numpy().squeeze()
    probs = _softmax(logits)
    top = np.argsort(-probs)[:k]
    names = labels()
    preds = [
        Prediction(int(i), names[int(i)] if int(i) < len(names) else f"class_{int(i)}", float(probs[int(i)]))
        for i in top
    ]
    return preds, probs, names


def infer(input_path: Path | None = None, k: int = 3) -> dict:
    """Classify one image.

    Returns `input` (the image path), `top` (the top-k `Prediction` list),
    `probs` (softmax over the 1000 classes) and `labels` (the class names).
    """
    if input_path is None:
        input_path = DEFAULT_INPUT
    preds, probs, names = predict(input_path, k=k)
    return {"input": Path(input_path), "top": preds, "probs": probs, "labels": names}


def summarize(raw: dict) -> dict:
    """The short answer: the input path and the ranked top-k classes."""
    return {
        "input": str(raw["input"]),
        "top": [
            {"rank": i + 1, "class_idx": p.class_idx, "label": p.label, "probability": round(p.probability, 4)}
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
    parser = argparse.ArgumentParser()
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
    for e in result["top"]:
        print(f"  {e['class_idx']:>4}  {e['label']:<20s}  p={e['probability']:.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
