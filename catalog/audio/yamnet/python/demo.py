"""YAMNet: AudioSet audio tagging (521 classes) and a 1024-D embedding.

16 kHz mono waveform -> log-mel front end (inside the ONNX graph) ->
MobileNetV1 -> per-patch 521-class sigmoid scores and a 1024-D embedding per
0.96 s patch (0.48 s hop). The demo reports the top tags over the clip, the
top tag per patch, and the mean-pooled embedding. Runs the int8 ONNX
(weights/yamnet_int8.onnx) with onnxruntime, or the fp32 ONNX if that is the
one present.

Usage:
    python demo.py                              # default: ../input/music_16k.wav
    python demo.py ../input/speech_clean_16k.wav
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import onnxruntime as ort
import soundfile as sf

HERE = Path(__file__).resolve().parent
MODEL_DIR = HERE.parent

INT8_ONNX = MODEL_DIR / "weights" / "yamnet_int8.onnx"
FP32_ONNX = MODEL_DIR / "weights" / "yamnet.onnx"
CLASS_MAP = MODEL_DIR / "weights" / "yamnet_class_map.csv"
DEFAULT_INPUT = MODEL_DIR / "input" / "music_16k.wav"

FP32_URL = "https://huggingface.co/zeropointnine/yamnet-onnx/resolve/main/yamnet.onnx"
CLASS_MAP_URL = (
    "https://huggingface.co/zeropointnine/yamnet-onnx/resolve/main/yamnet_class_map.csv"
)

SAMPLE_RATE = 16000
# YAMNet emits one score/embedding per 0.96 s patch, hopping 0.48 s.
PATCH_SEC = 0.96
HOP_SEC = 0.48
EMBED_DIM = 1024


def _resolve_model() -> Path:
    """The committed graph, int8 preferred; the demo never downloads."""
    if INT8_ONNX.exists():
        return INT8_ONNX
    if FP32_ONNX.exists():
        return FP32_ONNX
    raise FileNotFoundError(
        f"expected committed weights at {INT8_ONNX} or {FP32_ONNX} (converted "
        f"from {FP32_URL}); run `git lfs pull` from the repo root if these are "
        "LFS pointers")


def _load_classes() -> list[str]:
    if not CLASS_MAP.exists():
        raise FileNotFoundError(
            f"expected the committed class map at {CLASS_MAP} (a copy of "
            f"{CLASS_MAP_URL}); run `git lfs pull` from the repo root")
    names: list[str] = []
    with open(CLASS_MAP, newline="") as f:
        for row in csv.DictReader(f):
            names.append(row["display_name"])
    return names


def load_wav(path: Path) -> np.ndarray:
    wav, sr = sf.read(str(path))
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    wav = wav.astype(np.float32)
    if sr != SAMPLE_RATE:
        raise ValueError(f"expected {SAMPLE_RATE} Hz mono, got {sr} Hz")
    return wav


def infer(input_path: Path | None = None) -> dict:
    """Tag one clip.

    Returns `input` (path), `model` (the graph file run), `n_samples`,
    `classes` (the 521 AudioSet names), `scores` (per-patch sigmoid scores,
    patches x 521), `embeddings` (per-patch, patches x 1024) and `patch_spans`
    ((start_sec, end_sec) per patch).
    """
    if input_path is None:
        input_path = DEFAULT_INPUT
    input_path = Path(input_path)

    wav = load_wav(input_path)
    model_path = _resolve_model()
    sess = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    scores, embeddings, _mel = sess.run(None, {in_name: wav})
    scores = np.asarray(scores, dtype=np.float64)  # [n_patches, 521]
    # Each patch covers PATCH_SEC from i * HOP_SEC.
    spans = [(round(i * HOP_SEC, 3), round(round(i * HOP_SEC, 3) + PATCH_SEC, 3))
             for i in range(scores.shape[0])]
    return {
        "input": str(input_path),
        "model": model_path.name,
        "n_samples": len(wav),
        "classes": _load_classes(),
        "scores": scores,
        "embeddings": np.asarray(embeddings, dtype=np.float64),  # [n_patches, 1024]
        "patch_spans": spans,
    }


def summarize(raw: dict) -> dict:
    """The short answer: top tag per patch, top tags over the clip, and the embedding."""
    scores, classes = raw["scores"], raw["classes"]
    windows = []
    for (start, end), row in zip(raw["patch_spans"], scores):
        top = int(np.argsort(row)[::-1][0])
        windows.append((start, end, classes[top], round(round(float(row[top]), 6), 4)))

    # Clip-level ranking: each class's score summed over patches, normalised.
    agg = scores.sum(axis=0)
    agg = agg / max(agg.sum(), 1e-12)
    top_k = [{"label": classes[int(j)], "prob": round(float(agg[int(j)]), 6)}
             for j in np.argsort(agg)[::-1][:5]]

    embedding = raw["embeddings"].mean(axis=0)  # mean-pool across patches -> 1024-D
    return {
        "input": raw["input"],
        "sample_rate": SAMPLE_RATE,
        "duration_sec": round(raw["n_samples"] / SAMPLE_RATE, 3),
        "model": raw["model"],
        "embedding_dim": EMBED_DIM,
        "embedding": [round(float(v), 6) for v in embedding.tolist()],
        "windows": windows,
        "top_k": top_k,
    }


def run(input_path: Path | None = None) -> dict:
    """Tag one clip and return the short answer."""
    return summarize(infer(input_path))


def main() -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n", 1)[0])
    ap.add_argument("input", nargs="?", default=None, help="16 kHz mono wav")
    args = ap.parse_args()
    r = run(Path(args.input) if args.input else None)
    print(f"input:      {Path(r['input']).name}")
    print(f"duration:   {r['duration_sec']} s   windows: {len(r['windows'])}")
    print(f"embedding:  {r['embedding_dim']}-D (mean-pooled)")
    print("top tags:")
    for row in r["top_k"]:
        print(f"  {row['label']:<28} {row['prob']:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
