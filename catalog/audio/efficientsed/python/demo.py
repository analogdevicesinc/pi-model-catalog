"""EfficientSED: frame-level sound event detection over 447 AudioSet Strong classes, laptop demo.

Reads a WAV of any rate, resamples it to 16 kHz mono, runs the model over consecutive 10 s windows
and prints every detected event with its onset and offset, then the clip-level tags.

Usage:
    python demo.py                              # bundled scene from ../input/
    python demo.py path/to/audio.wav
    python demo.py path/to/audio.wav --threshold 0.3
    python demo.py --out /tmp/efficientsed      # also write events.csv there
"""
from __future__ import annotations

import argparse
import csv
import sys
from math import ceil, gcd
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy.ndimage import median_filter
from scipy.signal import resample_poly

HERE = Path(__file__).resolve().parent
MODEL_DIR = HERE.parent
sys.path.insert(0, str(HERE))
import model as M  # noqa: E402

DEFAULT_INPUT = MODEL_DIR / "input" / "scene_speech_alarm_music.wav"
WEIGHTS = MODEL_DIR / "weights" / "efficientsed_fmn04_tf104.pt"
CLASSES = MODEL_DIR / "weights" / "efficientsed_classes.csv"

# A class is active in a 40 ms frame when its probability, after a 9-frame (360 ms) median filter,
# is above THRESHOLD, the value that maximised all-class event F1 on assembled scenes of
# CC0 and CC BY FSD50K development clips.
THRESHOLD = 0.30
MEDIAN_FRAMES = 9
TOP_K = 5
BATCH_WINDOWS = 8


def load_model(logits: bool = False) -> M.EfficientSED:
    """The committed checkpoint. Raises when the weights are missing rather than running unweighted.

    With ``logits=True`` the network returns the class-head logits, which is where the compiled
    Ethos-U program ends; the sigmoid over them is applied after the call.
    """
    if not WEIGHTS.is_file():
        raise FileNotFoundError(f"weights missing at {WEIGHTS}")
    net = M.EfficientSED(logits=logits)
    net.load_state_dict(torch.load(WEIGHTS, map_location="cpu", weights_only=True))
    return net.eval()


def load_audio(path: Path | str) -> tuple[np.ndarray, int]:
    """Mono float32 at 16 kHz, and the file's own sample rate."""
    x, sr = sf.read(str(path), dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    if sr != M.SAMPLE_RATE:
        g = gcd(int(sr), M.SAMPLE_RATE)
        x = resample_poly(x, M.SAMPLE_RATE // g, int(sr) // g).astype(np.float32)
    return np.ascontiguousarray(x, dtype=np.float32), int(sr)


@torch.inference_mode()
def predict_frames(audio: np.ndarray, net: M.EfficientSED | None = None, logits: bool = False) -> np.ndarray:
    """(n_frames, 447) probabilities at 40 ms, one row per frame of the clip, or with ``logits=True``
    the logits before the sigmoid.

    The clip is cut into consecutive 10 s windows, each read with 16 ms of the neighbouring audio
    either side, and the last window is zero-filled past the end of the clip. Rows past the end of
    the clip are dropped. The network is called for logits and the sigmoid is applied here, the
    same split as the Ethos-U program, which returns logits, and the Cortex-M code after it.
    """
    net = net or load_model(logits=True)
    net_logits = bool(getattr(net, "logits", False))
    if logits and not net_logits:
        raise ValueError("logits=True needs a network built with load_model(logits=True)")
    n_windows = max(1, ceil(len(audio) / M.WINDOW_SAMPLES))
    rows = []
    for b in range(0, n_windows, BATCH_WINDOWS):
        mels = torch.cat([M.compute_features(M.window_buffer(audio, w * M.WINDOW_SAMPLES))
                          for w in range(b, min(b + BATCH_WINDOWS, n_windows))])
        out = net(mels).reshape(-1, M.N_CLASSES)
        rows.append(torch.sigmoid(out) if net_logits and not logits else out)
    probs = torch.cat(rows).numpy()
    n_frames = max(1, ceil(len(audio) * M.OUT_FRAMES / M.WINDOW_SAMPLES))
    return probs[:n_frames]


def detect_events(probs: np.ndarray, classes: list[str], threshold: float = THRESHOLD,
                  median: int = MEDIAN_FRAMES) -> list[dict]:
    """Merged above-threshold spans per class, sorted by onset."""
    smooth = median_filter(probs, size=(median, 1)) if median > 1 else probs
    active = smooth > threshold
    events = []
    for c in np.flatnonzero(active.any(axis=0)):
        col = np.concatenate(([False], active[:, c], [False])).astype(np.int8)
        edges = np.flatnonzero(np.diff(col))
        for a, b in zip(edges[::2], edges[1::2]):
            events.append({
                "start_sec": round(float(a) * M.FRAME_SEC, 2),
                "end_sec": round(float(b) * M.FRAME_SEC, 2),
                "label": classes[c],
                "peak_prob": round(float(probs[a:b, c].max()), 4),
            })
    events.sort(key=lambda e: (e["start_sec"], -e["peak_prob"]))
    return events


def infer(input_path: Path | str | None = None, out_dir: Path | str | None = None,
          threshold: float = THRESHOLD) -> dict:
    """Detect events in one clip. Writes events.csv only when ``out_dir`` is given.

    Returns `input` (path), `input_sample_rate`, `audio` (16 kHz float32), `classes` (labels in
    head order), `probs` ((n_frames, 447) frame probabilities), `threshold`, `segments` (merged
    above-threshold spans) and `events_csv` (the path written, or None).
    """
    path = Path(input_path) if input_path else DEFAULT_INPUT
    audio, sr_in = load_audio(path)
    classes = M.load_classes(CLASSES)
    probs = predict_frames(audio)
    segments = detect_events(probs, classes, threshold)
    csv_path = None
    if out_dir is not None:
        d = Path(out_dir)
        d.mkdir(parents=True, exist_ok=True)
        csv_path = d / "events.csv"
        with csv_path.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["start_sec", "end_sec", "label", "peak_prob"])
            for s in segments:
                w.writerow([s["start_sec"], s["end_sec"], s["label"], s["peak_prob"]])
        csv_path = csv_path.resolve()
    return {
        "input": path,
        "input_sample_rate": sr_in,
        "audio": audio,
        "classes": classes,
        "probs": probs,
        "threshold": float(threshold),
        "segments": segments,
        "events_csv": csv_path,
    }


def summarize(raw: dict) -> dict:
    """The short answer: the events, the clip-level tags (maximum over frames) and the top tag."""
    probs, classes, segments = raw["probs"], raw["classes"], raw["segments"]
    clip = probs.max(axis=0)
    order = np.argsort(clip)[::-1]
    out: dict = {
        "input": str(raw["input"]),
        "input_sample_rate": raw["input_sample_rate"],
        "sample_rate": M.SAMPLE_RATE,
        "duration_sec": round(len(raw["audio"]) / M.SAMPLE_RATE, 3),
        "frame_sec": M.FRAME_SEC,
        "n_frames": int(len(probs)),
        "threshold": raw["threshold"],
        "median_filter_frames": MEDIAN_FRAMES,
        "n_events": len(segments),
        "n_event_classes": len({s["label"] for s in segments}),
    }
    out["top_k"] = [{"label": classes[i], "prob": round(float(clip[i]), 4)} for i in order[:TOP_K]]
    out["segments"] = segments
    out["prediction"] = out["top_k"][0]["label"]
    out["confidence"] = out["top_k"][0]["prob"]
    if raw["events_csv"] is not None:
        out["events_csv"] = str(raw["events_csv"])
    return out


def run(input_path: Path | str | None = None, out_dir: Path | str | None = None,
        threshold: float = THRESHOLD) -> dict:
    """Detect events in one clip and return the short answer. Writes events.csv only when
    ``out_dir`` is given."""
    return summarize(infer(input_path, out_dir, threshold))


def main() -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n", 1)[0])
    parser.add_argument("input", nargs="?", default=str(DEFAULT_INPUT))
    parser.add_argument("--threshold", type=float, default=THRESHOLD,
                        help="frame probability above which a class counts as active")
    parser.add_argument("--out", default=None, help="directory for events.csv (default: print only)")
    args = parser.parse_args()
    r = run(Path(args.input), out_dir=args.out, threshold=args.threshold)

    print(f"input:       {Path(r['input']).name} ({r['input_sample_rate']} Hz in, run at 16 kHz)")
    print(f"duration:    {r['duration_sec']:.2f} s, {r['n_frames']} frames of 40 ms")
    print(f"threshold:   {r['threshold']:.2f} after a {r['median_filter_frames']}-frame median filter")
    print(f"events:      {r['n_events']} across {r['n_event_classes']} classes")
    for s in r["segments"]:
        print(f"  {s['start_sec']:6.2f} - {s['end_sec']:6.2f} s  {s['label']:40s} {s['peak_prob']:.3f}")
    print("clip tags (max over frames):")
    for t in r["top_k"]:
        print(f"  {t['label']:40s} {t['prob']:.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
