"""Whisper-tiny.en: English speech recognition demo.

Loads the openai/whisper-tiny.en checkpoint from the bundled local directory
``weights/hf/`` (model + processor saved via ``save_pretrained``), log-mel-
featurises the input audio into an 80x3000 fixed-length spectrogram, runs the
encoder once, and greedy-decodes the transcription. Runs fully offline.

Usage:
    python demo.py                        # use ../input/speech_clean_16k.wav
    python demo.py path/to/speech.wav
    python demo.py --json                 # the result as one JSON record

Every result carries `ai_generated: true`: the transcript is text the model generated.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

HERE = Path(__file__).resolve().parent
MODEL_DIR = HERE.parent

DEFAULT_INPUT = MODEL_DIR / "input" / "speech_clean_16k.wav"

HF_MODEL_ID = "openai/whisper-tiny.en"
# Local model + processor (save_pretrained output) so the demo loads offline.
LOCAL_WEIGHTS = MODEL_DIR / "weights" / "hf"
SAMPLE_RATE = 16000
WINDOW_SEC = 30
WINDOW_SAMPLES = SAMPLE_RATE * WINDOW_SEC  # 480000
MAX_NEW_TOKENS = 128
# The machine-readable mark on every result: the transcript is AI-generated text.
AI_GENERATED = True


def _quiet_transformers() -> None:
    """Mute transformers' notes about its own defaults and its weight-loading
    progress bar, and torch's note that output redirects are unsupported on this
    OS. None of them is about this run."""
    import logging

    from transformers.utils import logging as hf_logging

    logging.getLogger("torch.distributed.elastic.multiprocessing.redirects").setLevel(logging.ERROR)
    hf_logging.set_verbosity_error()
    hf_logging.disable_progress_bar()


def load_audio(path: Path) -> np.ndarray:
    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    if data.shape[1] > 1:
        data = data.mean(axis=1, keepdims=True)
    mono = data[:, 0]
    if sr != SAMPLE_RATE:
        from scipy.signal import resample_poly
        mono = resample_poly(mono, SAMPLE_RATE, sr).astype(np.float32)
    return mono


def pad_or_truncate(audio: np.ndarray, samples: int = WINDOW_SAMPLES) -> np.ndarray:
    if audio.shape[0] >= samples:
        return audio[:samples]
    out = np.zeros(samples, dtype=np.float32)
    out[: audio.shape[0]] = audio
    return out


def load_model():
    _quiet_transformers()
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    if not LOCAL_WEIGHTS.exists():
        raise FileNotFoundError(
            f"weights not found at {LOCAL_WEIGHTS}. Run `git lfs pull` to fetch them"
        )
    source = str(LOCAL_WEIGHTS)
    print(f"loading {LOCAL_WEIGHTS.relative_to(MODEL_DIR)} ...", file=sys.stderr)
    processor = WhisperProcessor.from_pretrained(source)
    model = WhisperForConditionalGeneration.from_pretrained(source)
    model.eval()
    return processor, model


@torch.inference_mode()
def transcribe(audio: np.ndarray) -> tuple[str, float | None]:
    """Return (text, mean log-probability of the generated tokens)."""
    processor, model = load_model()
    padded = pad_or_truncate(audio)
    features = processor(padded, sampling_rate=SAMPLE_RATE, return_tensors="pt").input_features
    out = model.generate(
        features,
        max_new_tokens=MAX_NEW_TOKENS,
        do_sample=False,
        num_beams=1,
        output_scores=True,
        return_dict_in_generate=True,
    )
    sequences = out.sequences  # (1, T)
    text = processor.batch_decode(sequences, skip_special_tokens=True)[0].strip()

    mean_logprob: float | None = None
    if getattr(out, "scores", None):
        # One score per generated token, aligned with the tail of ``sequences``.
        n_new = len(out.scores)
        chosen = sequences[0, -n_new:].tolist()
        logps: list[float] = []
        for step, token_id in enumerate(chosen):
            logits = out.scores[step][0]
            logsoftmax = torch.log_softmax(logits, dim=-1)
            logps.append(float(logsoftmax[int(token_id)].item()))
        if logps:
            mean_logprob = float(sum(logps) / len(logps))
    return text, mean_logprob


def infer(input_path: Path | None = None) -> dict:
    """Transcribe one clip.

    Returns `input` (the path), `audio` (float32 at 16 kHz), `text` (the
    transcript), `mean_logprob` (mean log-probability of the generated
    tokens, None when the decoder returned no scores) and `ai_generated`
    (always true: the transcript is AI-generated).
    """
    if input_path is None:
        input_path = DEFAULT_INPUT
    audio = load_audio(input_path)
    text, mean_logprob = transcribe(audio)
    return {"input": Path(input_path), "audio": audio, "text": text, "mean_logprob": mean_logprob,
            "ai_generated": AI_GENERATED}


def summarize(raw: dict) -> dict:
    """The short answer: the transcript, the clip length and the token log-probability."""
    out: dict = {
        "input": str(raw["input"]),
        "duration_sec": round(len(raw["audio"]) / SAMPLE_RATE, 3),
        "model": HF_MODEL_ID,
        "transcription": raw["text"],
        "text": raw["text"],
        "ai_generated": AI_GENERATED,
    }
    if raw["mean_logprob"] is not None:
        out["mean_token_logprob"] = round(raw["mean_logprob"], 4)
    return out


def run(input_path: Path | None = None) -> dict:
    """Transcribe one clip and return the short answer."""
    return summarize(infer(input_path))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("input", nargs="?", default=str(DEFAULT_INPUT))
    parser.add_argument("--json", action="store_true", help="print the result as one JSON record")
    args = parser.parse_args()
    r = run(Path(args.input))
    if args.json:
        print(json.dumps(r))
        return 0
    print(f"input:         {Path(r['input']).name}")
    print(f"duration:      {r['duration_sec']}s")
    print(f"transcription: {r['transcription']}")
    print(f"ai_generated:  {str(r['ai_generated']).lower()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
