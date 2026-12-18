"""DeepFilterNet3 -- 48 kHz real-time speech enhancement, laptop demo.

Reads a noisy 48 kHz mono WAV, runs the published DeepFilterNet3 model
(hybrid DSP + NN: STFT + ERB bands in DSP, encoder + ERB-mask decoder + deep
filter decoder in the NN, complex mask + OLA in DSP), and writes the
enhanced WAV.

Usage:
    python demo.py                                 # input/speech_noisy_48k.wav -> python/output_enhanced.wav
    python demo.py path/to/noisy.wav --out clean.wav

The DFN3 model (config.ini + checkpoint) is bundled under
../weights/dfn3/DeepFilterNet3/, so the demo runs offline.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

# The DFN package imports torchaudio paths that newer torch lacks; a minimal
# shim is installed before `df.*` is imported.
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ta_shim  # noqa: F401, E402  -- side-effect import, must precede df

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402
from scipy.signal import resample_poly  # noqa: E402

import df.logger  # noqa: E402
from df.enhance import enhance, init_df  # noqa: E402

# The package logs its own git commit by running `git` beside its install, which
# prints "fatal: not a git repository" on every run outside a checkout. Skip it.
df.logger.get_commit_hash = lambda: None


MODEL_DIR = HERE.parent
DEFAULT_INPUT = MODEL_DIR / "input" / "speech_noisy_48k.wav"
DEFAULT_OUTPUT = HERE / "output_enhanced.wav"
# Local DFN3 model directory (config.ini + checkpoints/).
DFN3_MODEL_DIR = MODEL_DIR / "weights" / "dfn3" / "DeepFilterNet3"

SAMPLE_RATE = 48000


def load_audio(path: Path) -> np.ndarray:
    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    if data.shape[1] > 1:
        data = data.mean(axis=1, keepdims=True)
    mono = data[:, 0]
    if sr != SAMPLE_RATE:
        mono = resample_poly(mono, SAMPLE_RATE, sr).astype(np.float32)
    return mono


def _init_dfn3():
    """`(model, df_state)` from the bundled checkpoint directory, loaded from
    disk with no log file written."""
    model, df_state, _ = init_df(
        model_base_dir=str(DFN3_MODEL_DIR),
        log_level="ERROR",
        log_file=None,
    )
    return model, df_state


def load_model():
    """The DeepFilterNet3 network, without the DF filterbank state."""
    return _init_dfn3()[0]


@torch.inference_mode()
def run_dfn3(noisy: np.ndarray) -> np.ndarray:
    model, df_state = _init_dfn3()
    audio_t = torch.from_numpy(noisy).unsqueeze(0)  # (1, T) mono
    enhanced = enhance(model, df_state, audio_t)
    return enhanced.squeeze(0).cpu().numpy().astype(np.float32)


def rms_dbfs(x: np.ndarray) -> float:
    return float(20.0 * np.log10(np.sqrt(np.mean(x ** 2) + 1e-12) + 1e-12))


def infer(input_path: Path | None = None, output_path: Path | None = None) -> dict:
    """Enhance one clip and write it to output_path.

    Returns `input` and `output` (paths), `sample_rate`, and `noisy` and
    `enhanced` (float32 mono waveforms at `sample_rate`).
    """
    if input_path is None:
        input_path = DEFAULT_INPUT
    if output_path is None:
        output_path = DEFAULT_OUTPUT
    noisy = load_audio(input_path)
    enhanced = run_dfn3(noisy)
    sf.write(str(output_path), enhanced, SAMPLE_RATE, subtype="PCM_16")
    return {
        "input": str(input_path),
        "output": str(output_path),
        "sample_rate": SAMPLE_RATE,
        "noisy": noisy,
        "enhanced": enhanced,
    }


def summarize(raw: dict) -> dict:
    """The short answer: paths, sample rate, duration and input/output RMS."""
    return {
        "input": raw["input"],
        "output": raw["output"],
        "sample_rate": raw["sample_rate"],
        "duration_sec": round(len(raw["noisy"]) / raw["sample_rate"], 3),
        "input_rms_dbfs": round(rms_dbfs(raw["noisy"]), 2),
        "output_rms_dbfs": round(rms_dbfs(raw["enhanced"]), 2),
    }


def run(input_path: Path | None = None, output_path: Path | None = None) -> dict:
    """Enhance the input, write it to output_path and return the short answer."""
    return summarize(infer(input_path, output_path))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("input", nargs="?", default=str(DEFAULT_INPUT))
    parser.add_argument("--out", default=str(DEFAULT_OUTPUT))
    args = parser.parse_args()
    r = run(Path(args.input), Path(args.out))
    print(f"input:      {Path(r['input']).name} ({r['duration_sec']} s, {r['input_rms_dbfs']} dBFS)")
    print(f"enhanced:   {Path(r['output']).name} ({r['output_rms_dbfs']} dBFS)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
