"""Compatibility shim for the DeepFilterNet pip wheel on torch >= 2.1.

The upstream `df` package imports a handful of `torchaudio` paths that
were removed or relocated after torchaudio 2.0 (`AudioMetaData`,
`compliance.kaldi.resample_waveform`, the top-level `load/save/info`
helpers under the old `backend` namespace). This catalog does not use
any of those functions -- `python/demo.py` uses `soundfile` for WAV I/O
and `scipy.signal.resample_poly` for resampling -- but we still need the
imports at the top of `df.io` to resolve cleanly.

Import this module BEFORE any `from df.*` import. It is idempotent.
"""
from __future__ import annotations

import sys
import types


def _stub(name: str) -> types.ModuleType:
    if name in sys.modules:
        return sys.modules[name]
    mod = types.ModuleType(name)
    sys.modules[name] = mod
    return mod


# Keep native torchaudio if it loads -- otherwise install a stub tree.
try:
    import torchaudio as _native  # noqa: F401
except Exception:  # pragma: no cover - defensive
    _native_available = False
else:
    _native_available = True

if not _native_available:
    ta = _stub("torchaudio")
    ta.__version__ = "stub"

    def _load(*_a, **_kw):
        raise RuntimeError("torchaudio.load() not available; use soundfile")

    def _save(*_a, **_kw):
        raise RuntimeError("torchaudio.save() not available; use soundfile")

    def _info(*_a, **_kw):
        return _AudioMetaData(sample_rate=48000)

    ta.load = _load
    ta.save = _save
    ta.info = _info


class _AudioMetaData:
    """Minimal replacement for `torchaudio.backend.common.AudioMetaData`."""

    def __init__(
        self,
        sample_rate: int = 0,
        num_frames: int = 0,
        num_channels: int = 0,
        bits_per_sample: int = 0,
        encoding: str = "",
    ) -> None:
        self.sample_rate = sample_rate
        self.num_frames = num_frames
        self.num_channels = num_channels
        self.bits_per_sample = bits_per_sample
        self.encoding = encoding


_backend = _stub("torchaudio.backend")
_common = _stub("torchaudio.backend.common")
_common.AudioMetaData = _AudioMetaData
_backend.common = _common

_compliance = _stub("torchaudio.compliance")
_kaldi = _stub("torchaudio.compliance.kaldi")


def _resample_waveform_stub(*_a, **_kw):  # pragma: no cover
    raise RuntimeError(
        "torchaudio.compliance.kaldi.resample_waveform not available; "
        "use scipy.signal.resample_poly instead"
    )


_kaldi.resample_waveform = _resample_waveform_stub
_compliance.kaldi = _kaldi

_transforms = _stub("torchaudio.transforms")


class _ResampleStub:  # pragma: no cover
    def __init__(self, *_a, **_kw):
        pass


_transforms.Resample = _ResampleStub

_functional = _stub("torchaudio.functional")


def _resample_stub(*_a, **_kw):  # pragma: no cover
    raise RuntimeError("torchaudio.functional.resample stub")


_functional.resample = _resample_stub

# Re-attach sub-packages to the parent module so attribute access works.
if "torchaudio" in sys.modules:
    root = sys.modules["torchaudio"]
    root.backend = _backend
    root.compliance = _compliance
    root.transforms = _transforms
    root.functional = _functional
