"""Generate the bundled GNSS epoch CSVs for the PrNet demo.

Writes two files:

  - ``gnss_epoch.csv``          two mixed-sky epochs, the demo default.
  - ``gnss_sky_conditions.csv`` one urban-canyon epoch (5 satellites, low
                                elevation, weak signals, large multipath bias)
                                followed by one open-sky epoch (11 satellites,
                                high elevation, strong signals, small bias).

Both draw from the same multipath / troposphere bias model the shipped RouteR
head was trained on. The training module is not imported here because it pulls
in torch and onnxruntime.quantization; the two functions below are copied
verbatim from it instead. The copy is checked rather than trusted: ``--verify`` regenerates ``gnss_epoch.csv`` from
seed 7 and compares it byte for byte with the committed file, which fails the
moment the two drift apart.

``gnss_sky_conditions.csv`` is a second operating point, so the correction can
be checked against a different sky geometry rather than a single epoch.

Usage:
    python generate_input.py --verify     # check the default file round-trips
    python generate_input.py              # rewrite both files
"""
from __future__ import annotations

import argparse
import csv
import io
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent

HEADER = [
    "epoch",
    "svid",
    "cn0_dbhz",
    "elevation_deg",
    "azimuth_deg",
    "pr_residual_m",
    "pr_rate_mps",
    "sv_clock_bias_m",
]
CONSTELLATION = ["G", "R", "E", "C"]

# --- copied verbatim from the training bias model ---------------------------


def true_bias(cn0: np.ndarray, elev: np.ndarray, azim: np.ndarray) -> np.ndarray:
    """Physical multipath + residual-tropo bias in metres (smooth in features)."""
    elev_rad = np.radians(elev)
    azim_rad = np.radians(azim)
    sin_e = np.clip(np.sin(elev_rad), 0.087, None)  # cap the 1/sin blow-up at ~5 deg
    multipath = 4.0 * np.exp(-(cn0 - 20.0) / 12.0) / sin_e
    directional = np.cos(azim_rad)
    tropo = 1.5 * np.cos(elev_rad)
    return (0.5 * multipath * directional + tropo).astype(np.float32)


def synth_features(rng: np.random.Generator, n: int) -> np.ndarray:
    """Draw n per-satellite feature rows (n, 6)."""
    cn0 = rng.uniform(20.0, 50.0, n)
    elev = rng.uniform(5.0, 85.0, n)
    azim = rng.uniform(0.0, 360.0, n)
    pr_rate = rng.uniform(-900.0, 900.0, n)
    sv_clk = rng.uniform(-40.0, 40.0, n)
    bias = true_bias(cn0, elev, azim)
    noise = rng.normal(0.0, 0.4, n)
    pr_residual = bias + noise
    feats = np.stack([cn0, elev, azim, pr_residual, pr_rate, sv_clk], axis=1)
    return feats.astype(np.float32)


# --- sky-condition variant --------------------------------------------------


def sky_features(
    rng: np.random.Generator,
    n: int,
    cn0_range: tuple[float, float],
    elev_range: tuple[float, float],
) -> np.ndarray:
    """`synth_features` restricted to one sky condition.

    Same bias model, same noise, narrower CN0 and elevation windows. Both
    windows stay inside the training support (CN0 20-50 dB-Hz, elevation 5-85
    deg), so neither epoch asks the head to extrapolate.
    """
    cn0 = rng.uniform(*cn0_range, n)
    elev = rng.uniform(*elev_range, n)
    azim = rng.uniform(0.0, 360.0, n)
    pr_rate = rng.uniform(-900.0, 900.0, n)
    sv_clk = rng.uniform(-40.0, 40.0, n)
    bias = true_bias(cn0, elev, azim)
    noise = rng.normal(0.0, 0.4, n)
    pr_residual = bias + noise
    feats = np.stack([cn0, elev, azim, pr_residual, pr_rate, sv_clk], axis=1)
    return feats.astype(np.float32)


# --- writers ----------------------------------------------------------------


def _rows_to_csv(epochs: list[np.ndarray]) -> str:
    """Serialise [(features[N,6]), ...] with the committed formatting."""
    buf = io.StringIO()
    # lineterminator matches csv.writer's default on a file opened newline="",
    # which is what produced the committed files.
    w = csv.writer(buf, lineterminator="\r\n")
    w.writerow(HEADER)
    for epoch, feats in enumerate(epochs):
        for i in range(feats.shape[0]):
            svid = f"{CONSTELLATION[i % 4]}{(i * 3 + 5) % 32 + 1:02d}"
            cn0, elev, azim, res, rate, clk = feats[i]
            w.writerow([
                epoch,
                svid,
                f"{cn0:.1f}",
                f"{elev:.2f}",
                f"{azim:.2f}",
                f"{res:.3f}",
                f"{rate:.2f}",
                f"{clk:.3f}",
            ])
    return buf.getvalue()


def build_default() -> str:
    """Two mixed-sky epochs, seed 7. Reproduces the committed default byte for byte."""
    rng = np.random.default_rng(7)
    epochs = []
    for _ in range(2):
        n = rng.integers(9, 12)
        epochs.append(synth_features(rng, int(n)))
    return _rows_to_csv(epochs)


def build_sky_conditions() -> str:
    """Epoch 0 urban canyon (5 sats), epoch 1 open sky (11 sats), seed 4021."""
    rng = np.random.default_rng(4021)
    canyon = sky_features(rng, 5, cn0_range=(20.0, 30.0), elev_range=(5.0, 30.0))
    open_sky = sky_features(rng, 11, cn0_range=(40.0, 50.0), elev_range=(55.0, 85.0))
    return _rows_to_csv([canyon, open_sky])


def _write(path: Path, text: str) -> None:
    path.write_bytes(text.encode("ascii"))
    print(f"wrote {path} ({path.stat().st_size} bytes)")


def main() -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n", 1)[0])
    ap.add_argument("--verify", action="store_true",
                    help="check gnss_epoch.csv round-trips instead of writing")
    args = ap.parse_args()

    default_path = HERE / "gnss_epoch.csv"
    if args.verify:
        got = build_default().encode("ascii")
        have = default_path.read_bytes()
        if got == have:
            print(f"OK  {default_path.name} reproduces byte for byte ({len(have)} bytes)")
            return 0
        print(f"MISMATCH  {default_path.name}: generated {len(got)} bytes, "
              f"committed {len(have)} bytes")
        return 1

    _write(default_path, build_default())
    _write(HERE / "gnss_sky_conditions.csv", build_sky_conditions())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
