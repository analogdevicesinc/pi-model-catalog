"""PrNet -- GNSS pseudorange bias correction demo.

Reads a GNSS epoch CSV (per-satellite features), runs the PrNet RouteR head
(int8 ONNX) to predict each satellite's pseudorange bias, subtracts it from the
measured pseudorange residual, and reports how much the least-squares
position error shrinks once the learned bias is removed.

Per satellite the model consumes six features:

    cn0_dbhz, elevation_deg, azimuth_deg, pr_residual_m, pr_rate_mps,
    sv_clock_bias_m

Position error is the classic GNSS position-domain propagation: build the
line-of-sight geometry matrix G from each satellite's elevation/azimuth, then
solve G x = residual for the induced (east, north, up, clock) error. The
position error is the norm of the (east, north, up) part, before vs after the
bias correction.

Usage:
    python demo.py                          # bundled epoch
    python demo.py ../input/gnss_epoch.csv  # custom epoch CSV
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import onnxruntime as ort

HERE = Path(__file__).resolve().parent
MODEL_DIR = HERE.parent

INT8 = MODEL_DIR / "weights" / "prnet_int8.onnx"
FP32 = MODEL_DIR / "weights" / "prnet.onnx"
DEFAULT_INPUT = MODEL_DIR / "input" / "gnss_epoch.csv"

FEATURE_COLS = [
    "cn0_dbhz",
    "elevation_deg",
    "azimuth_deg",
    "pr_residual_m",
    "pr_rate_mps",
    "sv_clock_bias_m",
]


def _load_session() -> ort.InferenceSession:
    path = INT8 if INT8.exists() else FP32
    if not path.exists():
        raise FileNotFoundError(
            f"weights missing: expected {INT8} or {FP32} "
            "(run `git lfs pull`)"
        )
    return ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])


def _read_epochs(path: Path) -> list[tuple[str, np.ndarray]]:
    """Return [(epoch_label, features[N,6]), ...] from the CSV."""
    with path.open() as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"no rows in {path}")
    missing = [c for c in FEATURE_COLS if c not in rows[0]]
    if missing:
        raise ValueError(f"CSV missing feature columns: {missing}")

    epochs: dict[str, list[list[float]]] = {}
    order: list[str] = []
    for r in rows:
        key = r.get("epoch", "0")
        if key not in epochs:
            epochs[key] = []
            order.append(key)
        epochs[key].append([float(r[c]) for c in FEATURE_COLS])
    return [(k, np.asarray(epochs[k], dtype=np.float32)) for k in order]


def _position_error(feats: np.ndarray, residual: np.ndarray) -> float:
    """Least-squares position error (metres) induced by the pseudorange residual.

    Geometry matrix from per-satellite elevation/azimuth; least-squares solve
    for the (east, north, up, clock) error, return the ENU-position norm.
    """
    el = np.radians(feats[:, 1])
    az = np.radians(feats[:, 2])
    u_e = np.cos(el) * np.sin(az)
    u_n = np.cos(el) * np.cos(az)
    u_u = np.sin(el)
    G = np.stack([-u_e, -u_n, -u_u, np.ones_like(u_e)], axis=1)  # (N, 4)
    if G.shape[0] < 4:
        return float("nan")
    x, *_ = np.linalg.lstsq(G, residual, rcond=None)
    return float(np.linalg.norm(x[:3]))


def infer(input_path: Path | None = None) -> dict:
    """Predict the per-satellite pseudorange bias for every epoch of a CSV.

    Returns `input` (path) and `epochs`: one dict per epoch with `label`,
    `features` ((N, 6), the network input) and `correction` ((N,), the bias in
    metres the network predicts for each satellite).
    """
    path = Path(input_path) if input_path is not None else DEFAULT_INPUT
    if not path.exists():
        raise FileNotFoundError(f"input CSV not found: {path}")
    sess = _load_session()
    in_name = sess.get_inputs()[0].name
    epochs = []
    for label, feats in _read_epochs(path):
        corr = sess.run(None, {in_name: feats[None, ...]})[0].reshape(-1)  # (N,)
        epochs.append({"label": label, "features": feats, "correction": corr})
    return {"input": path, "epochs": epochs}


def summarize(raw: dict) -> dict:
    """The short answer: per-epoch and mean position error before and after correction."""
    scenarios: list[dict] = []
    all_corr: list[float] = []
    err_before: list[float] = []
    err_after: list[float] = []
    total_sats = 0

    for epoch in raw["epochs"]:
        feats, corr = epoch["features"], epoch["correction"]
        residual = feats[:, 3]  # pr_residual_m
        e_before = _position_error(feats, residual)
        e_after = _position_error(feats, residual - corr)
        n = int(feats.shape[0])
        total_sats += n
        all_corr.extend(np.abs(corr).tolist())
        if np.isfinite(e_before) and np.isfinite(e_after):
            err_before.append(e_before)
            err_after.append(e_after)

        reduction = (
            round((1.0 - e_after / e_before) * 100.0, 2)
            if e_before > 1e-6 else 0.0
        )
        scenarios.append(
            {
                "source": f"epoch {epoch['label']}",
                "label": f"{n} satellites tracked",
                "num_satellites": n,
                "mean_bias_correction_m": round(float(np.mean(np.abs(corr))), 4),
                "position_error_before_m": round(e_before, 4),
                "position_error_after_m": round(e_after, 4),
                "error_reduction_pct": reduction,
            }
        )

    mean_corr = round(float(np.mean(all_corr)), 4) if all_corr else 0.0
    pe_before = round(float(np.mean(err_before)), 4) if err_before else 0.0
    pe_after = round(float(np.mean(err_after)), 4) if err_after else 0.0

    return {
        "input": str(raw["input"]),
        "num_satellites": total_sats,
        "mean_bias_correction_m": mean_corr,
        "position_error_before_m": pe_before,
        "position_error_after_m": pe_after,
        "error_reduction_pct": round((1.0 - pe_after / pe_before) * 100.0, 2)
        if pe_before > 1e-6 else 0.0,
        "results": scenarios,
    }


def run(input_path: Path | None = None) -> dict:
    """Correct every epoch of a CSV and return the short answer."""
    return summarize(infer(input_path))


def main() -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n", 1)[0])
    ap.add_argument("input", nargs="?", default=None, help="GNSS epoch CSV")
    args = ap.parse_args()
    r = run(Path(args.input) if args.input else None)
    print(
        f"satellites={r['num_satellites']} "
        f"mean_bias_correction={r['mean_bias_correction_m']} m "
        f"pos_error {r['position_error_before_m']} -> {r['position_error_after_m']} m "
        f"({r['error_reduction_pct']}% better)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
