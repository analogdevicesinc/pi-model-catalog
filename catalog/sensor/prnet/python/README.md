# PrNet - Python demo

Predicts per-satellite GNSS pseudorange bias with the PrNet RouteR head (int8 ONNX) and reports how much the position error drops once the bias is removed.

```bash
python3 -m pip install -r requirements.txt
python3 demo.py                          # bundled epoch (input/gnss_epoch.csv)
python3 demo.py ../input/gnss_epoch.csv  # custom epoch CSV
```

`run(input_path=None) -> dict` returns:

- `num_satellites` - satellite observations processed
- `mean_bias_correction_m` - mean absolute bias removed per satellite
- `position_error_before_m` / `position_error_after_m` - least-squares position error before and after correction (metres)
- `error_reduction_pct` and `results` (per-epoch rows)

The CSV holds one row per satellite with six features: `cn0_dbhz`, `elevation_deg`, `azimuth_deg`, `pr_residual_m`, `pr_rate_mps`, `sv_clock_bias_m`. Rows are grouped by the `epoch` column; each epoch needs at least four satellites for the least-squares position solve.
