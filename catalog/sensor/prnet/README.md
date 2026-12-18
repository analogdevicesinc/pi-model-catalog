<!-- Generated from metadata.yaml, artifacts.yaml and performance.yaml. Do not edit. -->

# PrNet

**GNSS pseudorange bias correction with a per-satellite MLP.** A small MLP reads six features per tracked satellite and regresses that satellite's pseudorange bias in metres.

**Intended use:** Correcting the pseudorange bias of each tracked satellite ahead of the position solver in a GNSS receiver.

**On the chip:** A whole epoch of satellites goes through the Ethos-U85 in one call, the whole graph on the NPU from on-chip SRAM.

## On the Alif Ensemble E8

| | |
|---|---|
| Runs on | Ethos-U85-256 at 400 MHz, whole graph on the NPU. The Cortex-M55 packs the epoch's satellites into 64 rows, then subtracts each predicted bias from its residual. |
| Board image | `arm/prebuilt/prnet_alif-e8.elf` with `prnet_ethosu85.pte` (a16w8) |
| Latency | 0.357 ms per model call on silicon, 0.04% of the 1,000 ms hop; the Cortex-M55 work around the call is not included |
| NPU time | 0.220 ms on silicon |
| Memory | 117 KB of on-chip SRAM, weights included |
| Size | program 52 KB, checkpoint 41 KB, 34 K parameters, 2.15 M MACs per call |
| Accuracy, int8 checkpoint | Position error after correction 0.5715 m (bundled synthetic epochs from the training bias model, 21 satellites, laptop int8 ONNX model) |
| Accuracy, a16w8 program | not measured for this program |

## Across the NPUs

| NPU | Format | Graph | On-chip SRAM | NPU time, silicon | Note |
|---|---|---|---|---|---|
| Ethos-U85-256 | a16w8 | whole graph on the NPU | 117 KB | 0.220 ms |   |
| Ethos-U55-256 on Cortex-M55-HP | int8 | whole graph on the NPU | 19 KB | 0.043 ms* | 8-bit activations; its corrections miss the fp32 reference. |
| Ethos-U55-128 on Cortex-M55-HE | int8 | whole graph on the NPU | 19 KB | not measured | Same 8-bit quantization as the Ethos-U55-256 program, which misses fp32. |

\* Timed by running the program alone on the NPU with the whole program staged in SRAM; a product image that reads the weights from MRAM is not measured.

## Run it

From the repository root:

```bash
# On a DK-E8: the prebuilt image (SEGGER J-Link software, the kit's debug USB port)
python3 -m pip install pylink-square
python3 boards/alif-e8/run.py sensor/prnet

# On a laptop: the int8 model
python3 -m pip install -r catalog/sensor/prnet/python/requirements.txt
python3 catalog/sensor/prnet/python/demo.py

# Rebuild the image from source (the first build fetches the pinned toolchain)
python3 boards/alif-e8/build.py sensor/prnet
```

`boards/alif-e8/README.md` covers inputs; `arm/README.md` covers the C application.

## Limitations

- Trained and scored on a synthetic bias model; never measured on a real GNSS trace. Retrain on receiver data.
- On the bundled epochs a three-term fit and a scaled copy of the residual column both beat it.
- Six-feature input, not the upstream 16-feature GSDC set; not a drop-in for the upstream checkpoint.
- The Ethos-U55 programs use 8-bit activations, and the Ethos-U55-256 one misses the fp32 correction.

## Source and licence

Licence: Apache-2.0, <https://www.apache.org/licenses/LICENSE-2.0>.

Upstream: <https://github.com/AILocAR/PrNet>; paper: <https://arxiv.org/abs/2309.12204>.

Weights: Upstream RouteR head topology, trained here on a synthetic GNSS bias model over six features.

Every program, size and measurement: `artifacts.yaml` and `performance.yaml`.
