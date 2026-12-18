<!-- Generated from metadata.yaml, artifacts.yaml and performance.yaml. Do not edit. -->

# L2CS-Gaze

**Gaze direction from a face crop, as pitch and yaw in degrees.** An L2CS-style depthwise-separable CNN regresses gaze pitch and yaw from a 224x224 face crop with two tanh heads.

**Intended use:** Estimating gaze direction from a face crop, for evaluating gaze estimation on an embedded NPU.

> **Use restriction:** This model must not be used for attention, engagement, driver, worker or student monitoring.

**On the chip:** The whole CNN runs on the Ethos-U85 from on-chip SRAM.

## On the Alif Ensemble E8

| | |
|---|---|
| Runs on | Ethos-U85-256 at 400 MHz, whole graph on the NPU. The Cortex-M55 resizes and normalizes the face crop, then reads the two angles from the output. |
| Board image | `arm/prebuilt/l2cs-gaze_alif-e8.elf` with `l2cs-gaze_ethosu85.pte` (int8). Int8; its angles drift from fp32, and how far on real faces is not published. |
| Latency | 3.904 ms per model call on silicon, 256 calls per second; the Cortex-M55 work around the call is not included |
| NPU time | 0.777 ms on silicon |
| Memory | 1,798 KB of on-chip SRAM, weights included |
| Size | program 84 KB, checkpoint 289 KB, 65 K parameters, 15.1 M MACs per call |
| Accuracy, fp32 | Pitch MAE 4.14 deg, Yaw MAE 4.33 deg (256 held-out renders from the training generator, in-distribution) |
| Accuracy, int8 graph on the host | Mean angular error 6.7404 deg against 6.7050 deg in fp32 |

## Across the NPUs

| NPU | Format | Graph | On-chip SRAM | NPU time, silicon | Note |
|---|---|---|---|---|---|
| Ethos-U85-256 | int8 | whole graph on the NPU | 1,798 KB | 0.777 ms | Int8; its angles drift from fp32, and how far on real faces is not published. |
| Ethos-U55-256 on Cortex-M55-HP | int8 | whole graph on the NPU | 1,080 KB | 2.513 ms* | Same int8 quantization as the Ethos-U85 program, which drifts from fp32. |
| Ethos-U55-128 on Cortex-M55-HE | int8 | whole graph on the NPU | 1,080 KB | not measured | Same int8 quantization as the Ethos-U85 program, which drifts from fp32. |

\* Timed by running the program alone on the NPU with the whole program staged in SRAM; a product image that reads the weights from MRAM is not measured.

## Run it

From the repository root:

```bash
# On a DK-E8: the prebuilt image (SEGGER J-Link software, the kit's debug USB port)
python3 -m pip install pylink-square Pillow
python3 boards/alif-e8/run.py vision/l2cs-gaze

# On a laptop: the fp32 model
python3 -m pip install -r catalog/vision/l2cs-gaze/python/requirements.txt
python3 catalog/vision/l2cs-gaze/python/demo.py

# Rebuild the image from source (the first build fetches the pinned toolchain)
python3 boards/alif-e8/build.py vision/l2cs-gaze
```

`boards/alif-e8/README.md` covers inputs; `arm/README.md` covers the C application.

## Limitations

- This model must not be used for attention, engagement, driver, worker or student monitoring.
- Synthetic-trained; it has never seen a real face, and accuracy on real faces is not measured.
- Needs a tight face crop; a whole frame shifts the answer by tens of degrees. Pair it with vision/yunet.
- Accuracy is on renders from the training generator, whose held-out draw also gated the checkpoint.
- Angles saturate toward plus or minus 90 degrees at the tanh heads.

## Source and licence

This model was developed by Analog Devices, Inc. and is licensed under the MIT License.

Licence: MIT, <https://opensource.org/licenses/MIT>.

Trained for this entry; paper: <https://arxiv.org/abs/2203.03339>.

Weights: Trained and int8-calibrated here on procedurally drawn faces with known gaze; no photograph or Gaze360 weight is used.

Reference: Abdelrahman et al., L2CS-Net: Fine-Grained Gaze Estimation in Unconstrained Environments, ICFSP 2023.

Every program, size and measurement: `artifacts.yaml` and `performance.yaml`.
