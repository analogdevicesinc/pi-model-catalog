<!-- Generated from metadata.yaml, artifacts.yaml and performance.yaml. Do not edit. -->

# TinierHAR

**Six-class human activity recognition from a 6-axis IMU.** Depthwise-separable 1D convolutions and a GRU classify each standardised 128-sample window of accelerometer and gyroscope data.

**Intended use:** Recognising everyday physical activities from a wearable accelerometer and gyroscope.

**On the chip:** The whole graph, GRU unrolled, runs on the Ethos-U85 from on-chip SRAM and on both Ethos-U55s.

## On the Alif Ensemble E8

| | |
|---|---|
| Runs on | Ethos-U85-256 at 400 MHz, whole graph on the NPU. The Cortex-M55 standardises each channel of the window, then takes the softmax argmax. |
| Board image | `arm/prebuilt/tinierhar_alif-e8.elf` with `tinierhar_ethosu85.pte` (int8) |
| Latency | 0.357 ms per model call on silicon, 0.03% of the 1,280 ms hop; the Cortex-M55 work around the call is not included |
| NPU time | 0.278 ms on silicon |
| Memory | 131 KB of on-chip SRAM, weights included |
| Size | program 125 KB, checkpoint 59 KB, 11.7 K parameters, 374 K MACs per call |
| Accuracy, fp32 | Balanced accuracy 0.7674 (KU-HAR, HHAR and WISDM test subjects (27), split by subject, standardised windows) |
| Accuracy, int8 graph on the host | Balanced accuracy 0.7684 against 0.7674 in fp32 |

## Across the NPUs

| NPU | Format | Graph | On-chip SRAM | NPU time, silicon |
|---|---|---|---|---|
| Ethos-U85-256 | int8 | whole graph on the NPU | 131 KB | 0.278 ms |
| Ethos-U55-256 on Cortex-M55-HP | int8 | whole graph on the NPU | 9 KB | 0.685 ms* |
| Ethos-U55-128 on Cortex-M55-HE | int8 | whole graph on the NPU | 9 KB | not measured |

\* Timed by running the program alone on the NPU with the whole program staged in SRAM; a product image that reads the weights from MRAM is not measured.

## Run it

From the repository root:

```bash
# On a DK-E8: the prebuilt image (SEGGER J-Link software, the kit's debug USB port)
python3 -m pip install pylink-square
python3 boards/alif-e8/run.py sensor/tinierhar

# On a laptop: the fp32 model
python3 -m pip install -r catalog/sensor/tinierhar/python/requirements.txt
python3 catalog/sensor/tinierhar/python/demo.py

# Rebuild the image from source (the first build fetches the pinned toolchain)
python3 boards/alif-e8/build.py sensor/tinierhar
```

`boards/alif-e8/README.md` covers inputs; `arm/README.md` covers the C application.

## Limitations

- Balanced accuracy on unseen subjects is under its design target (78%); sitting and standing hold most errors.
- Low-passing input at 9 Hz drops balanced accuracy by more than the 3-point design allowance, mostly laying.
- Trained on phones at the waist or in a trouser pocket; wrist, hand and bag placements are not measured.
- Laying comes from one corpus and stairs mostly from one; no cross-corpus figure is published.
- Standardisation makes a still or dead sensor read as sitting; a transition takes its dominant label.

## Source and licence

This model was developed by Analog Devices, Inc. and is licensed under the MIT License.

Licence: MIT, <https://opensource.org/licenses/MIT>.

Trained for this entry; paper: <https://arxiv.org/abs/2507.07949>.

Weights: Trained on KU-HAR, HHAR and WISDM, six activities, split by subject.

Reference: Bian et al., TinierHAR: Towards Ultra-Lightweight Deep Learning Models for Efficient Human Activity Recognition on Edge Devices, 2025, arXiv 2507.07949.

Reference: Sikder and Nahid, KU-HAR: An open dataset for heterogeneous human activity recognition, Pattern Recognition Letters 146, 2021 (data CC BY 4.0).

Reference: Stisen et al., Smart Devices are Different: Assessing and Mitigating Mobile Sensing Heterogeneities for Activity Recognition, ACM SenSys 2015 (HHAR, CC BY 4.0).

Reference: Weiss, WISDM Smartphone and Smartwatch Activity and Biometrics Dataset, UCI Machine Learning Repository, 2019 (CC BY 4.0).

Every program, size and measurement: `artifacts.yaml` and `performance.yaml`.
