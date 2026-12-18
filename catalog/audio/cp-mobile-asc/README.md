<!-- Generated from metadata.yaml, artifacts.yaml and performance.yaml. Do not edit. -->

# CP-Mobile ASC

**30-class environmental sound classification.** A CP-Mobile network of inverted-bottleneck blocks with broadcast residuals names the sound in a 1 s log-mel window.

**Intended use:** Naming the everyday sound in a one-second audio window, for sound-aware consumer and smart-home devices.

**On the chip:** The CP-Mobile network runs whole on the Ethos-U85 from on-chip SRAM, and whole on both Ethos-U55s, the Cortex-M55-HE's included.

## On the Alif Ensemble E8

| | |
|---|---|
| Runs on | Ethos-U85-256 at 400 MHz, whole graph on the NPU. The Cortex-M55 computes the 256-band log-mel window, then takes softmax and the top-1 class. |
| Board image | `arm/prebuilt/cp-mobile-asc_alif-e8.elf` with `cp-mobile-asc_ethosu85.pte` (int8); needs all 8 MiB of SRAM, SRAM1 powered |
| Latency | 11.62 ms per model call on silicon, 86 calls per second; the Cortex-M55 work around the call is not included |
| NPU time | 12.08 ms on silicon |
| Memory | 840 KB of on-chip SRAM, weights included |
| Size | program 116 KB, checkpoint 255 KB, 55.4 K parameters, 32.1 M MACs per call |
| Accuracy, fp32 | Per-window balanced accuracy 0.5066 (FSD50K eval-split CC0 / CC BY clips from uploaders not in training, one answer per energy-gated 1 s window every 0.5 s, recall averaged over the 30 classes) |
| Accuracy, int8 graph on the host | Window agreement with fp32 0.9378; Per-window balanced accuracy 0.5056 against 0.5066 in fp32 |

## Across the NPUs

| NPU | Format | Graph | On-chip SRAM | NPU time, silicon |
|---|---|---|---|---|
| Ethos-U85-256 | int8 | whole graph on the NPU | 840 KB | 12.08 ms |
| Ethos-U55-256 on Cortex-M55-HP | int8 | whole graph on the NPU | 730 KB | 12.85 ms* |
| Ethos-U55-128 on Cortex-M55-HE | int8 | whole graph on the NPU | 730 KB | not measured |

\* Timed by running the program alone on the NPU with the whole program staged in SRAM; a product image that reads the weights from MRAM is not measured.

## Run it

From the repository root:

```bash
# On a DK-E8: the prebuilt image (SEGGER J-Link software, the kit's debug USB port)
python3 -m pip install pylink-square
python3 boards/alif-e8/run.py audio/cp-mobile-asc

# On a laptop: the fp32 model
python3 -m pip install -r catalog/audio/cp-mobile-asc/python/requirements.txt
python3 catalog/audio/cp-mobile-asc/python/demo.py

# Rebuild the image from source (the first build fetches the pinned toolchain)
python3 boards/alif-e8/build.py audio/cp-mobile-asc
```

`boards/alif-e8/README.md` covers inputs; `arm/README.md` covers the C application.

## Limitations

- Closed 30-class head with no reject output: speech and music still get a class name. Add a rejection stage.
- Accuracy on unseen uploaders is modest; wind and squeak are the weakest classes.
- The firmware scores single 1 s windows; the clip figures need a window average it does not run.
- Int8 and fp32 disagree on about one window in sixteen; balanced accuracy barely moves (performance.yaml).
- The 256-band mel front end follows the paper and costs more spectrogram compute than a 128-band one.

## Source and licence

This model was developed by Analog Devices, Inc. and is licensed under the MIT License.

Licence: MIT, <https://opensource.org/licenses/MIT>.

Upstream: <https://github.com/fschmid56/cpjku_dcase23>; paper: Schmid, Koutini and Widmer, CP-JKU Submissions to DCASE 2023, DCASE 2023 Workshop.

Weights: Trained on 30 everyday sound classes from CC0 and CC BY clips of FSD50K and FSDKaggle2018, split by Freesound uploader.

Reference: Schmid, Koutini and Widmer, CP-JKU Submissions to DCASE 2023, DCASE 2023 Workshop.

Reference: Fonseca et al., FSD50K, an Open Dataset of Human-Labeled Sound Events, IEEE/ACM TASLP 2022 (CC0 and CC BY clips only).

Reference: Fonseca et al., General-purpose Tagging of Freesound Audio with AudioSet Labels (FSDKaggle2018), DCASE 2018 (CC0 and CC BY clips only).

Reference: Ko et al., A study on data augmentation of reverberant speech for robust speech recognition, ICASSP 2017 (simulated room responses, Apache 2.0).

Reference: Panayotov et al., LibriSpeech, an ASR corpus based on public domain audio books, ICASSP 2015 (CC BY 4.0; one bundled sample and the out-of-taxonomy control in evaluation).

Related: [audio/esc-cnn-micro](../../audio/esc-cnn-micro/), [audio/yamnet](../../audio/yamnet/).

Every program, size and measurement: `artifacts.yaml` and `performance.yaml`.
