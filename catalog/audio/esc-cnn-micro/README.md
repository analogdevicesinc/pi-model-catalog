<!-- Generated from metadata.yaml, artifacts.yaml and performance.yaml. Do not edit. -->

# ESC-CNN-Micro

**30-class environmental sound classification for microcontrollers.** A small depthwise-separable CNN classifies 1 s of audio from a 30-band log-mel spectrogram into 30 everyday sound classes.

**Intended use:** Classifying everyday sounds from one second of audio on a microcontroller-class device.

**On the chip:** The whole classifier runs on all three NPUs, including the Ethos-U55-128 on the low-power Cortex-M55-HE.

## On the Alif Ensemble E8

| | |
|---|---|
| Runs on | Ethos-U85-256 at 400 MHz, whole graph on the NPU. The Cortex-M55 computes the 30-band log-mel spectrogram, then takes the softmax and the top class. |
| Board image | `arm/prebuilt/esc-cnn-micro_alif-e8.elf` with `esc-cnn-micro_ethosu85.pte` (int8) |
| Latency | 0.175 ms per model call on silicon, 5,714 calls per second; the Cortex-M55 work around the call is not included |
| NPU time | 0.090 ms on silicon |
| Memory | 127 KB of on-chip SRAM, weights included |
| Size | program 52 KB, checkpoint 156 KB, 32 K parameters, 2.15 M MACs per call |
| Accuracy, fp32 | Per-window balanced accuracy 0.449 (FSD50K eval-split CC0 / CC BY clips from Freesound uploaders not in training or validation, single-hit in one of the 30 classes, energy-gated 1 s windows at a 0.5 s stride; one answer per window) |
| Accuracy, int8 graph on the host | Top-1 agreement with fp32 0.9522; Per-window balanced accuracy 0.447 against 0.449 in fp32 |

## Across the NPUs

| NPU | Format | Graph | On-chip SRAM | NPU time, silicon |
|---|---|---|---|---|
| Ethos-U85-256 | int8 | whole graph on the NPU | 127 KB | 0.090 ms |
| Ethos-U55-256 on Cortex-M55-HP | int8 | whole graph on the NPU | 81 KB | 0.134 ms* |
| Ethos-U55-128 on Cortex-M55-HE | int8 | whole graph on the NPU | 81 KB | not measured |

\* Timed by running the program alone on the NPU with the whole program staged in SRAM; a product image that reads the weights from MRAM is not measured.

## Run it

From the repository root:

```bash
# On a DK-E8: the prebuilt image (SEGGER J-Link software, the kit's debug USB port)
python3 -m pip install pylink-square
python3 boards/alif-e8/run.py audio/esc-cnn-micro

# On a laptop: the fp32 model
python3 -m pip install -r catalog/audio/esc-cnn-micro/python/requirements.txt
python3 catalog/audio/esc-cnn-micro/python/demo.py

# Rebuild the image from source (the first build fetches the pinned toolchain)
python3 boards/alif-e8/build.py audio/esc-cnn-micro
```

`boards/alif-e8/README.md` covers inputs; `arm/README.md` covers the C application.

## Limitations

- Closed set: a steady tone can read as siren and silence as clock_tick; gate on input energy.
- No reject or speech class: most speech and much other sound still puts 0.3 or more on some class.
- Accuracy on unseen uploaders is modest; squeak, wind and crackling_fire are the weakest classes.
- No input normalisation, so loudness is part of the feature; match the deployed microphone gain.
- Int8 and fp32 disagree on about one window in twenty; balanced accuracy barely moves (performance.yaml).

## Source and licence

This model was developed by Analog Devices, Inc. and is licensed under the MIT License.

Licence: MIT, <https://opensource.org/licenses/MIT>.

Upstream: <https://github.com/jonnor/ESC-CNN-microcontroller>; paper: Nordby, Environmental Sound Classification on Microcontrollers using Convolutional Neural Networks (master's thesis, 2019).

Weights: Trained on 30 everyday sound classes from CC0 and CC BY clips of FSD50K and FSDKaggle2018, split by Freesound uploader.

Reference: Fonseca et al., FSD50K, an Open Dataset of Human-Labeled Sound Events, IEEE/ACM TASLP 2022 (CC0 and CC BY clips only).

Reference: Fonseca et al., General-purpose Tagging of Freesound Audio with AudioSet Labels (FSDKaggle2018), DCASE 2018 (CC0 and CC BY clips only).

Reference: Ko et al., A study on data augmentation of reverberant speech for robust speech recognition, ICASSP 2017 (simulated room responses, Apache 2.0).

Reference: Panayotov et al., LibriSpeech, an ASR corpus based on public domain audio books, ICASSP 2015 (CC BY 4.0; out-of-taxonomy control in evaluation).

Related: [audio/efficientat-mn04](../../audio/efficientat-mn04/).

Every program, size and measurement: `artifacts.yaml` and `performance.yaml`.
