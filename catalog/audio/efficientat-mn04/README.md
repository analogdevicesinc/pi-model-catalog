<!-- Generated from metadata.yaml, artifacts.yaml and performance.yaml. Do not edit. -->

# EfficientAT MN04

**General audio tagging over the 527 AudioSet classes.** A width-0.4 MobileNetV3, distilled from a PaSST transformer, scores a 128-band log-mel spectrogram against every AudioSet class.

**Intended use:** Tagging the sounds present in an audio clip across a broad set of everyday sound classes.

**On the chip:** The whole tagger, squeeze-and-excitation gates included, runs on the NPU, on the Ethos-U85 and on both Ethos-U55s.

## On the Alif Ensemble E8

| | |
|---|---|
| Runs on | Ethos-U85-256 at 400 MHz, whole graph on the NPU. The Cortex-M55 computes the log-mel spectrogram before the NPU call, then the sigmoid and the top five tags. |
| Board image | `arm/prebuilt/efficientat-mn04_alif-e8.elf` with `efficientat-mn04_ethosu85.pte` (int8); needs all 8 MiB of SRAM, SRAM1 powered |
| Latency | 2.027 ms per model call on silicon, 0.10% of the 2,000 ms hop; the Cortex-M55 work around the call is not included |
| NPU time | 1.451 ms on silicon |
| Memory | 1,575 KB of on-chip SRAM, weights included |
| Size | program 1.12 MiB, checkpoint 3.88 MiB, 984 K parameters, 23.4 M MACs per call |
| Accuracy, fp32 | mAP 0.2793 (FSD50K evaluation set, CC0 and CC BY clips, 176 classes) |
| Accuracy, int8 graph on the host | mAP 0.2694 |

## Across the NPUs

| NPU | Format | Graph | On-chip SRAM | NPU time, silicon |
|---|---|---|---|---|
| Ethos-U85-256 | int8 | whole graph on the NPU | 1,575 KB | 1.451 ms |
| Ethos-U55-256 on Cortex-M55-HP | int8 | whole graph on the NPU | 427 KB | 2.585 ms* |
| Ethos-U55-128 on Cortex-M55-HE | int8 | whole graph on the NPU | 427 KB | not measured |

\* Timed by running the program alone on the NPU with the whole program staged in SRAM; a product image that reads the weights from MRAM is not measured.

## Run it

From the repository root:

```bash
# On a DK-E8: the prebuilt image (SEGGER J-Link software, the kit's debug USB port)
python3 -m pip install pylink-square
python3 boards/alif-e8/run.py audio/efficientat-mn04

# On a laptop: the fp32 model
python3 -m pip install -r catalog/audio/efficientat-mn04/python/requirements.txt
python3 catalog/audio/efficientat-mn04/python/demo.py

# Rebuild the image from source (the first build fetches the pinned toolchain)
python3 boards/alif-e8/build.py audio/efficientat-mn04
```

`boards/alif-e8/README.md` covers inputs; `arm/README.md` covers the C application.

## Limitations

- Coverage of the 527 classes is uneven; several common sounds rarely rank first. Test the classes you need.
- Overlapping classes split one event, and the int8 programs often swap near-tied top tags; read the top few.
- AudioSet mAP is the authors' figure; ours covers 176 FSD50K classes and leaves out speech.
- Int8 fidelity is measured on the host PT2E graph, not on the NPU's own integer arithmetic.
- Runs at 32 kHz internally, doubling the spectrogram cost against 16 kHz audio models.

## Source and licence

Licence: MIT, <https://opensource.org/licenses/MIT>.

Upstream: <https://github.com/fschmid56/EfficientAT>; paper: <https://arxiv.org/abs/2306.09551>.

Weights: The upstream MIT-licensed AudioSet checkpoint mn04_as_mAP_432.pt, unmodified.

Reference: Schmid, Koutini and Widmer, Efficient Large-Scale Audio Tagging via Transformer-to-CNN Knowledge Distillation, ICASSP 2023.

Reference: Fonseca, Favory, Pons, Font and Serra, FSD50K: An Open Dataset of Human-Labeled Sound Events, IEEE/ACM TASLP 2022 (https://zenodo.org/records/4060432). Clips used here are CC0 1.0 or CC BY 3.0 per clip.

Reference: Fonseca et al., General-purpose Tagging of Freesound Audio with AudioSet Labels (FSDKaggle2018), DCASE 2018 (https://zenodo.org/records/2552860). The two recorded event samples are CC0 1.0 Freesound clips from it.

Reference: Panayotov, Chen, Povey and Khudanpur, LibriSpeech: an ASR corpus based on public domain audio books, ICASSP 2015 (https://www.openslr.org/12), CC BY 4.0.

Related: [audio/yamnet](../../audio/yamnet/), [audio/efficientsed](../../audio/efficientsed/).

Every program, size and measurement: `artifacts.yaml` and `performance.yaml`.
