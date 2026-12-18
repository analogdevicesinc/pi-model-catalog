# Model catalog

37 production-shaped edge-AI models across 5 domains. Every model ships the same contract: a committed-weights laptop demo (`python/demo.py`, runs offline in seconds), deployable firmware sources (`arm/`), a machine-readable model card in three files (the hand-written `metadata.yaml`, and `artifacts.yaml` and `performance.yaml`, generated from the shipped files and the measurement records), sample inputs with provenance, and performance figures that each say where they were measured.

**Quickstart**: the demos need Python 3.10 to 3.13 (tested on 3.12). Weights, programs and sample inputs are stored with Git LFS, so run `git lfs install` before you clone (or `git lfs pull` in a clone made without it). Each model's `requirements.txt` bounds its packages to the tested versions. To run several models from one environment, pass all their files to a single `pip install` (`pip install -r <a>/requirements.txt -r <b>/requirements.txt`) so pip picks versions that suit all of them; installing one model after another can replace a version an earlier model needs. Most demos share a PyTorch install, so the first install is the big one. Create the environment with a supported interpreter; `python3.12` below, or whichever of 3.10 to 3.13 you have:

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r catalog/<domain>/<model>/python/requirements.txt
cd catalog/<domain>/<model>/python && python3 demo.py
```

**Layout**: models are under `audio/`, `vision/`, `sensor/`, `robotics/` and `language/`. `boards/`, beside `catalog/` at the repository root, supports development kits: `boards/alif-e8/` runs a model's prebuilt firmware on an Alif DK-E8 with one command and builds it from source; the **DK-E8** column marks the models that ship one (`full SRAM` where the image needs all 8 MiB of on-chip SRAM powered). Those prebuilt images (`arm/prebuilt/*_alif-e8.elf`) contain Alif Ensemble device-pack code under the Alif Semiconductor Software License Agreement, which permits use only on Alif Semiconductor devices: `boards/alif-e8/LICENSE-ALIF-SLA.txt` holds it and `boards/alif-e8/NOTICE` lists every component of the images.

**License**: files inside a model's folder are under that folder's own `LICENSE`, which also states any terms on its weights; everything else in the catalog is under the Apache License 2.0 (`LICENSE`). The License column adds what limits the weights beyond that licence. `weights non-commercial` or `weights share-alike`: a corpus behind the weights adds that term to a permissive code licence. `weights unlicensed`: a corpus the weights were fitted on publishes no licence, so nothing grants commercial use of the weights. `(copyleft)`: the licence is GPL, AGPL or CC BY-SA, so commercial use is allowed under its share-alike obligations, which reach anything you build and distribute from the model. `(research)`: no commercial use, because the licence is non-commercial or grants nothing, or the weights come from research-only training data. A licence with nothing added carries no further term.

**int8 vs fp32** is a measured verdict, not a declaration. Every model here targets int8, so the target field cannot separate a model that survives quantization from one that does not. The column carries a measurement where one exists and `—` where none does, so an unmeasured model never reads as a pass. `ok` means int8 tracks fp32 on the recorded metric, `degraded` means it is measurably worse and the model's own README states by how much, `not usable` means int8 does not reproduce the model, and `eval too small` means the held-out set cannot support a verdict either way. The column is the verdict on the program the DK-E8 build uses: its row with a `verdict` in `performance.yaml` `accuracy`, which also carries the metric, the data and the eval size. Other programs of the same model (an Ethos-U55 build, another input size) carry their own verdicts on the model's page and can differ. The verdicts are measured against fp32 on the host or the simulator, not on silicon.

**Status**: `built` means everything listed above ships for the model; `wip` means the model runs but is still under development, so its files and figures may change.

**Fields**: [`FIELDS.md`](FIELDS.md) explains the fields of `metadata.yaml`, `artifacts.yaml` and `performance.yaml`, their units, the on-chip fit rule and how each latency row was measured.

**Processor targets** are the ids in the table below; model cards reference these ids and never restate silicon facts. In `artifacts.yaml` each program names the NPU it was compiled for (`programs[].npu`) and its fit on the parts of a group; in `performance.yaml` each latency row names the device it was measured on (`latency[].device`: a part, or the simulator).

| Hardware key | Parts | Cortex-M55 | NPUs | SRAM | MRAM | Status |
|---|---|---|---|---|---|---|
| `alif-ensemble-gen2` | Alif Ensemble E4 / E6 / E8 (`alif-e4`, `alif-e6`, `alif-e8`) | M55-HP @400 MHz, M55-HE @160 MHz | Ethos-U85-256 (shared); Ethos-U55-256 (on the M55-HP); Ethos-U55-128 (on the M55-HE) | 9984 KB total, 8192 KB NPU window | 5.5 MB | available |

The Alif Ensemble E4 / E6 / E8 parts (`alif-e4`, `alif-e6` and `alif-e8`) share every Cortex-M55, Ethos NPU and memory figure above, so a fit verdict, an Ethos program or a latency stated for `alif-ensemble-gen2` holds on each of them. They differ in Cortex-A32 application cores (which catalog models do not use) and temperature grade. Silicon measurements are taken on the DK-E8 development kit. `hardware.alif-ensemble-gen2.fits` is judged against the 8192 KB NPU window, not the SRAM total, which includes the core-private TCMs.

| Part | Id | Cortex-A32 | Temperature grade | Recommended for new designs | Orderable parts |
|---|---|---|---|---|---|
| Alif Ensemble E4 | `alif-e4` | none | extended | yes | AE402FA0E5597BE0, AE402FA0D5597BE0, AE402FA0E5597LE0 |
| Alif Ensemble E6 | `alif-e6` | 1x Cortex-A32 @800 MHz | standard | yes | AE612FA0E5597BS0, AE612FA0E5597LS0 |
| Alif Ensemble E8 | `alif-e8` | 2x Cortex-A32 @800 MHz | standard | yes | AE822FA0E5597BS0, AE822FA0E5597LS0 |

Catalog entries carry no build, fit verdict or figure for other Alif parts. Figures are for the largest orderable configuration of each part.

| Part | Id | Cortex-M55 | NPUs | SRAM | MRAM | Recommended for new designs |
|---|---|---|---|---|---|---|
| Alif Balletto B1 | `alif-b1` | M55-HE @160 MHz | Ethos-U55-128 (on the M55-HE) | 2048 KB, all TCM | 1.8 MB | yes |
| Alif Ensemble E1C | `alif-e1c` | M55-HE @160 MHz | Ethos-U55-128 (on the M55-HE) | 2048 KB, all TCM | 1.9 MB | no |
| Alif Ensemble E1 | `alif-e1` | M55-HE @160 MHz | Ethos-U55-128 (on the M55-HE) | 4608 KB total, 4096 KB bulk | 1.5 MB | no |
| Alif Ensemble E3 | `alif-e3` | M55-HP @400 MHz, M55-HE @160 MHz | Ethos-U55-256 (on the M55-HP); Ethos-U55-128 (on the M55-HE) | 13824 KB total, 6656 KB bulk | 5.5 MB | no |
| Alif Ensemble E5 | `alif-e5` | M55-HP @400 MHz, M55-HE @160 MHz | Ethos-U55-256 (on the M55-HP); Ethos-U55-128 (on the M55-HE) | 13824 KB total, 6656 KB bulk | 5.5 MB | no |
| Alif Ensemble E7 | `alif-e7` | M55-HP @400 MHz, M55-HE @160 MHz | Ethos-U55-256 (on the M55-HP); Ethos-U55-128 (on the M55-HE) | 13824 KB total, 6656 KB bulk | 5.5 MB | no |

<!-- GENERATED. Do not edit by hand. -->

## Audio (17)

| Model | Task | Params | License | int8 vs fp32 | DK-E8 | Status |
|---|---|---|---|---|---|---|
| [CP-Mobile ASC](audio/cp-mobile-asc/) | classification | 55 K | MIT | ok | yes, full SRAM | built |
| [DeepANC](audio/deepanc/) | active-noise-control | 93 K | MIT | ok | yes | built |
| [DeepFilterNet3](audio/deepfilternet3/) | speech-enhancement | 2.1 M | MIT | ok | yes, full SRAM | built |
| [DS-CNN Large](audio/ds-cnn-l/) | keyword-spotting | 414 K | Apache-2.0 | ok | yes | built |
| [DS-CNN Small](audio/ds-cnn-s/) | keyword-spotting | 23 K | Apache-2.0 | ok | yes | built |
| [EfficientAT MN04](audio/efficientat-mn04/) | classification | 984 K | MIT | ok | yes, full SRAM | built |
| [EfficientSED fmn04+TF](audio/efficientsed/) | sound-event-detection | 865 K | MIT | ok | yes, full SRAM | built |
| [ESC-CNN-Micro](audio/esc-cnn-micro/) | classification | 32 K | MIT | ok | yes | built |
| [FastEnhancer-S](audio/fastenhancer/) | speech-enhancement | 194 K | MIT | ok | yes | built |
| [GTCRN](audio/gtcrn/) | speech-enhancement | 48 K | MIT | ok | yes | built |
| [MatchboxNet-3x2x64](audio/matchboxnet/) | keyword-spotting | 80 K | Apache-2.0 | ok | yes | built |
| [NSNet2](audio/nsnet2/) | speech-enhancement | 1.9 M | MIT | ok | yes, full SRAM | built |
| [Pitch-CNN](audio/pitch-cnn/) | pitch-estimation | 487 K | MIT | ok | yes | built |
| [RNNoise](audio/rnnoise/) | speech-enhancement | 2.9 M | LicenseRef-ADI-BSD3-SA4 (copyleft) | ok | yes, full SRAM | built |
| [Speech-Intent-Micro](audio/speech-intent-micro/) | speech-intent | 14 K | Apache-2.0 | ok | yes | built |
| [Whisper-tiny.en](audio/whisper-tiny-en/) | asr | 37.8 M | MIT | — | yes, full SRAM | built |
| [YAMNet](audio/yamnet/) | classification | 3.7 M | Apache-2.0 | ok | yes, full SRAM | built |

## Vision (14)

| Model | Task | Params | License | int8 vs fp32 | DK-E8 | Status |
|---|---|---|---|---|---|---|
| [EdgeNeXt-XX-Small](vision/edgenext-xx-small/) | classification | 1.3 M | LicenseRef-ADI-MIT-NCRE (research) | **degraded** | yes, full SRAM | built |
| [L2CS-Gaze](vision/l2cs-gaze/) | gaze-estimation | 65 K | MIT | ok | yes | built |
| [MobileNetV4-Conv-S](vision/mobilenetv4-conv-s/) | classification | 3.8 M | LicenseRef-ADI-APL2-NCRE (research) | **degraded** | yes, full SRAM | built |
| [NanoDet-Plus-m](vision/nanodet-plus-m/) | detection | 1.2 M | LicenseRef-ADI-APL2-NC (research) | ok | yes, full SRAM | built |
| [RepViT-M0.9](vision/repvit-m0.9/) | classification | 5.1 M | LicenseRef-ADI-APL2-NCRE (research) | **degraded** | yes, full SRAM | built |
| [SqueezeNet 1.1](vision/squeezenet-1.1/) | classification | 1.2 M | LicenseRef-ADI-BSD3-NCRE (research) | ok | yes, full SRAM | built |
| [XLSR](vision/xlsr/) | super-resolution | 28 K | LicenseRef-ADI-BSD3-ARO (research) | ok | yes, full SRAM | built |
| [YOLOv10n](vision/yolov10n/) | detection | 2.8 M | AGPL-3.0-only (copyleft) | ok | yes, full SRAM | built |
| [YOLOv11n](vision/yolov11n/) | detection | 2.6 M | AGPL-3.0-only (copyleft) | ok | yes, full SRAM | built |
| [YOLOv11n-seg](vision/yolov11n-seg/) | instance-segmentation | 2.9 M | AGPL-3.0-only (copyleft) | — | yes, full SRAM | built |
| [YOLOv26n](vision/yolov26n/) | detection | 2.6 M | AGPL-3.0-only (copyleft) | ok | yes, full SRAM | built |
| [YOLOv5n](vision/yolov5n/) | detection | 2.7 M | AGPL-3.0-only (copyleft) | ok | yes, full SRAM | built |
| [YOLOv8n](vision/yolov8n/) | detection | 3.2 M | AGPL-3.0-only (copyleft) | — | yes, full SRAM | built |
| [YOLOv9t](vision/yolov9t/) | detection | 2.1 M | AGPL-3.0-only (copyleft) | — | yes, full SRAM | built |

## Sensor & time series (2)

| Model | Task | Params | License | int8 vs fp32 | DK-E8 | Status |
|---|---|---|---|---|---|---|
| [PrNet](sensor/prnet/) | gnss-correction | 34 K | Apache-2.0 | — | yes | built |
| [TinierHAR](sensor/tinierhar/) | har | 12 K | MIT | ok | yes | built |

## Robotics & control (3)

| Model | Task | Params | License | int8 vs fp32 | DK-E8 | Status |
|---|---|---|---|---|---|---|
| [Diffusion-Policy](robotics/diffusion-policy/) | policy | 1.1 M | MIT | ok | yes, full SRAM | built |
| [Quadruped RL Policy](robotics/quadruped-rl-policy/) | policy | 12 K | MIT | — | yes | built |
| [VQ-BeT](robotics/vq-bet/) | policy | 603 K | MIT | ok | yes | built |

## Language (1)

| Model | Task | Params | License | int8 vs fp32 | DK-E8 | Status |
|---|---|---|---|---|---|---|
| [TinyStories SLM](language/tiny-slm-e8/) | causal-lm | 28.9 M | LicenseRef-ADI-SHAREALIKE-GENERAL (copyleft) | — | yes, full SRAM | built |
