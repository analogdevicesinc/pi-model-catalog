<!-- Generated from metadata.yaml, artifacts.yaml and performance.yaml. Do not edit. -->

# MobileNetV4-Conv-S

**ImageNet-1K image classification with MobileNetV4-Conv-S.** The small conv-only MobileNetV4, built from universal inverted bottleneck blocks; timm's ImageNet-1K checkpoint at 224x224.

**Intended use:** General image classification of a photograph into 1,000 object categories on a low-power device.

**On the chip:** The whole graph runs on the Ethos-U85 in one partition, from on-chip SRAM; the Cortex-M55 only converts the input and output.

> **Licence: LicenseRef-ADI-APL2-NCRE (research).** Non-commercial research and educational use only.

## On the Alif Ensemble E8

| | |
|---|---|
| Runs on | Ethos-U85-256 at 400 MHz, whole graph on the NPU. The Cortex-M55 resizes, crops and normalizes the image, then takes the softmax and the top 3 classes. |
| Board image | `arm/prebuilt/mobilenetv4-conv-s_alif-e8.elf` with `mobilenetv4-conv-s_ethosu85.pte` (int8); needs all 8 MiB of SRAM, SRAM1 powered. Int8; top-1 differs from fp32 on many low-confidence photos. |
| Latency | 6.407 ms per model call on silicon, 156 calls per second; the Cortex-M55 work around the call is not included |
| NPU time | 3.310 ms on silicon |
| Memory | 5,779 KB of on-chip SRAM, weights included |
| Size | program 3.78 MiB, checkpoint 14.6 MiB, 3.77 M parameters, 186 M MACs per call |
| Accuracy, fp32 | Top-1 family match 0.7 (the 10 bundled photographs, not ImageNet; top-1 names the subject's class family) |
| Accuracy, int8 graph on the host | Top-1 agreement with fp32 0.7451, degraded |

## Across the NPUs

| NPU | Format | Graph | On-chip SRAM | NPU time, silicon | Note |
|---|---|---|---|---|---|
| Ethos-U85-256 | int8 | whole graph on the NPU | 5,779 KB | 3.310 ms | Int8; top-1 differs from fp32 on many low-confidence photos. |
| Ethos-U55-256 on Cortex-M55-HP | int8 | whole graph on the NPU | 1,285 KB | not measured | Int8; top-1 differs from fp32 on many low-confidence photos. |
| Ethos-U55-128 on Cortex-M55-HE | int8 | whole graph on the NPU | 1,285 KB | not measured | Int8; top-1 differs from fp32 on many low-confidence photos. |

## Run it

From the repository root:

```bash
# On a DK-E8: the prebuilt image (SEGGER J-Link software, the kit's debug USB port)
python3 -m pip install pylink-square Pillow
python3 boards/alif-e8/run.py vision/mobilenetv4-conv-s

# On a laptop: the fp32 model
python3 -m pip install -r catalog/vision/mobilenetv4-conv-s/python/requirements.txt
python3 catalog/vision/mobilenetv4-conv-s/python/demo.py

# Rebuild the image from source (the first build fetches the pinned toolchain)
python3 boards/alif-e8/build.py vision/mobilenetv4-conv-s
```

`boards/alif-e8/README.md` covers inputs; `arm/README.md` covers the C application.

## Limitations

- Int8 changes the top-1 class on many low-confidence photos; confident answers mostly hold.
- Int8 ranges come from 200 people-free everyday photos; inputs far outside them can clip.
- ImageNet top-1 is timm's figure; this catalog's own accuracy check is 10 bundled photos.
- Needs the ImageNet front end and normalization; 1000 classes, other domains need fine-tuning.

## Source and licence

Licence: LicenseRef-ADI-APL2-NCRE, the Apache License, Version 2.0 with one added term; the text is in [LICENSE](LICENSE). Non-commercial research and educational use only. Base licence: <https://www.apache.org/licenses/LICENSE-2.0>.

Upstream: <https://github.com/tensorflow/models/tree/master/official/vision/modeling/backbones>; paper: <https://arxiv.org/abs/2404.10518>.

Weights: The timm mobilenetv4_conv_small.e2400_r224_in1k ImageNet-1K checkpoint, unmodified.

Every program, size and measurement: `artifacts.yaml` and `performance.yaml`.
