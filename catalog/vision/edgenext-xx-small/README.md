<!-- Generated from metadata.yaml, artifacts.yaml and performance.yaml. Do not edit. -->

# EdgeNeXt-XX-Small

**ImageNet-1K image classification with a small CNN-attention hybrid.** EdgeNeXt mixes convolution stages with transposed channel attention; the timm ImageNet-1K checkpoint, at 224x224.

**Intended use:** General image classification of a photograph into 1,000 object categories.

**On the chip:** The whole CNN-attention graph runs on the Ethos-U85 in one partition, from on-chip SRAM.

> **Licence: LicenseRef-ADI-MIT-NCRE (research).** Non-commercial research and educational use only.

## On the Alif Ensemble E8

| | |
|---|---|
| Runs on | Ethos-U85-256 at 400 MHz, whole graph on the NPU. The Cortex-M55 resizes, crops and normalizes the image, then takes the softmax and the top 3 classes. |
| Board image | `arm/prebuilt/edgenext-xx-small_alif-e8.elf` with `edgenext-xx-small_ethosu85.pte` (int8); needs all 8 MiB of SRAM, SRAM1 powered. Int8; top-1 differs from fp32 on many everyday photos. |
| Latency | 16.77 ms per model call on silicon, 60 calls per second; the Cortex-M55 work around the call is not included |
| NPU time | 14.16 ms on silicon |
| Memory | 2,975 KB of on-chip SRAM, weights included |
| Size | program 1.73 MiB, checkpoint 5.12 MiB, 1.33 M parameters, 197 M MACs per call |
| Accuracy, fp32 | Top-1 family match 0.7 (the 10 bundled photographs, not ImageNet; top-1 names the subject's class family) |
| Accuracy, int8 graph on the host | Top-1 agreement with fp32 0.5941, degraded |

## Run it

From the repository root:

```bash
# On a DK-E8: the prebuilt image (SEGGER J-Link software, the kit's debug USB port)
python3 -m pip install pylink-square Pillow
python3 boards/alif-e8/run.py vision/edgenext-xx-small

# On a laptop: the fp32 model
python3 -m pip install -r catalog/vision/edgenext-xx-small/python/requirements.txt
python3 catalog/vision/edgenext-xx-small/python/demo.py

# Rebuild the image from source (the first build fetches the pinned toolchain)
python3 boards/alif-e8/build.py vision/edgenext-xx-small
```

`boards/alif-e8/README.md` covers inputs; `arm/README.md` covers the C application.

## Limitations

- Int8 changes the top-1 class on many everyday photos; check the program on your task.
- Int8 ranges come from 200 people-free everyday photos; inputs far outside them can clip.
- ImageNet top-1 is timm's figure at 256x256; this catalog's own accuracy check is 10 bundled photos.
- Needs the ImageNet channel normalization; plain 0..1 pixels cost a large share of top-1.
- 1000 ImageNet classes and no reject option; other domains need fine-tuning.

## Source and licence

Licence: LicenseRef-ADI-MIT-NCRE, the MIT License with one added term; the text is in [LICENSE](LICENSE). Non-commercial research and educational use only. Base licence: <https://opensource.org/licenses/MIT>.

Upstream: <https://github.com/mmaaz60/EdgeNeXt>; paper: <https://arxiv.org/abs/2206.10589>.

Weights: The timm edgenext_xx_small.in1k ImageNet-1K checkpoint, unmodified.

Every program, size and measurement: `artifacts.yaml` and `performance.yaml`.
