<!-- Generated from metadata.yaml, artifacts.yaml and performance.yaml. Do not edit. -->

# RepViT-M0.9

**ImageNet-1K image classification with a reparameterized mobile CNN.** RepViT-M0.9, a CNN with ViT-style token and channel mixers, its training branches fused into plain convolutions.

**Intended use:** General image classification of a photograph into 1,000 object categories, with a plain-convolution network.

**On the chip:** The whole fused graph runs on the Ethos-U85 in one partition from on-chip SRAM; the Cortex-M55 only converts input and output.

> **Licence: LicenseRef-ADI-APL2-NCRE (research).** Non-commercial research and educational use only.

## On the Alif Ensemble E8

| | |
|---|---|
| Runs on | Ethos-U85-256 at 400 MHz, whole graph on the NPU. The Cortex-M55 resizes, crops and normalizes the image, then takes the softmax and the top 5 classes. |
| Board image | `arm/prebuilt/repvit-m0.9_alif-e8.elf` with `repvit-m0.9_ethosu85.pte` (int8); needs all 8 MiB of SRAM, SRAM1 powered. Int8; top-1 differs from fp32 on many photos, mostly where fp32 is unsure. |
| Latency | 13.40 ms per model call on silicon, 75 calls per second; the Cortex-M55 work around the call is not included |
| NPU time | 10.26 ms on silicon |
| Memory | 7,177 KB of on-chip SRAM, weights included |
| Size | program 5.14 MiB, checkpoint 21.4 MiB, 5.07 M parameters, 816 M MACs per call |
| Accuracy, fp32 | Top-1 family match 0.7641 (551 single-subject COCO val2017 photos scored over 26 coarse families, not ImageNet top-1) |
| Accuracy, int8 graph on the host | Top-1 agreement with fp32 0.6564, degraded |

## Across the NPUs

| NPU | Format | Graph | On-chip SRAM | NPU time, silicon | Note |
|---|---|---|---|---|---|
| Ethos-U85-256 | int8 | whole graph on the NPU | 7,177 KB | 10.26 ms | Int8; top-1 differs from fp32 on many photos, mostly where fp32 is unsure. |
| Ethos-U55-256 on Cortex-M55-HP | int8 | whole graph on the NPU | 1,329 KB | not measured | Same int8 recipe as the Ethos-U85 program, which misses fp32. |
| Ethos-U55-128 on Cortex-M55-HE | int8 | whole graph on the NPU | 1,329 KB | not measured | Same int8 recipe as the Ethos-U85 program, which misses fp32. |

## Run it

From the repository root:

```bash
# On a DK-E8: the prebuilt image (SEGGER J-Link software, the kit's debug USB port)
python3 -m pip install pylink-square Pillow
python3 boards/alif-e8/run.py vision/repvit-m0.9

# On a laptop: the fp32 model
python3 -m pip install -r catalog/vision/repvit-m0.9/python/requirements.txt
python3 catalog/vision/repvit-m0.9/python/demo.py

# Rebuild the image from source (the first build fetches the pinned toolchain)
python3 boards/alif-e8/build.py vision/repvit-m0.9
```

`boards/alif-e8/README.md` covers inputs; `arm/README.md` covers the C application.

## Limitations

- Int8 changes top-1 on many photos, mostly unsure ones; quantize the fused deploy graph, not the training one.
- Accuracy here is family-level on COCO photos; ImageNet top-1 is timm's own figure.
- Needs timm's exact front end (ImageNet mean and std, bicubic resize, centre crop).
- 1000 ImageNet classes and no reject option; other domains need fine-tuning.

## Source and licence

Licence: LicenseRef-ADI-APL2-NCRE, the Apache License, Version 2.0 with one added term; the text is in [LICENSE](LICENSE). Non-commercial research and educational use only. Base licence: <https://www.apache.org/licenses/LICENSE-2.0>.

Upstream: <https://github.com/THU-MIG/RepViT>; paper: <https://arxiv.org/abs/2307.09283>.

Weights: The timm repvit_m0_9.dist_300e_in1k checkpoint, fused to its deploy graph, otherwise unmodified.

Related: [vision/edgenext-xx-small](../../vision/edgenext-xx-small/).

Every program, size and measurement: `artifacts.yaml` and `performance.yaml`.
