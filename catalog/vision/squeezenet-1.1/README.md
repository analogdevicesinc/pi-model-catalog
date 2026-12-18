<!-- Generated from metadata.yaml, artifacts.yaml and performance.yaml. Do not edit. -->

# SqueezeNet 1.1

**1000-class ImageNet image classification with a fire-module CNN.** The torchvision SqueezeNet 1.1 checkpoint, unmodified, scores one 224x224 photograph per call with squeeze-and-expand fire modules.

**Intended use:** General image classification of a photograph into 1,000 object categories, with a very small network.

**On the chip:** The whole classifier runs on the Ethos-U85 from on-chip SRAM, and whole on each Ethos-U55 with the same int8 arithmetic.

> **Licence: LicenseRef-ADI-BSD3-NCRE (research).** Non-commercial research and educational use only.

## On the Alif Ensemble E8

| | |
|---|---|
| Runs on | Ethos-U85-256 at 400 MHz, whole graph on the NPU. The Cortex-M55 resizes, crops and normalizes the frame, then runs softmax and a top-3. |
| Board image | `arm/prebuilt/squeezenet-1.1_alif-e8.elf` with `squeezenet-1.1_ethosu85.pte` (int8); needs all 8 MiB of SRAM, SRAM1 powered |
| Latency | 8.391 ms per model call on silicon, 119 calls per second; the Cortex-M55 work around the call is not included |
| NPU time | 5.261 ms on silicon |
| Memory | 3,012 KB of on-chip SRAM, weights included |
| Size | program 1.29 MiB, checkpoint 4.73 MiB, 1.24 M parameters, 349 M MACs per call |
| Accuracy, fp32 | Family top-1 accuracy 0.8 (the 10 bundled photographs in input/, scored by family) |
| Accuracy, int8 graph on the host | Top-1 agreement with fp32, confident photos 0.9855; Top-1 agreement with fp32, all photos 0.861 |

## Across the NPUs

| NPU | Format | Graph | On-chip SRAM | NPU time, silicon |
|---|---|---|---|---|
| Ethos-U85-256 | int8 | whole graph on the NPU | 3,012 KB | 5.261 ms |
| Ethos-U55-256 on Cortex-M55-HP | int8 | whole graph on the NPU | 1,696 KB | 8.154 ms* |
| Ethos-U55-128 on Cortex-M55-HE | int8 | whole graph on the NPU | 1,696 KB | not measured |

\* Timed by running the program alone on the NPU with the whole program staged in SRAM; a product image that reads the weights from MRAM is not measured.

## Run it

From the repository root:

```bash
# On a DK-E8: the prebuilt image (SEGGER J-Link software, the kit's debug USB port)
python3 -m pip install pylink-square Pillow
python3 boards/alif-e8/run.py vision/squeezenet-1.1

# On a laptop: the fp32 model
python3 -m pip install -r catalog/vision/squeezenet-1.1/python/requirements.txt
python3 catalog/vision/squeezenet-1.1/python/demo.py

# Rebuild the image from source (the first build fetches the pinned toolchain)
python3 boards/alif-e8/build.py vision/squeezenet-1.1
```

`boards/alif-e8/README.md` covers inputs; `arm/README.md` covers the C application.

## Limitations

- Accuracy here is family-level on the 10 bundled photos; ImageNet top-1 is torchvision's own figure.
- Int8 is scored as agreement with fp32, not as accuracy on labelled data.
- Composed meals are misread; grilled meat and fries comes out as crayfish, sushi as a compass.
- Natural photographs only; other domains need fine-tuning.

## Source and licence

Licence: LicenseRef-ADI-BSD3-NCRE, the BSD 3-Clause License with one added term; the text is in [LICENSE](LICENSE). Non-commercial research and educational use only. Base licence: <https://opensource.org/licenses/BSD-3-Clause>.

Upstream: <https://github.com/pytorch/vision>; paper: <https://arxiv.org/abs/1602.07360>.

Weights: torchvision 0.26.0 SqueezeNet1_1_Weights.IMAGENET1K_V1, unmodified.

Every program, size and measurement: `artifacts.yaml` and `performance.yaml`.
