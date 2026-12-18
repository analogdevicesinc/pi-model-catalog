<!-- Generated from metadata.yaml, artifacts.yaml and performance.yaml. Do not edit. -->

# XLSR

**Tiny x4 single-image super-resolution.** XLSR, a compact residual CNN with a pixel-shuffle upsampler, in Qualcomm AI Hub's w8a8 build, turns a 128x128 RGB tile into 512x512.

**Intended use:** Upscaling small image tiles by a factor of four, for display or for a later vision stage.

**On the chip:** The whole upscaler runs on the Ethos-U85 from on-chip SRAM, weights included.

> **Licence: LicenseRef-ADI-BSD3-ARO (research).** Academic research use only.

## On the Alif Ensemble E8

| | |
|---|---|
| Runs on | Ethos-U85-256 at 400 MHz, whole graph on the NPU. The Cortex-M55 scales the uint8 tile to [0, 1] and turns the int8 output codes into uint8 pixels. |
| Board image | `arm/prebuilt/xlsr_alif-e8.elf` with `xlsr_ethosu85.pte` (int8); needs all 8 MiB of SRAM, SRAM1 powered |
| Latency | 51.74 ms per model call on silicon, 155.4% of the 33.3 ms hop; the Cortex-M55 work around the call is not included |
| NPU time | 44.39 ms on silicon |
| Memory | 5,729 KB of on-chip SRAM, weights included |
| Size | program 50 KB, checkpoint 137 KB, 27.7 K parameters, 453 M MACs per call |
| Accuracy, int8 checkpoint | PSNR 29.5995 dB (w8a8 ONNX checkpoint, 11 photographs, each against a 512x512 reference built from itself) |
| Accuracy, int8 graph on the host | PSNR, 13 held-out images 30.3755 dB against 30.6178 dB in fp32 |

## Across the NPUs

| NPU | Format | Graph | On-chip SRAM | NPU time, silicon |
|---|---|---|---|---|
| Ethos-U85-256 | int8 | whole graph on the NPU | 5,729 KB | 44.39 ms |
| Ethos-U55-256 on Cortex-M55-HP | int8 | 2 NPU partitions; the Cortex-M55 runs `aten::permute_copy`, plus the quantize, dequantize and layout operators between the partitions | 7,680 KB | 51.54 ms* |

\* Timed by running the program alone on the NPU with the whole program staged in SRAM; a product image that reads the weights from MRAM is not measured.

## Run it

From the repository root:

```bash
# On a DK-E8: the prebuilt image (SEGGER J-Link software, the kit's debug USB port)
python3 -m pip install pylink-square Pillow
python3 boards/alif-e8/run.py vision/xlsr

# On a laptop: the int8 model
python3 -m pip install -r catalog/vision/xlsr/python/requirements.txt
python3 catalog/vision/xlsr/python/demo.py

# Rebuild the image from source (the first build fetches the pinned toolchain)
python3 boards/alif-e8/build.py vision/xlsr
```

`boards/alif-e8/README.md` covers inputs; `arm/README.md` covers the C application.

## Limitations

- Fixed 128x128 input and x4 output; larger frames need tiling into 128x128 patches.
- One tile per call takes longer than a 30 fps frame; budget fewer tiles per frame.
- Small gain over bicubic on photos, a loss on smooth ones; the bundled drawings overstate it.
- PSNR is on a synthetic degradation (area downsample of a bicubic reference), not real sensor output.
- Qualcomm states it trained on DIV2K (research-only); the fp32 reference is the w8a8 graph, quantizers folded.

## Source and licence

Licence: LicenseRef-ADI-BSD3-ARO, the BSD 3-Clause License with one added term; the text is in [LICENSE](LICENSE). Academic research use only. Base licence: <https://opensource.org/licenses/BSD-3-Clause>.

Upstream: <https://huggingface.co/qualcomm/XLSR>; paper: <https://arxiv.org/abs/2105.10288>.

Weights: Qualcomm AI Hub's w8a8 XLSR, activation scales set on 200 Open Images photos. Hash and size are of the release zip.

Every program, size and measurement: `artifacts.yaml` and `performance.yaml`.
