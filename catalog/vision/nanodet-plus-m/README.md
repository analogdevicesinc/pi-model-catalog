<!-- Generated from metadata.yaml, artifacts.yaml and performance.yaml. Do not edit. -->

# NanoDet-Plus-m

**Lightweight 80-class COCO object detection under Apache-2.0.** A ShuffleNetV2 backbone and Ghost-PAN neck feed an anchor-free GFL head that scores 80 COCO classes at four strides.

**Intended use:** Detecting and locating everyday objects in a camera frame on a low-power device.

**On the chip:** The int8 detector runs whole on the Ethos-U85 as one NPU partition; only decode and NMS stay on the Cortex-M55.

> **Licence: LicenseRef-ADI-APL2-NC (research).** Non-commercial use only.

## On the Alif Ensemble E8

| | |
|---|---|
| Runs on | Ethos-U85-256 at 400 MHz, whole graph on the NPU. The Cortex-M55 swaps the frame to BGR and normalizes it, then decodes GFL boxes and runs per-class NMS. |
| Board image | `arm/prebuilt/nanodet-plus-m_alif-e8.elf` with `nanodet-plus-m_ethosu85.pte` (int8); needs all 8 MiB of SRAM, SRAM1 powered |
| Latency | 54.96 ms per model call on silicon, 18 calls per second; the Cortex-M55 work around the call is not included |
| NPU time | 44.58 ms on silicon |
| Memory | 7,001 KB of on-chip SRAM, weights included |
| Size | program 3.03 MiB, checkpoint 4.57 MiB, 1.19 M parameters, 451 M MACs per call |
| Accuracy, fp32 | mAP50-95 0.4095 (COCO val2017 licence-clean subset (CC BY 2.0), never trained on) |
| Accuracy, int8 on the Corstone simulator | mAP50-95 0.3942 against 0.4095 in fp32 |

## Across the NPUs

| NPU | Format | Graph | On-chip SRAM | NPU time, silicon | Note |
|---|---|---|---|---|---|
| Ethos-U85-256 | int8 | whole graph on the NPU | 7,001 KB | 44.58 ms |   |
| Ethos-U55-256 on Cortex-M55-HP | int8 | 16 NPU partitions; the Cortex-M55 runs `aten::permute_copy`, `aten::upsample_bilinear2d`, `dim_order_ops::_clone_dim_order`, plus the quantize, dequantize and layout operators between the partitions | 4,325 KB | not measured | 16 NPU partitions; bilinear upsamples and permutes run on the Cortex-M55. |

## Run it

From the repository root:

```bash
# On a DK-E8: the prebuilt image (SEGGER J-Link software, the kit's debug USB port)
python3 -m pip install pylink-square Pillow
python3 boards/alif-e8/run.py vision/nanodet-plus-m

# On a laptop: the fp32 model
python3 -m pip install -r catalog/vision/nanodet-plus-m/python/requirements.txt
python3 catalog/vision/nanodet-plus-m/python/demo.py

# Rebuild the image from source (the first build fetches the pinned toolchain)
python3 boards/alif-e8/build.py vision/nanodet-plus-m
```

`boards/alif-e8/README.md` covers inputs; `arm/README.md` covers the C application.

## Limitations

- Scored on COCO photos without people, cars, motorbikes, buses or trucks; not comparable with full COCO.
- COCO-80 classes, general-purpose weights (retrain for a custom set); expects BGR, so check the camera's order.
- Often misses small objects; one 0.6 NMS IoU for all classes; the demo threshold favours precision.
- In cluttered scenes the int8 program drops or shifts boxes near the score threshold that the fp32 demo keeps.
- On the Ethos-U55-256 the graph splits into 16 NPU partitions with upsamples on the Cortex-M55.

## Source and licence

Licence: LicenseRef-ADI-APL2-NC, the Apache License, Version 2.0 with one added term; the text is in [LICENSE](LICENSE). Non-commercial use only. Base licence: <https://www.apache.org/licenses/LICENSE-2.0>.

Upstream: <https://github.com/RangiLyu/nanodet>; paper: <https://arxiv.org/abs/2006.04388>.

Weights: Upstream NanoDet-Plus-m 320 COCO release, re-saved with initializers dropped from graph inputs; weights unchanged.

Reference: RangiLyu, NanoDet-Plus, https://github.com/RangiLyu/nanodet, 2021.

Reference: Li et al., Generalized Focal Loss, NeurIPS 2020.

Reference: Lin et al., Microsoft COCO, ECCV 2014; annotations CC BY 4.0; accuracy is scored on val2017 images licensed CC BY 2.0.

Reference: Kuznetsova et al., The Open Images Dataset V4, IJCV 2020; calibration photographs CC BY 2.0, credited in NOTICE.

Related: [vision/yolov8n](../../vision/yolov8n/).

Every program, size and measurement: `artifacts.yaml` and `performance.yaml`.
