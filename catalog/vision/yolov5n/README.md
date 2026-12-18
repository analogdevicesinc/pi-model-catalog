<!-- Generated from metadata.yaml, artifacts.yaml and performance.yaml. Do not edit. -->

# YOLOv5n

**80-class COCO object detection, anchor-free YOLOv5 nano.** The Ultralytics anchor-free YOLOv5nu nano detector, unmodified, compiled at six input sizes from 256 to 640.

**Intended use:** Detecting and locating everyday objects in a camera frame, at an input size chosen to trade speed against accuracy.

**On the chip:** The whole CNN detector runs on the Ethos-U85 at every size; the Cortex-M55 only decodes boxes.

> **Licence: AGPL-3.0-only (copyleft).** A product using it must be AGPL-3.0 or hold an Ultralytics licence. The upstream weights are trained on COCO 2017, whose terms are non-commercial; whether those terms reach the weights is not settled.

## On the Alif Ensemble E8

| | |
|---|---|
| Runs on | Ethos-U85-256 at 400 MHz, whole graph on the NPU. The Cortex-M55 runs DFL box decode and NMS on the six head outputs. |
| Board image | `arm/prebuilt/yolov5n_alif-e8.elf` with `yolov5n_320_ethosu85.pte` (int8, 320 input); needs all 8 MiB of SRAM, SRAM1 powered. The calibration clips stride-8 class scores at or near 0.5; confident boxes tie. |
| Latency | 17.72 ms per model call on silicon, 56 calls per second; the Cortex-M55 work around the call is not included |
| NPU time | 12.01 ms on silicon, measured with the whole program staged in SRAM |
| Memory | 2,603 KB of on-chip SRAM, weights and command stream read in place from MRAM |
| Size | program 2.45 MiB, checkpoint 5.31 MiB, 2.65 M parameters, 3.86 G MACs per call at the [1, 3, 640, 640] input |
| Accuracy, fp32 | mAP50-95 0.3694 (COCO val2017, the 857 images licensed CC BY 2.0, Ultralytics validator) |
| Accuracy, int8 graph on the host | mAP50-95 0.2903 against 0.2994 in fp32 on the same COCO val2017, the 857 images licensed CC BY 2.0, at the 320 input, square resize, same decode and NMS in both formats |
| Input sizes | 256, 320, 384, 448, 512, 640 on the Ethos-U85-256; 512 on the Ethos-U55-256 |
| Fastest on silicon | 7.542 ms NPU time at the 256 input on the Ethos-U85-256 |

## Across the NPUs, 512 input

| NPU | Format | Graph | On-chip SRAM | NPU time, silicon | Note |
|---|---|---|---|---|---|
| Ethos-U85-256 | int8 | whole graph on the NPU | 6,652 KB | 30.03 ms* | The calibration clips stride-8 class scores at or near 0.5; confident boxes tie. |
| Ethos-U55-256 on Cortex-M55-HP | int8 | 3 NPU partitions; the Cortex-M55 runs `aten::upsample_nearest2d`, plus the quantize, dequantize and layout operators between the partitions | 3,432 KB | not measured | The calibration clips stride-8 class scores at or near 0.5; confident boxes tie. |

\* Timed by running the program alone on the NPU with the whole program staged in SRAM; a product image that reads the weights from MRAM is not measured.

## Run it

From the repository root:

```bash
# On a DK-E8: the prebuilt image (SEGGER J-Link software, the kit's debug USB port)
python3 -m pip install pylink-square Pillow
python3 boards/alif-e8/run.py vision/yolov5n

# On a laptop: the fp32 model
python3 -m pip install -r catalog/vision/yolov5n/python/requirements.txt
python3 catalog/vision/yolov5n/python/demo.py

# Rebuild the image from source (the first build fetches the pinned toolchain)
python3 boards/alif-e8/build.py vision/yolov5n
```

`boards/alif-e8/README.md` covers inputs; `arm/README.md` covers the C application.

## Limitations

- AGPL-3.0 weights; vision/nanodet-plus-m is the permissive alternative.
- The 640 program does not fit on chip; smaller inputs lose accuracy (see the 320 and 640 rows).
- mAP is an upper bound; upstream picked the checkpoint on COCO val2017.
- NPU programs calibrate on everyday CC BY 2.0 photographs; industrial or unusual views may need recalibration.
- COCO scenes only; aerial and industrial views need fine-tuning.

## Source and licence

Licence: AGPL-3.0-only, <https://github.com/ultralytics/ultralytics/blob/main/LICENSE>.

Upstream: <https://github.com/ultralytics/ultralytics>; paper: <https://docs.ultralytics.com/models/yolov5/>.

Weights: Ultralytics anchor-free YOLOv5nu COCO checkpoint, stored fp16, unmodified.

Related: [vision/yolov8n](../../vision/yolov8n/), [vision/nanodet-plus-m](../../vision/nanodet-plus-m/).

Every program, size and measurement: `artifacts.yaml` and `performance.yaml`.
