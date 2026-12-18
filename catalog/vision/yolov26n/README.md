<!-- Generated from metadata.yaml, artifacts.yaml and performance.yaml. Do not edit. -->

# YOLOv26n

**80-class COCO object detection, NMS-free YOLO26 nano tier.** The Ultralytics YOLO26 nano detector, unmodified, compiled at six input sizes from 256 to 640.

**Intended use:** Detecting and locating everyday objects in a camera frame, at an input size chosen to trade speed against accuracy.

**On the chip:** The CNN detector runs on the Ethos-U85; inside each call the Cortex-M55 quantizes the input and dequantizes the six heads, which takes most of the call.

> **Licence: AGPL-3.0-only (copyleft).** A product using it must be AGPL-3.0 or hold an Ultralytics licence. The upstream weights are trained on COCO 2017, whose terms are non-commercial; whether those terms reach the weights is not settled.

## On the Alif Ensemble E8

| | |
|---|---|
| Runs on | Ethos-U85-256 at 400 MHz, whole graph on the NPU. In each call the Cortex-M55 converts the fp32 input and six heads; it then decodes the boxes and runs class-aware NMS. |
| Board image | `arm/prebuilt/yolov26n_alif-e8.elf` with `yolov26n_256_ethosu85.pte` (int8, 256 input); needs all 8 MiB of SRAM, SRAM1 powered |
| Latency | 12.63 ms per model call on silicon, 79 calls per second; the Cortex-M55 work around the call is not included |
| NPU time | 6.687 ms on silicon, measured with the whole program staged in SRAM |
| Memory | 2,246 KB of on-chip SRAM, weights and command stream read in place from MRAM |
| Size | program 2.29 MiB, checkpoint 5.29 MiB, 2.57 M parameters, 2.74 G MACs per call at the [1, 3, 640, 640] input |
| Accuracy, fp32 | mAP50-95 0.4276 (COCO val2017, the 857 images licensed CC BY 2.0, Ultralytics validator) |
| Accuracy, int8 graph on the host | mAP50-95 0.2854 against 0.2969 in fp32 on the same 857 COCO val2017 images licensed CC BY 2.0 at the 256 input, square resize, same decode and NMS in both formats |
| Input sizes | 256, 320, 384, 448, 512, 640 on the Ethos-U85-256; 448 on the Ethos-U55-256 |
| Fastest on silicon | 6.687 ms NPU time at the 256 input on the Ethos-U85-256 |

## Across the NPUs, 448 input

| NPU | Format | Graph | On-chip SRAM | NPU time, silicon |
|---|---|---|---|---|
| Ethos-U85-256 | int8 | whole graph on the NPU | 6,866 KB | 23.26 ms* |
| Ethos-U55-256 on Cortex-M55-HP | int8 | 7 NPU partitions; the Cortex-M55 runs `aten::upsample_nearest2d`, plus the quantize, dequantize and layout operators between the partitions | 5,841 KB | not measured |

\* Timed by running the program alone on the NPU with the whole program staged in SRAM; a product image that reads the weights from MRAM is not measured.

## Run it

From the repository root:

```bash
# On a DK-E8: the prebuilt image (SEGGER J-Link software, the kit's debug USB port)
python3 -m pip install pylink-square Pillow
python3 boards/alif-e8/run.py vision/yolov26n

# On a laptop: the fp32 model
python3 -m pip install -r catalog/vision/yolov26n/python/requirements.txt
python3 catalog/vision/yolov26n/python/demo.py

# Rebuild the image from source (the first build fetches the pinned toolchain)
python3 boards/alif-e8/build.py vision/yolov26n
```

`boards/alif-e8/README.md` covers inputs; `arm/README.md` covers the C application.

## Limitations

- AGPL-3.0 weights; vision/nanodet-plus-m is the permissive alternative.
- The NPU programs drop the NMS-free head; they decode the one-to-many head with NMS on the Cortex-M55.
- The 512 and 640 programs do not fit on chip; smaller inputs lose accuracy (see the 256 and 640 rows).
- mAP is an upper bound; upstream picked the checkpoint on COCO val2017.
- int8 calibrated on everyday Open Images photographs; industrial or unusual views may need recalibration.

## Source and licence

Licence: AGPL-3.0-only, <https://github.com/ultralytics/ultralytics/blob/main/LICENSE>.

Upstream: <https://github.com/ultralytics/ultralytics>; paper: <https://docs.ultralytics.com/models/yolo26/>.

Weights: Ultralytics YOLO26n COCO checkpoint, stored fp16, unmodified.

Related: [vision/yolov11n](../../vision/yolov11n/), [vision/nanodet-plus-m](../../vision/nanodet-plus-m/).

Every program, size and measurement: `artifacts.yaml` and `performance.yaml`.
