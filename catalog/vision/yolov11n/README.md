<!-- Generated from metadata.yaml, artifacts.yaml and performance.yaml. Do not edit. -->

# YOLOv11n

**80-class COCO object detection.** The Ultralytics YOLO11 nano detector, unmodified, compiled at six input sizes from 256 to 640.

**Intended use:** Detecting and locating everyday objects in a camera frame, at an input size chosen to trade speed against accuracy.

**On the chip:** The whole CNN detector, attention block included, runs on the Ethos-U85 at every size; the Cortex-M55 decodes boxes and runs NMS.

> **Licence: AGPL-3.0-only (copyleft).** A product using it must be AGPL-3.0 or hold an Ultralytics licence. The upstream weights are trained on COCO 2017, whose terms are non-commercial; whether those terms reach the weights is not settled.

## On the Alif Ensemble E8

| | |
|---|---|
| Runs on | Ethos-U85-256 at 400 MHz, whole graph on the NPU. The Cortex-M55 runs DFL box decode and NMS on the six head outputs. |
| Board image | `arm/prebuilt/yolov11n_alif-e8.elf` with `yolov11n_384_ethosu85.pte` (int8, 384 input); needs all 8 MiB of SRAM, SRAM1 powered |
| Latency | 25.21 ms per model call on silicon, 40 calls per second; the Cortex-M55 work around the call is not included |
| NPU time | 16.86 ms on silicon, measured with the whole program staged in SRAM |
| Memory | 3,743 KB of on-chip SRAM, weights and command stream read in place from MRAM |
| Size | program 2.43 MiB, checkpoint 5.35 MiB, 2.62 M parameters, 3.27 G MACs per call at the [1, 3, 640, 640] input |
| Accuracy, fp32 | mAP50-95 0.3885 (COCO val2017, all 5,000 images, Ultralytics validator) |
| Accuracy, int8 program | not measured for this program |
| Input sizes | 256, 320, 384, 448, 512, 640 on the Ethos-U85-256; 512 on the Ethos-U55-256 |
| Fastest on silicon | 7.189 ms NPU time at the 256 input on the Ethos-U85-256 |

## Across the NPUs, 512 input

| NPU | Format | Graph | On-chip SRAM | NPU time, silicon |
|---|---|---|---|---|
| Ethos-U85-256 | int8 | whole graph on the NPU | 6,650 KB | 30.52 ms* |
| Ethos-U55-256 on Cortex-M55-HP | int8 | 5 NPU partitions; the Cortex-M55 runs `aten::upsample_nearest2d`, plus the quantize, dequantize and layout operators between the partitions | 7,874 KB | not measured |

\* Timed by running the program alone on the NPU with the whole program staged in SRAM; a product image that reads the weights from MRAM is not measured.

## Run it

From the repository root:

```bash
# On a DK-E8: the prebuilt image (SEGGER J-Link software, the kit's debug USB port)
python3 -m pip install pylink-square Pillow
python3 boards/alif-e8/run.py vision/yolov11n

# On a laptop: the fp32 model
python3 -m pip install -r catalog/vision/yolov11n/python/requirements.txt
python3 catalog/vision/yolov11n/python/demo.py

# Rebuild the image from source (the first build fetches the pinned toolchain)
python3 boards/alif-e8/build.py vision/yolov11n
```

`boards/alif-e8/README.md` covers inputs; `arm/README.md` covers the C application.

## Limitations

- AGPL-3.0 weights; vision/nanodet-plus-m is the permissive alternative.
- mAP is an upper bound; upstream picked the checkpoint on COCO val2017.
- The 640 program does not fit on chip; smaller sizes lose accuracy, unmeasured.
- int8 calibrated on everyday Open Images photographs; industrial or unusual views may need recalibration.
- No TFLite path; Ultralytics' whole-graph int8 export loses the fp32 detections.

## Source and licence

Licence: AGPL-3.0-only, <https://github.com/ultralytics/ultralytics/blob/main/LICENSE>.

Upstream: <https://github.com/ultralytics/ultralytics>; paper: <https://docs.ultralytics.com/models/yolo11/>.

Weights: Ultralytics YOLO11n checkpoint, unmodified.

Related: [vision/yolov8n](../../vision/yolov8n/), [vision/yolov11n-seg](../../vision/yolov11n-seg/), [vision/nanodet-plus-m](../../vision/nanodet-plus-m/).

Every program, size and measurement: `artifacts.yaml` and `performance.yaml`.
