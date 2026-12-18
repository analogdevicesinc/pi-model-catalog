<!-- Generated from metadata.yaml, artifacts.yaml and performance.yaml. Do not edit. -->

# YOLOv11n-seg

**Real-time 80-class COCO instance segmentation.** The Ultralytics YOLO11 nano segmenter, unmodified, a YOLO11n detector plus 32 mask coefficients per box and a stride-4 prototype head.

**Intended use:** Outlining each everyday object in a camera frame with a box and a pixel mask.

**On the chip:** The whole segmentation graph, prototype head included, runs on the Ethos-U85 and fits on chip at 256.

> **Licence: AGPL-3.0-only (copyleft).** A product using it must be AGPL-3.0 or hold an Ultralytics licence. The upstream weights are trained on COCO 2017, whose terms are non-commercial; whether those terms reach the weights is not settled.

## On the Alif Ensemble E8

| | |
|---|---|
| Runs on | Ethos-U85-256 at 400 MHz, whole graph on the NPU. The Cortex-M55 runs DFL box decode, NMS, mask assembly from the prototypes and a 64x64 occupancy grid. |
| Board image | `arm/prebuilt/yolov11n-seg_alif-e8.elf` with `yolov11n-seg_256_ethosu85.pte` (int8, 256 input); needs all 8 MiB of SRAM, SRAM1 powered |
| Latency | 20.75 ms per model call on silicon, 48 calls per second; the Cortex-M55 work around the call is not included |
| NPU time | 10.41 ms on silicon, measured with the whole program staged in SRAM |
| Memory | 2,968 KB of on-chip SRAM, weights and command stream read in place from MRAM |
| Size | program 2.67 MiB, checkpoint 5.9 MiB, 2.88 M parameters, 5.22 G MACs per call at the [1, 3, 640, 640] input |
| Accuracy, fp32 | Box mAP50-95 0.4179, Mask mAP50-95 0.3492 (COCO val2017, the 857 images licensed CC BY 2.0, Ultralytics validator) |
| Accuracy, int8 graph on the host | Mean head NRMSE against fp32 1.8581% |
| Input sizes | 256, 320, 384, 448, 512, 640 on the Ethos-U85-256; 256 on the Ethos-U55-256 |
| Fastest on silicon | 10.41 ms NPU time at the 256 input on the Ethos-U85-256 |

## Across the NPUs, 256 input

| NPU | Format | Graph | On-chip SRAM | NPU time, silicon |
|---|---|---|---|---|
| Ethos-U85-256 | int8 | whole graph on the NPU | 2,968 KB | 10.41 ms* |
| Ethos-U55-256 on Cortex-M55-HP | int8 | 3 NPU partitions; the Cortex-M55 runs `aten::upsample_nearest2d`, plus the quantize, dequantize and layout operators between the partitions | 2,960 KB | not measured |

\* Timed by running the program alone on the NPU with the whole program staged in SRAM; a product image that reads the weights from MRAM is not measured.

## Run it

From the repository root:

```bash
# On a DK-E8: the prebuilt image (SEGGER J-Link software, the kit's debug USB port)
python3 -m pip install pylink-square Pillow
python3 boards/alif-e8/run.py vision/yolov11n-seg

# On a laptop: the fp32 model
python3 -m pip install -r catalog/vision/yolov11n-seg/python/requirements.txt
python3 catalog/vision/yolov11n-seg/python/demo.py

# Rebuild the image from source (the first build fetches the pinned toolchain)
python3 boards/alif-e8/build.py vision/yolov11n-seg
```

`boards/alif-e8/README.md` covers inputs; `arm/README.md` covers the C application.

## Limitations

- AGPL-3.0 weights; vision/mobilesam is the permissive segmentation alternative.
- Only the 256 program segments; it fits on chip, but not beside the app's mask buffers. 512 and 640 do not fit.
- mAP is measured at 640 and is an upper bound; upstream picked the checkpoint on COCO val2017.
- Thin structures drop at 256; int8 mask fidelity is measured on the head tensors, not as mask mAP.
- Trained on COCO photographs; straight-down aerial views need fine-tuning.

## Source and licence

Licence: AGPL-3.0-only, <https://github.com/ultralytics/ultralytics/blob/main/LICENSE>.

Upstream: <https://github.com/ultralytics/ultralytics>; paper: <https://docs.ultralytics.com/models/yolo11/>.

Weights: Ultralytics YOLO11n-seg COCO checkpoint, stored fp16, unmodified.

Related: [vision/yolov11n](../../vision/yolov11n/).

Every program, size and measurement: `artifacts.yaml` and `performance.yaml`.
