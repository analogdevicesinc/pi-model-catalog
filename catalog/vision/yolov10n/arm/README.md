# YOLOv10n: Arm application

## Pipeline

`app.c` per frame:

1. `board_camera_read_frame` - the `NPU_SIZE` square RGB frame from the ISP. The C is compiled for that same size (`YOLO_SIZE`), so the buffers below scale with it.
2. `yolo_preprocess` - HWC uint8 to **float32 CHW in [0, 1]**. The program quantises to int8 itself at its own boundary, so the application applies no input scale; `quant_params.h` and `arm/npu/<program>_quant_params.json` record the scale it uses, for reference.
3. ExecuTorch forward pass. The program is backbone + neck + the 6 raw Detect-head convs; Vela places every operator on the Ethos-U85, none on the CPU. It returns **6 float32 tensors**, in method-output order `box_p3, cls_p3, box_p4, cls_p4, box_p5, cls_p5` (64 box channels = 4 sides x 16 DFL bins, 80 class channels), on grids `YOLO_SIZE/8`, `/16`, `/32`. The 6 head tensors reach `app.c` as **float32**: the quantise on the input and the dequantise on each head belong to the program, sit outside the NPU partition and run on the Cortex-M55, so the application applies no scale of its own. `app.c` reads the element count of every head off the method before the first frame and stops if it disagrees with the buffer it sized.
4. `yolo_decode` - DFL softmax and expected value, class sigmoid, class-aware greedy NMS at conf 0.25 / IoU 0.7, up to 32 detections. All of this runs on the Cortex-M55: the Ethos-U operator set has neither the DFL reduction nor NMS, which is why the graph is cut at the raw head convs.
5. UART-log each surviving `(class_id, confidence, x1, y1, x2, y2)` tuple.

The feature maps are **NCHW, not NHWC**: channel `c` of grid cell `(gy, gx)` sits at `c*grid*grid + gy*grid + gx`. The Ethos-U reads and writes NHWC internally, but the ARM backend's dim-order conversion sits inside the partition, so the tensor the host stages and the tensor it reads back are torch's own NCHW. `arm/npu/*_quant_params.json` records the same statement under `output_layout`.

This family has a native NMS-free (one-to-one) head, but that path selects detections with top-k / argsort ops the Ethos-U operator set does not have. The committed program is the one2many `cv2`/`cv3` branch, which places entirely on the NPU, with the NMS above on the M55. The laptop demo still runs the NMS-free head.

## Input sizes

One program per input size is committed under `arm/npu/`, each exported and compiled separately; `arm/npu/<program>_manifest.json` gives its memory regions. `artifacts.yaml` at the entry root lists every program with its size, memory and whether it fits on chip.

## Ethos-U55-256 program

`arm/npu/yolov10n_448_ethosu55-256.pte` is the 448x448 program for the Ethos-U55-256 on the Cortex-M55-HP; the firmware here drives the Ethos-U85-256. That program is split into 5 NPU partitions. The two nearest-neighbour upsamples of the neck (`aten::upsample_nearest2d`) are its only compute on the Cortex-M55; the other operators the manifest counts under `cpu_ops` move data, also stay on the M55 and split the graph between partitions; `arm/npu/yolov10n_448_ethosu55-256_manifest.json` lists the placement.

## Raw Vela integration

If you drive the Vela command stream directly rather than through ExecuTorch, `arm/npu/yolov10n_640_ethosu85_manifest.json` carries the arena layout. Each output entry gives both `vela_index` (its slot in the arena, which `offset` and `shape` describe) and `method_output_index` (its slot in the ExecuTorch method output, which `name`, `scale` and `zero_point` describe). Vela does not always emit the two in the same order. At 640 the 6 tensors are packed back to back; `io.ofm.bytes` is the span from the first to the last.

## Quantization

Each program is PT2E int8 (per-channel weights) calibrated on 240 Open Images V7 photographs licensed CC BY 2.0, letterboxed to its input size as the firmware does; the program's manifest lists the image ids and the list sha256. None of the bundled `input/` photographs is among them. Every resolution is its own calibration with its own scales, recorded in `arm/npu/<program>_quant_params.json`. The int8 program and the fp32 laptop demo do not return identical boxes; `performance.yaml` gives the measured int8 cost.

<!-- build-path: generated; do not hand-edit -->

## Building

From the repository root, this builds the DK-E8 firmware image from source:

```bash
python3 boards/alif-e8/build.py vision/yolov10n
```

The first build fetches what it needs into `boards/alif-e8/deps/`: the Arm GNU Toolchain 14.2.rel1, ExecuTorch, the CMSIS 6 and Alif Ensemble packs, CMSIS-DSP and flatc, each pinned by sha256. Later builds reuse them.

`boards/alif-e8/build.py` writes `arm/build/alif-e8/yolov10n_alif-e8.elf`, prints its sha256 and says whether it is identical to the shipped `arm/prebuilt/yolov10n_alif-e8.elf`. The image links the C sources `CMakeLists.txt` lists, in that order, with `arm/npu/yolov10n_256_ethosu85.pte` (the program Vela compiled for the Ethos-U85-256), the ExecuTorch runtime and the DK-E8 board support in `boards/alif-e8/firmware/`. The settings it was built with (program, memory layout, defines) are in `arm/prebuilt/yolov10n_alif-e8.json`.

`CMakeLists.txt` also builds the entry's C sources as a static library for your own firmware, which then supplies the ExecuTorch runtime and the `board_hal.h` functions (declared in `boards/alif-e8/firmware/include/`) over Alif's peripheral drivers. The board support in `boards/alif-e8/firmware/` implements them only over a buffer the host writes; it drives no microphone, camera or sensor. `boards/alif-e8/toolchain.cmake` points CMake at the fetched compiler. From the repository root:

```bash
cmake -S catalog/vision/yolov10n/arm -B /tmp/yolov10n-lib -DCMAKE_TOOLCHAIN_FILE="$PWD/boards/alif-e8/toolchain.cmake"
cmake --build /tmp/yolov10n-lib
```

The entry also ships programs for the other NPUs of the same parts; the DK-E8 image does not use them:

1. `arm/npu/yolov10n_448_ethosu55-256.pte`: the program Vela compiled for the Ethos-U55-256 on the Cortex-M55-HP

<!-- /build-path -->

## Prebuilt DK-E8 image

`arm/prebuilt/yolov10n_alif-e8.elf` is this app built for the DK-E8's Cortex-M55-HP with the ExecuTorch runtime and `arm/npu/yolov10n_256_ethosu85.pte` linked in. It runs from RAM and takes its image from a buffer the host writes instead of the camera:

```bash
python boards/alif-e8/run.py vision/yolov10n   # the bundled input/street-small.png
python boards/alif-e8/run.py vision/yolov10n my_image.png     # RGB image
```

In that mode (`E8_SAMPLE_MODE`) the host decodes the image to RGB bytes and the app letterboxes it to 256x256 in C (aspect kept, grey border, as the Ultralytics predictor does), runs the program, decodes the heads on the M55 (score 0.25 or above, class-aware NMS at IoU 0.7, at most 32 boxes) and maps the boxes back to input-image pixels. It reports the detection count and the top detection's COCO class and score, with every box as JSON output text. It decodes the one-to-many head with NMS, not the model's NMS-free head. The int8 program's boxes differ from those the fp32 model in `python/demo.py` finds at the same size: most land in the same place with a different score, and some appear or vanish. The image runs only on a DK-E8 whose SRAM1 is powered (`full8` layout). `arm/prebuilt/yolov10n_alif-e8.json` lists the sha256 of the image, of the program and of this app's own sources, and a digest of every build input. See `boards/alif-e8/README.md`.
