# YOLOv26n: Arm application

## Pipeline

`app.c` per frame:

1. `board_camera_read_frame` - the `NPU_SIZE` square RGB frame from the ISP. The C is compiled for that same size (`YOLO_SIZE`), so the buffers below scale with it.
2. `yolo_preprocess` - HWC uint8 to **float32 CHW in [0, 1]**. The program quantises to int8 itself at its own boundary, so the application applies no input scale; `quant_params.h` and `arm/npu/<program>_quant_params.json` record the scale it uses, for reference.
3. ExecuTorch forward pass. The program is backbone + neck + the 6 raw Detect-head convs, the same raw-head cut as the rest of the family. It returns **6 float32 tensors**, in method-output order `box_p3, cls_p3, box_p4, cls_p4, box_p5, cls_p5`, on grids `YOLO_SIZE/8`, `/16`, `/32`. The 6 head tensors reach `app.c` as **float32**: the quantise on the input and the dequantise on each head belong to the program, sit outside the NPU partition and run on the Cortex-M55, so the application applies no scale of its own. `app.c` reads the element count of every head off the method before the first frame and stops if it disagrees with the buffer it sized.
4. `yolo_decode` - class sigmoid, class-aware greedy NMS at conf 0.25 / IoU 0.7, up to 32 detections, on the Cortex-M55. YOLO26 ships `reg_max = 1` (`dfl = Identity`), so its box head is 4 channels holding the ltrb distances directly rather than 64 channels of DFL bins; `pre_post.c` branches on `YOLO_REG_MAX` and skips the softmax.
5. UART-log each surviving `(class_id, confidence, x1, y1, x2, y2)` tuple.

The feature maps are **NCHW, not NHWC**: channel `c` of grid cell `(gy, gx)` sits at `c*grid*grid + gy*grid + gx`. The Ethos-U reads and writes NHWC internally, but the ARM backend's dim-order conversion sits inside the partition, so the tensor the host stages and the tensor it reads back are torch's own NCHW. `arm/npu/*_quant_params.json` records the same statement under `output_layout`.

## NMS-free note

YOLO26 trains a one-to-one head, so upstream's end-to-end export emits final detections and needs no NMS. This entry does not use that export: it cuts at the raw Detect-head convs so Vela can place every operator on the NPU, which puts decode and NMS back on the Cortex-M55. The one-to-one training still shows up as a cleaner candidate set going into NMS, not as the absence of NMS.

## Input sizes

One program per input size is committed under `arm/npu/`, each exported and calibrated separately with its own scales; `arm/npu/<program>_manifest.json` gives its memory regions. Each is PT2E int8 (per-channel weights) calibrated on 240 Open Images V7 photographs licensed CC BY 2.0, letterboxed to its input size as the firmware does; the program's manifest lists the image ids and the list sha256, and `NOTICE` credits their authors. None of the bundled `input/` photographs is among them. `artifacts.yaml` at the entry root lists every program with its size, memory and whether it fits on chip.

## Ethos-U55-256 program

`arm/npu/yolov26n_448_ethosu55-256.pte` is the 448x448 program for the Ethos-U55-256 on the Cortex-M55-HP; the firmware here drives the Ethos-U85-256. That program is split into 7 NPU partitions. The two nearest-neighbour upsamples of the neck (`aten::upsample_nearest2d`) are its only compute on the Cortex-M55; the other operators the manifest counts under `cpu_ops` move data, also stay on the M55 and split the graph between partitions; `arm/npu/yolov26n_448_ethosu55-256_manifest.json` lists the placement.

<!-- build-path: generated; do not hand-edit -->

## Building

From the repository root, this builds the DK-E8 firmware image from source:

```bash
python3 boards/alif-e8/build.py vision/yolov26n
```

The first build fetches what it needs into `boards/alif-e8/deps/`: the Arm GNU Toolchain 14.2.rel1, ExecuTorch, the CMSIS 6 and Alif Ensemble packs, CMSIS-DSP and flatc, each pinned by sha256. Later builds reuse them.

`boards/alif-e8/build.py` writes `arm/build/alif-e8/yolov26n_alif-e8.elf`, prints its sha256 and says whether it is identical to the shipped `arm/prebuilt/yolov26n_alif-e8.elf`. The image links the C sources `CMakeLists.txt` lists, in that order, with `arm/npu/yolov26n_256_ethosu85.pte` (the program Vela compiled for the Ethos-U85-256), the ExecuTorch runtime and the DK-E8 board support in `boards/alif-e8/firmware/`. The settings it was built with (program, memory layout, defines) are in `arm/prebuilt/yolov26n_alif-e8.json`.

`CMakeLists.txt` also builds the entry's C sources as a static library for your own firmware, which then supplies the ExecuTorch runtime and the `board_hal.h` functions (declared in `boards/alif-e8/firmware/include/`) over Alif's peripheral drivers. The board support in `boards/alif-e8/firmware/` implements them only over a buffer the host writes; it drives no microphone, camera or sensor. `boards/alif-e8/toolchain.cmake` points CMake at the fetched compiler. From the repository root:

```bash
cmake -S catalog/vision/yolov26n/arm -B /tmp/yolov26n-lib -DCMAKE_TOOLCHAIN_FILE="$PWD/boards/alif-e8/toolchain.cmake"
cmake --build /tmp/yolov26n-lib
```

The entry also ships programs for the other NPUs of the same parts; the DK-E8 image does not use them:

1. `arm/npu/yolov26n_448_ethosu55-256.pte`: the program Vela compiled for the Ethos-U55-256 on the Cortex-M55-HP

<!-- /build-path -->

## Prebuilt DK-E8 image

`arm/prebuilt/yolov26n_alif-e8.elf` is this app built for the DK-E8's Cortex-M55-HP with the ExecuTorch runtime and `arm/npu/yolov26n_256_ethosu85.pte` linked in. It runs from RAM and takes its image from a buffer the host writes instead of the camera:

```bash
python boards/alif-e8/run.py vision/yolov26n   # the bundled input/street-small.png
python boards/alif-e8/run.py vision/yolov26n my_image.png     # RGB image
```

In that mode (`E8_SAMPLE_MODE`) the host decodes the image to RGB bytes and the app letterboxes it to 256x256 in C (aspect kept, grey border, as the Ultralytics predictor does), runs the program, decodes the heads on the M55 (score 0.25 or above, class-aware NMS at IoU 0.7, at most 32 boxes) and maps the boxes back to input-image pixels. It reports the detection count and the top detection's COCO class and score, with every box as JSON output text. It decodes the one-to-many head with NMS, not the model's NMS-free head. The int8 program's boxes differ from those the fp32 model in `python/demo.py` finds at the same size: most land in the same place with a different score, and some appear or vanish. The image runs only on a DK-E8 whose SRAM1 is powered (`full8` layout). `arm/prebuilt/yolov26n_alif-e8.json` lists the sha256 of the image, of the program and of this app's own sources, and a digest of every build input. See `boards/alif-e8/README.md`.
