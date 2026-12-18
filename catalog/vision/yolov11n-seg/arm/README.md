# YOLOv11n-seg: Arm application

`arm/npu/yolov11n-seg_256_ethosu85.pte` is the segmentation graph, cut at the raw Segment head convs: backbone, neck, the box and class convs, the mask-coefficient convs and the stride-4 prototype conv all run on the Ethos-U85, and its method hands back ten float32 tensors. That is the 256x256 deployment size and the size `app.c` is written for.

The programs at 320 through 640 are the **detector cut** of the same checkpoint: one input and six outputs, `[1,64,g,g]` and `[1,80,g,g]` per stride level, box and class only, with no mask-coefficient head and no prototype head. `app.c` reads ten tensors and composes instance masks from the prototypes, so those programs cannot drive it: `app.c` reads every output's element count off the method before its first frame and stops if one disagrees.

## Pipeline

`app.c` per frame does:

1. `board_camera_read_frame`: 256x256 RGB from the ISP. In the DK-E8 image's sample mode, `yolo_letterbox` fits the host's image of any size into the 256x256 square instead.
2. `yolo_preprocess`: HWC uint8 to CHW float in [0, 1].
3. ExecuTorch forward pass returns ten float32 tensors, in method-output order `box_p3, cls_p3, coeff_p3, box_p4, cls_p4, coeff_p4, box_p5, cls_p5, coeff_p5, proto`: per stride level 64 DFL box channels, 80 class channels and 32 mask-coefficient channels on grids 32, 16 and 8, plus the 32 x 64 x 64 prototypes. Each is linear C-contiguous NCHW, so channel `c` of cell `(gy, gx)` sits at `c*grid*grid + gy*grid + gx`. The quantise on the input and the dequantise on each of the ten outputs belong to the program, sit outside the NPU partition and run on the Cortex-M55, so the application applies no scale of its own; `arm/npu/*_quant_params.json` records the int8 scales they apply.
4. `yolo_decode_and_nms`: softmax + expected-value reduction across the 16-bin DFL distributions, class sigmoid, class-aware greedy NMS.
5. `yolo_compose_masks`: per survivor, sigmoid(coeffs x protos) cropped to the box, unioned into a 64x64 occupancy grid (1 = obstacle, 0 = free).
6. UART-log each `(class_id, confidence, x1, y1, x2, y2)` tuple plus the free-space fraction.

## Input sizes

One program per input size is committed under `arm/npu/`, each exported and compiled separately; `arm/npu/<program>_manifest.json` gives its memory regions and `artifacts.yaml` at the entry root lists every program with its size, memory and whether it fits on chip. Only the 256 programs are the segmentation cut.

## Ethos-U55-256 program

`arm/npu/yolov11n-seg_256_ethosu55-256.pte` is the 256x256 program for the Ethos-U55-256 on the Cortex-M55-HP; the firmware here drives the Ethos-U85-256. That program is split into 3 NPU partitions. The two nearest-neighbour upsamples of the neck (`aten::upsample_nearest2d`) are its only compute on the Cortex-M55; the other operators the manifest counts under `cpu_ops` move data, also stay on the M55 and split the graph between partitions; `arm/npu/yolov11n-seg_256_ethosu55-256_manifest.json` lists the placement.

<!-- build-path: generated; do not hand-edit -->

## Building

From the repository root, this builds the DK-E8 firmware image from source:

```bash
python3 boards/alif-e8/build.py vision/yolov11n-seg
```

The first build fetches what it needs into `boards/alif-e8/deps/`: the Arm GNU Toolchain 14.2.rel1, ExecuTorch, the CMSIS 6 and Alif Ensemble packs, CMSIS-DSP and flatc, each pinned by sha256. Later builds reuse them.

`boards/alif-e8/build.py` writes `arm/build/alif-e8/yolov11n-seg_alif-e8.elf`, prints its sha256 and says whether it is identical to the shipped `arm/prebuilt/yolov11n-seg_alif-e8.elf`. The image links the C sources `CMakeLists.txt` lists, in that order, with `arm/npu/yolov11n-seg_256_ethosu85.pte` (the program Vela compiled for the Ethos-U85-256), the ExecuTorch runtime and the DK-E8 board support in `boards/alif-e8/firmware/`. The settings it was built with (program, memory layout, defines) are in `arm/prebuilt/yolov11n-seg_alif-e8.json`.

`CMakeLists.txt` also builds the entry's C sources as a static library for your own firmware, which then supplies the ExecuTorch runtime and the `board_hal.h` functions (declared in `boards/alif-e8/firmware/include/`) over Alif's peripheral drivers. The board support in `boards/alif-e8/firmware/` implements them only over a buffer the host writes; it drives no microphone, camera or sensor. `boards/alif-e8/toolchain.cmake` points CMake at the fetched compiler. From the repository root:

```bash
cmake -S catalog/vision/yolov11n-seg/arm -B /tmp/yolov11n-seg-lib -DCMAKE_TOOLCHAIN_FILE="$PWD/boards/alif-e8/toolchain.cmake"
cmake --build /tmp/yolov11n-seg-lib
```

The entry also ships programs for the other NPUs of the same parts; the DK-E8 image does not use them:

1. `arm/npu/yolov11n-seg_256_ethosu55-256.pte`: the program Vela compiled for the Ethos-U55-256 on the Cortex-M55-HP

<!-- /build-path -->

## Prebuilt DK-E8 image

`arm/prebuilt/yolov11n-seg_alif-e8.elf` is this app built for the DK-E8's Cortex-M55-HP with the ExecuTorch runtime and `arm/npu/yolov11n-seg_256_ethosu85.pte` linked in. It runs from RAM and takes its image from a buffer the host writes instead of the camera:

```bash
python boards/alif-e8/run.py vision/yolov11n-seg   # the bundled input/street_654e1dbd150d1887.jpg
python boards/alif-e8/run.py vision/yolov11n-seg my_image.jpg     # RGB image
```

In that mode (`E8_SAMPLE_MODE`) the host decodes the image to RGB bytes and the app letterboxes it to 256x256 in C (aspect kept, grey border, as the Ultralytics predictor does), runs the program, decodes the box and class heads on the M55 (score 0.25 or above, class-aware NMS at IoU 0.7, at most 32 instances), composes the masks into the 64x64 occupancy grid and maps the boxes back to input-image pixels. It reports the instance count, the top instance's COCO class and score and the free-space fraction of the grid, letterbox border included, with every instance box as JSON output text. The int8 program's boxes differ from those the fp32 model in `python/demo.py` finds at the same size: most land in the same place with a different score, and some appear, vanish or change class. The frame, the network input and the ten head outputs share one buffer, since the input is no longer needed once the program has copied it. The image runs only on a DK-E8 whose SRAM1 is powered (`full8` layout). `arm/prebuilt/yolov11n-seg_alif-e8.json` lists the sha256 of the image, of the program and of this app's own sources, and a digest of every build input. See `boards/alif-e8/README.md`.
