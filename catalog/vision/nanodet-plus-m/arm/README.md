# NanoDet-Plus-m: ARM Build

Reads a 320x320 RGB frame from the `board_hal.h` camera input (a CSI camera on a product, through Alif's drivers), runs detection, decodes GFL + NMS, emits one UART line per detection.

## Pipeline

`app.c` per frame:

1. `board_camera_read_frame`: one 320x320 RGB frame.
2. `nanodet_preprocess`: RGB to BGR, `(pixel - mean) / std` per channel with the upstream OpenCV-order mean and std, HWC to CHW. The program input is `[1, 3, 320, 320]` float; the program quantizes it to int8 itself. The app writes it straight into the runtime's own input buffer (`et_method_input_float_buffer`, then `et_method_commit_input_float`), so it holds no copy of the float frame.
3. ExecuTorch forward pass. The output is `[1, 2125, 112]` float: per anchor (strides 8, 16, 32, 64, one point per cell), 80 sigmoid class scores then 4 sides x 8 DFL bins. The app reads it in place (`et_method_output_float_data`).
4. `nanodet_postprocess`: DFL softmax expectation per side, boxes in input pixels, then one candidate for every anchor and class whose score is above 0.35 (an anchor can yield boxes of several classes, as in the Python demo), per-class greedy NMS at IoU 0.6, up to 32 detections. This runs on the Cortex-M55.
5. UART-log each detection as class name, score and `x1,y1,x2,y2`.

Without those two copies the program, its working memory and both tensors fit the 8 MiB of on-chip SRAM together, with the program's weights read from SRAM at full speed.

## Prebuilt DK-E8 image

`arm/prebuilt/nanodet-plus-m_alif-e8.elf` runs `python/demo.py`'s detection on one image instead of the camera loop:

```bash
python3 boards/alif-e8/run.py vision/nanodet-plus-m                    # input/dog.jpg
python3 boards/alif-e8/run.py vision/nanodet-plus-m catalog/vision/nanodet-plus-m/input/kitchen.jpg
```

1. `nanodet_resize` resizes the image to 320x320 as the demo does: Pillow's `Image.resize` with its default bicubic filter, antialiased when it shrinks, the aspect ratio not kept. It follows Pillow's fixed-point steps one for one, so the board builds the demo's input tensor.
2. The pipeline above runs on that frame.
3. Every box is scaled back to the image's own pixels, as the demo scales it.

The answer is the detection count and the top detection's class and score, and every box as JSON output text. An image larger than the input room is resized to 320x320 on the host, with the same arithmetic, before it is sent; the board then copies it unchanged and the host scales the boxes back. The image needs all 8 MiB of SRAM with SRAM1 powered.

## Ethos-U55-256 program

`arm/npu/nanodet-plus-m_ethosu55-256.pte` is the same int8 graph for the Ethos-U55-256 on the Cortex-M55-HP; the firmware here drives the Ethos-U85-256. That program runs as 16 NPU partitions with the bilinear upsamples, permutes and copies between them on the Cortex-M55.

<!-- build-path: generated; do not hand-edit -->

## Building

From the repository root, this builds the DK-E8 firmware image from source:

```bash
python3 boards/alif-e8/build.py vision/nanodet-plus-m
```

The first build fetches what it needs into `boards/alif-e8/deps/`: the Arm GNU Toolchain 14.2.rel1, ExecuTorch, the CMSIS 6 and Alif Ensemble packs, CMSIS-DSP and flatc, each pinned by sha256. Later builds reuse them.

`boards/alif-e8/build.py` writes `arm/build/alif-e8/nanodet-plus-m_alif-e8.elf`, prints its sha256 and says whether it is identical to the shipped `arm/prebuilt/nanodet-plus-m_alif-e8.elf`. The image links the C sources `CMakeLists.txt` lists, in that order, with `arm/npu/nanodet-plus-m_ethosu85.pte` (the program Vela compiled for the Ethos-U85-256), the ExecuTorch runtime and the DK-E8 board support in `boards/alif-e8/firmware/`. The settings it was built with (program, memory layout, defines) are in `arm/prebuilt/nanodet-plus-m_alif-e8.json`.

`CMakeLists.txt` also builds the entry's C sources as a static library for your own firmware, which then supplies the ExecuTorch runtime and the `board_hal.h` functions (declared in `boards/alif-e8/firmware/include/`) over Alif's peripheral drivers. The board support in `boards/alif-e8/firmware/` implements them only over a buffer the host writes; it drives no microphone, camera or sensor. `boards/alif-e8/toolchain.cmake` points CMake at the fetched compiler. From the repository root:

```bash
cmake -S catalog/vision/nanodet-plus-m/arm -B /tmp/nanodet-plus-m-lib -DCMAKE_TOOLCHAIN_FILE="$PWD/boards/alif-e8/toolchain.cmake"
cmake --build /tmp/nanodet-plus-m-lib
```

The entry also ships programs for the other NPUs of the same parts; the DK-E8 image does not use them:

1. `arm/npu/nanodet-plus-m_ethosu55-256.pte`: the program Vela compiled for the Ethos-U55-256 on the Cortex-M55-HP

<!-- /build-path -->
