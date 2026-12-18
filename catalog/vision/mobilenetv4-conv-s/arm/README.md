# MobileNetV4-Conv-S: ARM Build

## Output

For each frame the app prints the top 3 ImageNet-1K classes over UART, one line each with the class index and its softmax probability:

```
mobilenetv4-conv-s v1.0 app
ready
1. idx=<class index> p=<probability>
2. idx=<class index> p=<probability>
3. idx=<class index> p=<probability>
---
```

The firmware runs the int8 program, so its top-3 and probabilities can differ from the fp32 `python demo.py` on the same image. Its top-1 matches fp32 on about two thirds of held-out photos (the top-1 agreement row in `performance.yaml`), and int8 moves the top-1 class mostly on low-confidence photos.

<!-- build-path: generated; do not hand-edit -->

## Building

From the repository root, this builds the DK-E8 firmware image from source:

```bash
python3 boards/alif-e8/build.py vision/mobilenetv4-conv-s
```

The first build fetches what it needs into `boards/alif-e8/deps/`: the Arm GNU Toolchain 14.2.rel1, ExecuTorch, the CMSIS 6 and Alif Ensemble packs, CMSIS-DSP and flatc, each pinned by sha256. Later builds reuse them.

`boards/alif-e8/build.py` writes `arm/build/alif-e8/mobilenetv4-conv-s_alif-e8.elf`, prints its sha256 and says whether it is identical to the shipped `arm/prebuilt/mobilenetv4-conv-s_alif-e8.elf`. The image links the C sources `CMakeLists.txt` lists, in that order, with `arm/npu/mobilenetv4-conv-s_ethosu85.pte` (the program Vela compiled for the Ethos-U85-256), the ExecuTorch runtime and the DK-E8 board support in `boards/alif-e8/firmware/`. The settings it was built with (program, memory layout, defines) are in `arm/prebuilt/mobilenetv4-conv-s_alif-e8.json`.

`CMakeLists.txt` also builds the entry's C sources as a static library for your own firmware, which then supplies the ExecuTorch runtime and the `board_hal.h` functions (declared in `boards/alif-e8/firmware/include/`) over Alif's peripheral drivers. The board support in `boards/alif-e8/firmware/` implements them only over a buffer the host writes; it drives no microphone, camera or sensor. `boards/alif-e8/toolchain.cmake` points CMake at the fetched compiler. From the repository root:

```bash
cmake -S catalog/vision/mobilenetv4-conv-s/arm -B /tmp/mobilenetv4-conv-s-lib -DCMAKE_TOOLCHAIN_FILE="$PWD/boards/alif-e8/toolchain.cmake"
cmake --build /tmp/mobilenetv4-conv-s-lib
```

The entry also ships programs for the other NPUs of the same parts; the DK-E8 image does not use them:

1. `arm/npu/mobilenetv4-conv-s_ethosu55-128.pte`: the program Vela compiled for the Ethos-U55-128 on the Cortex-M55-HE
1. `arm/npu/mobilenetv4-conv-s_ethosu55-256.pte`: the program Vela compiled for the Ethos-U55-256 on the Cortex-M55-HP

<!-- /build-path -->

## Prebuilt DK-E8 image

`arm/prebuilt/mobilenetv4-conv-s_alif-e8.elf` is this app built for the DK-E8's Cortex-M55-HP with the ExecuTorch runtime and `arm/npu/mobilenetv4-conv-s_ethosu85.pte` linked in. It runs from RAM and takes its image from a buffer the host writes instead of the camera:

```bash
python boards/alif-e8/run.py vision/mobilenetv4-conv-s # the bundled input/golden-retriever.jpg
python boards/alif-e8/run.py vision/mobilenetv4-conv-s my_image.jpg     # RGB image
```

In that mode (`E8_SAMPLE_MODE`) the host decodes the image to RGB bytes and the app resizes and crops it in C as `python/demo.py` does (bicubic, short side 256, centre crop 224x224), then reports the top-1 ImageNet class index, its probability and the top 3. The image runs only on a DK-E8 whose SRAM1 is powered (`full8` layout). `arm/prebuilt/mobilenetv4-conv-s_alif-e8.json` lists the sha256 of the image, of the program and of this app's own sources, and a digest of every build input. See `boards/alif-e8/README.md`.
