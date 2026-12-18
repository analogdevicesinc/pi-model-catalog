# EdgeNeXt-XX-Small: ARM Build

## Pipeline

`app.c` per frame:

1. `board_camera_read_frame`: a 224x224 RGB frame (`IMAGENET_W` x `IMAGENET_H` in `pre_post.h`).
2. `imagenet_preprocess`: HWC uint8 to the program's NCHW input, scaled to 0..1 and normalized with the ImageNet channel mean and standard deviation.
3. ExecuTorch forward pass. Vela places the whole graph on the Ethos-U85 in one partition. It returns 1000 logits.
4. `imagenet_topk`: softmax and the top 3 classes on the Cortex-M55, logged over UART as class index and probability.

<!-- build-path: generated; do not hand-edit -->

## Building

From the repository root, this builds the DK-E8 firmware image from source:

```bash
python3 boards/alif-e8/build.py vision/edgenext-xx-small
```

The first build fetches what it needs into `boards/alif-e8/deps/`: the Arm GNU Toolchain 14.2.rel1, ExecuTorch, the CMSIS 6 and Alif Ensemble packs, CMSIS-DSP and flatc, each pinned by sha256. Later builds reuse them.

`boards/alif-e8/build.py` writes `arm/build/alif-e8/edgenext-xx-small_alif-e8.elf`, prints its sha256 and says whether it is identical to the shipped `arm/prebuilt/edgenext-xx-small_alif-e8.elf`. The image links the C sources `CMakeLists.txt` lists, in that order, with `arm/npu/edgenext-xx-small_ethosu85.pte` (the program Vela compiled for the Ethos-U85-256), the ExecuTorch runtime and the DK-E8 board support in `boards/alif-e8/firmware/`. The settings it was built with (program, memory layout, defines) are in `arm/prebuilt/edgenext-xx-small_alif-e8.json`.

`CMakeLists.txt` also builds the entry's C sources as a static library for your own firmware, which then supplies the ExecuTorch runtime and the `board_hal.h` functions (declared in `boards/alif-e8/firmware/include/`) over Alif's peripheral drivers. The board support in `boards/alif-e8/firmware/` implements them only over a buffer the host writes; it drives no microphone, camera or sensor. `boards/alif-e8/toolchain.cmake` points CMake at the fetched compiler. From the repository root:

```bash
cmake -S catalog/vision/edgenext-xx-small/arm -B /tmp/edgenext-xx-small-lib -DCMAKE_TOOLCHAIN_FILE="$PWD/boards/alif-e8/toolchain.cmake"
cmake --build /tmp/edgenext-xx-small-lib
```

<!-- /build-path -->

## Prebuilt DK-E8 image

`arm/prebuilt/edgenext-xx-small_alif-e8.elf` is this app built for the DK-E8's Cortex-M55-HP with the ExecuTorch runtime and `arm/npu/edgenext-xx-small_ethosu85.pte` linked in. It runs from RAM and takes its image from a buffer the host writes instead of the camera:

```bash
python boards/alif-e8/run.py vision/edgenext-xx-small                  # the bundled input/golden-retriever.jpg
python boards/alif-e8/run.py vision/edgenext-xx-small my_image.jpg      # RGB image
```

In that mode (`E8_SAMPLE_MODE`) the host decodes the image to RGB bytes and the app resizes and crops it in C as `python/demo.py` does (bicubic, short side 248, centre crop 224x224), then reports the top-1 ImageNet class index, its probability and the top 3. The image runs only on a DK-E8 whose SRAM1 is powered (`full8` layout). `arm/prebuilt/edgenext-xx-small_alif-e8.json` lists the sha256 of the image, of the program and of this app's own sources, and a digest of every build input. See `boards/alif-e8/README.md`.
