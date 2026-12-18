# `l2cs-gaze`: ARM Build

## Pipeline

```
camera CSI (224x224 RGB frame)
  -> l2cs_preprocess: HWC u8 -> CHW fp32 + ImageNet norm
  -> ExecuTorch forward pass
  -> l2cs_postprocess: two scalars
  -> UART: "pitch=<+/-deg> yaw=<+/-deg>"
```

Per-frame inference (no state between frames). Pair with `yunet` upstream for face detection, and `drowsiness` downstream for the full DMS loop.

<!-- build-path: generated; do not hand-edit -->

## Building

From the repository root, this builds the DK-E8 firmware image from source:

```bash
python3 boards/alif-e8/build.py vision/l2cs-gaze
```

The first build fetches what it needs into `boards/alif-e8/deps/`: the Arm GNU Toolchain 14.2.rel1, ExecuTorch, the CMSIS 6 and Alif Ensemble packs, CMSIS-DSP and flatc, each pinned by sha256. Later builds reuse them.

`boards/alif-e8/build.py` writes `arm/build/alif-e8/l2cs-gaze_alif-e8.elf`, prints its sha256 and says whether it is identical to the shipped `arm/prebuilt/l2cs-gaze_alif-e8.elf`. The image links the C sources `CMakeLists.txt` lists, in that order, with `arm/npu/l2cs-gaze_ethosu85.pte` (the program Vela compiled for the Ethos-U85-256), the ExecuTorch runtime and the DK-E8 board support in `boards/alif-e8/firmware/`. The settings it was built with (program, memory layout, defines) are in `arm/prebuilt/l2cs-gaze_alif-e8.json`.

`CMakeLists.txt` also builds the entry's C sources as a static library for your own firmware, which then supplies the ExecuTorch runtime and the `board_hal.h` functions (declared in `boards/alif-e8/firmware/include/`) over Alif's peripheral drivers. The board support in `boards/alif-e8/firmware/` implements them only over a buffer the host writes; it drives no microphone, camera or sensor. `boards/alif-e8/toolchain.cmake` points CMake at the fetched compiler. From the repository root:

```bash
cmake -S catalog/vision/l2cs-gaze/arm -B /tmp/l2cs-gaze-lib -DCMAKE_TOOLCHAIN_FILE="$PWD/boards/alif-e8/toolchain.cmake"
cmake --build /tmp/l2cs-gaze-lib
```

The entry also ships programs for the other NPUs of the same parts; the DK-E8 image does not use them:

1. `arm/npu/l2cs-gaze_ethosu55-128.pte`: the program Vela compiled for the Ethos-U55-128 on the Cortex-M55-HE
1. `arm/npu/l2cs-gaze_ethosu55-256.pte`: the program Vela compiled for the Ethos-U55-256 on the Cortex-M55-HP

<!-- /build-path -->

## Prebuilt DK-E8 image

`arm/prebuilt/l2cs-gaze_alif-e8.elf` is this app built for the DK-E8's Cortex-M55-HP with the ExecuTorch runtime and `arm/npu/l2cs-gaze_ethosu85.pte` linked in. It runs from RAM and takes its image from a buffer the host writes instead of the camera:

```bash
python boards/alif-e8/run.py vision/l2cs-gaze  # the bundled input/synth_gaze_p+00_y-45.png
python boards/alif-e8/run.py vision/l2cs-gaze my_face.png      # RGB face crop
```

In that mode (`E8_SAMPLE_MODE`) the host decodes the image to RGB bytes and the app resizes it to 224x224 in C (bilinear, as `python/demo.py` does) and reports gaze pitch and yaw in degrees, also as two output values. `arm/prebuilt/l2cs-gaze_alif-e8.json` lists the sha256 of the image, of the program and of this app's own sources, and a digest of every build input. See `boards/alif-e8/README.md`.
