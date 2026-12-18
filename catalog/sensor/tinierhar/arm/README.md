# TinierHAR: Arm application

`app.c` classifies one 2.56 s IMU window per call, for the Alif Ensemble E4 / E6 / E8:

1. The input is 6-axis IMU at 50 Hz, channels `ax, ay, az, gx, gy, gz`. `pre_post.c` keeps the last 128 samples in a ring and runs a call every 64 samples (1.28 s).
2. `thar_prepare_frame()` lays the window out as `[1, 6, 128]` float and standardises each channel to zero mean and unit variance over the window, as `python/demo.py` does. The checkpoint expects this; raw sensor units do not work.
3. One program call: output six logits in the order walking, walking_upstairs, walking_downstairs, sitting, standing, laying. No state carries from one window to the next.
4. On the Cortex-M55, `thar_postprocess()` takes the softmax and its argmax. `app.c` prints a line when the label changes and its confidence is at least `SMOOTHING_THRESHOLD` (0.60); tune it for your product.

<!-- build-path: generated; do not hand-edit -->

## Building

From the repository root, this builds the DK-E8 firmware image from source:

```bash
python3 boards/alif-e8/build.py sensor/tinierhar
```

The first build fetches what it needs into `boards/alif-e8/deps/`: the Arm GNU Toolchain 14.2.rel1, ExecuTorch, the CMSIS 6 and Alif Ensemble packs, CMSIS-DSP and flatc, each pinned by sha256. Later builds reuse them.

`boards/alif-e8/build.py` writes `arm/build/alif-e8/tinierhar_alif-e8.elf`, prints its sha256 and says whether it is identical to the shipped `arm/prebuilt/tinierhar_alif-e8.elf`. The image links the C sources `CMakeLists.txt` lists, in that order, with `arm/npu/tinierhar_ethosu85.pte` (the program Vela compiled for the Ethos-U85-256), the ExecuTorch runtime and the DK-E8 board support in `boards/alif-e8/firmware/`. The settings it was built with (program, memory layout, defines) are in `arm/prebuilt/tinierhar_alif-e8.json`.

`CMakeLists.txt` also builds the entry's C sources as a static library for your own firmware, which then supplies the ExecuTorch runtime and the `board_hal.h` functions (declared in `boards/alif-e8/firmware/include/`) over Alif's peripheral drivers. The board support in `boards/alif-e8/firmware/` implements them only over a buffer the host writes; it drives no microphone, camera or sensor. `boards/alif-e8/toolchain.cmake` points CMake at the fetched compiler. From the repository root:

```bash
cmake -S catalog/sensor/tinierhar/arm -B /tmp/tinierhar-lib -DCMAKE_TOOLCHAIN_FILE="$PWD/boards/alif-e8/toolchain.cmake"
cmake --build /tmp/tinierhar-lib
```

The entry also ships programs for the other NPUs of the same parts; the DK-E8 image does not use them:

1. `arm/npu/tinierhar_ethosu55-128.pte`: the program Vela compiled for the Ethos-U55-128 on the Cortex-M55-HE
1. `arm/npu/tinierhar_ethosu55-256.pte`: the program Vela compiled for the Ethos-U55-256 on the Cortex-M55-HP

<!-- /build-path -->

## Prebuilt DK-E8 image

`arm/prebuilt/tinierhar_alif-e8.elf` is this app built for the DK-E8's Cortex-M55-HP with the ExecuTorch runtime and `arm/npu/tinierhar_ethosu85.pte` linked in. It runs from RAM and takes its IMU rows from a buffer the host writes instead of the IMU:

```bash
python boards/alif-e8/run.py sensor/tinierhar                  # the bundled input/walking.csv
python boards/alif-e8/run.py sensor/tinierhar my_imu.csv      # ax, ay, az, gx, gy, gz at 50 Hz
```

In that mode (`E8_SAMPLE_MODE`) the app scores every 128-sample window (every 64 samples) and reports the activity most windows give (ties go to the alphabetically first name), as `python/demo.py` does, with the window count and every window's class. `arm/prebuilt/tinierhar_alif-e8.json` lists the sha256 of the image, of the program and of this app's own sources, and a digest of every build input. See `boards/alif-e8/README.md`.
