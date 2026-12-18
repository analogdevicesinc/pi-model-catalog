# Pitch-CNN: Arm application

`app.c` scores one 64 ms window per call, sliding over the clip at a 160-sample (10 ms) hop:

1. 1024 samples of 16 kHz mono audio are scaled to [-1, 1], and `pitch_cnn_normalize_frame` mean-centres the window and divides it by its unbiased standard deviation on the Cortex-M55.
2. The program takes the `[1, 1024]` float window and returns `[1, 360]` pitch-bin activations in [0, 1], bin k at 1997.379 + 20k cents above 10 Hz.
3. `pitch_cnn_decode` takes the peak bin above 50 Hz, averages the cents of that bin and the four either side weighted by activation, and converts to Hz. The peak activation is the confidence; below 0.4 the window is unvoiced and reports 0 Hz.

The model holds no state between windows. In sample mode the app reports every window's F0 and the median over the voiced windows.

<!-- build-path: generated; do not hand-edit -->

## Building

From the repository root, this builds the DK-E8 firmware image from source:

```bash
python3 boards/alif-e8/build.py audio/pitch-cnn
```

The first build fetches what it needs into `boards/alif-e8/deps/`: the Arm GNU Toolchain 14.2.rel1, ExecuTorch, the CMSIS 6 and Alif Ensemble packs, CMSIS-DSP and flatc, each pinned by sha256. Later builds reuse them.

`boards/alif-e8/build.py` writes `arm/build/alif-e8/pitch-cnn_alif-e8.elf`, prints its sha256 and says whether it is identical to the shipped `arm/prebuilt/pitch-cnn_alif-e8.elf`. The image links the C sources `CMakeLists.txt` lists, in that order, with `arm/npu/pitch-cnn_ethosu85.pte` (the program Vela compiled for the Ethos-U85-256), the ExecuTorch runtime and the DK-E8 board support in `boards/alif-e8/firmware/`. The settings it was built with (program, memory layout, defines) are in `arm/prebuilt/pitch-cnn_alif-e8.json`.

`CMakeLists.txt` also builds the entry's C sources as a static library for your own firmware, which then supplies the ExecuTorch runtime and the `board_hal.h` functions (declared in `boards/alif-e8/firmware/include/`) over Alif's peripheral drivers. The board support in `boards/alif-e8/firmware/` implements them only over a buffer the host writes; it drives no microphone, camera or sensor. `boards/alif-e8/toolchain.cmake` points CMake at the fetched compiler. From the repository root:

```bash
cmake -S catalog/audio/pitch-cnn/arm -B /tmp/pitch-cnn-lib -DCMAKE_TOOLCHAIN_FILE="$PWD/boards/alif-e8/toolchain.cmake"
cmake --build /tmp/pitch-cnn-lib
```

The entry also ships programs for the other NPUs of the same parts; the DK-E8 image does not use them:

1. `arm/npu/pitch-cnn_ethosu55-128.pte`: the program Vela compiled for the Ethos-U55-128 on the Cortex-M55-HE
1. `arm/npu/pitch-cnn_ethosu55-256.pte`: the program Vela compiled for the Ethos-U55-256 on the Cortex-M55-HP

<!-- /build-path -->

## Prebuilt DK-E8 image

`arm/prebuilt/pitch-cnn_alif-e8.elf` is this app built for the DK-E8's Cortex-M55-HP with the ExecuTorch runtime and `arm/npu/pitch-cnn_ethosu85.pte` linked in. It runs from RAM and takes its audio from a buffer the host writes instead of the microphone:

```bash
python boards/alif-e8/run.py audio/pitch-cnn   # the bundled input/pitch_tone.wav
python boards/alif-e8/run.py audio/pitch-cnn my_clip.wav      # 16 kHz mono
```

In that mode (`E8_SAMPLE_MODE`) the app frames the clip into 1,024-sample windows every 160 samples, runs the network on each and reports the median F0 in Hz over the voiced frames, the voiced and total frame counts, and every frame's F0 (0 below the voicing threshold) as an output vector. The longest clip that fits is in the table in `boards/alif-e8/README.md`. `arm/prebuilt/pitch-cnn_alif-e8.json` lists the sha256 of the image, of the program and of this app's own sources, and a digest of every build input. See `boards/alif-e8/README.md`.
