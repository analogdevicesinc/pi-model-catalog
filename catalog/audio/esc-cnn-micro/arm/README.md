# ESC-CNN-Micro: ARM Build

Takes 1 s of audio from the `board_hal.h` audio input (a PDM microphone on a product, through Alif's drivers; a host-written buffer in the DK-E8 image), computes a 30-band log-mel spectrogram on-chip, runs the DS-CNN classifier, and prints the top-1 sound type over UART. Repeats in a loop.

<!-- build-path: generated; do not hand-edit -->

## Building

From the repository root, this builds the DK-E8 firmware image from source:

```bash
python3 boards/alif-e8/build.py audio/esc-cnn-micro
```

The first build fetches what it needs into `boards/alif-e8/deps/`: the Arm GNU Toolchain 14.2.rel1, ExecuTorch, the CMSIS 6 and Alif Ensemble packs, CMSIS-DSP and flatc, each pinned by sha256. Later builds reuse them.

`boards/alif-e8/build.py` writes `arm/build/alif-e8/esc-cnn-micro_alif-e8.elf`, prints its sha256 and says whether it is identical to the shipped `arm/prebuilt/esc-cnn-micro_alif-e8.elf`. The image links the C sources `CMakeLists.txt` lists, in that order, with `arm/npu/esc-cnn-micro_ethosu85.pte` (the program Vela compiled for the Ethos-U85-256), the ExecuTorch runtime and the DK-E8 board support in `boards/alif-e8/firmware/`. The settings it was built with (program, memory layout, defines) are in `arm/prebuilt/esc-cnn-micro_alif-e8.json`.

`CMakeLists.txt` also builds the entry's C sources as a static library for your own firmware, which then supplies the ExecuTorch runtime and the `board_hal.h` functions (declared in `boards/alif-e8/firmware/include/`) over Alif's peripheral drivers. The board support in `boards/alif-e8/firmware/` implements them only over a buffer the host writes; it drives no microphone, camera or sensor. `boards/alif-e8/toolchain.cmake` points CMake at the fetched compiler. From the repository root:

```bash
cmake -S catalog/audio/esc-cnn-micro/arm -B /tmp/esc-cnn-micro-lib -DCMAKE_TOOLCHAIN_FILE="$PWD/boards/alif-e8/toolchain.cmake"
cmake --build /tmp/esc-cnn-micro-lib
```

The entry also ships programs for the other NPUs of the same parts; the DK-E8 image does not use them:

1. `arm/npu/esc-cnn-micro_ethosu55-128.pte`: the program Vela compiled for the Ethos-U55-128 on the Cortex-M55-HE
1. `arm/npu/esc-cnn-micro_ethosu55-256.pte`: the program Vela compiled for the Ethos-U55-256 on the Cortex-M55-HP

`arm/cpu/esc-cnn-micro_cortexm.pte` is the same model for the Cortex-M55 alone, with no NPU: every operator runs on the CPU, the heavy ones on CMSIS-NN kernels. No firmware here is built around it; `arm/cpu/manifest.json` lists its operators and sizes.

<!-- /build-path -->

## Prebuilt DK-E8 image

`arm/prebuilt/esc-cnn-micro_alif-e8.elf` is this app built for the DK-E8's Cortex-M55-HP with the ExecuTorch runtime and `arm/npu/esc-cnn-micro_ethosu85.pte` linked in. It runs from RAM and takes its audio from a buffer the host writes instead of the PDM mic:

```bash
python boards/alif-e8/run.py audio/esc-cnn-micro                  # the bundled input/dog.wav
python boards/alif-e8/run.py audio/esc-cnn-micro my_clip.wav      # 16 kHz mono 16-bit WAV
```

In that mode (`E8_SAMPLE_MODE`) the app scores every 1 s window and reports the first window's class and confidence, the second of audio the laptop demo classifies. `arm/prebuilt/esc-cnn-micro_alif-e8.json` lists the sha256 of the image, of the program and of this app's own sources, and a digest of every build input. See `boards/alif-e8/README.md`.
