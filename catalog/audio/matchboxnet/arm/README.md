# MatchboxNet: ARM Build

Takes 1 s of audio from the `board_hal.h` audio input (a PDM microphone on a product, through Alif's drivers; a host-written buffer in the DK-E8 image), computes a 64-band log-mel spectrogram on-chip, runs the MatchboxNet-3x2x64 classifier, and prints the top-1 keyword over UART. Repeats on the next 1 s block; consecutive blocks do not overlap.

## Per call

- Input `[1, 64, 128]` float32: the 64-band log-mel of 1 s at 16 kHz (512-point FFT, 320-sample hop), 49 real frames padded on the time axis to 128 with the `log(1e-10)` empty-energy floor. `matchboxnet_mel.c` computes it.
- Output `[1, 12]`: one score per class, in the order yes, no, up, down, left, right, on, off, stop, go, unknown, silence. The Cortex-M55 reports the top class and its score.

<!-- build-path: generated; do not hand-edit -->

## Building

From the repository root, this builds the DK-E8 firmware image from source:

```bash
python3 boards/alif-e8/build.py audio/matchboxnet
```

The first build fetches what it needs into `boards/alif-e8/deps/`: the Arm GNU Toolchain 14.2.rel1, ExecuTorch, the CMSIS 6 and Alif Ensemble packs, CMSIS-DSP and flatc, each pinned by sha256. Later builds reuse them.

`boards/alif-e8/build.py` writes `arm/build/alif-e8/matchboxnet_alif-e8.elf`, prints its sha256 and says whether it is identical to the shipped `arm/prebuilt/matchboxnet_alif-e8.elf`. The image links the C sources `CMakeLists.txt` lists, in that order, with `arm/npu/matchboxnet_ethosu85.pte` (the program Vela compiled for the Ethos-U85-256), the ExecuTorch runtime and the DK-E8 board support in `boards/alif-e8/firmware/`. The settings it was built with (program, memory layout, defines) are in `arm/prebuilt/matchboxnet_alif-e8.json`.

`CMakeLists.txt` also builds the entry's C sources as a static library for your own firmware, which then supplies the ExecuTorch runtime and the `board_hal.h` functions (declared in `boards/alif-e8/firmware/include/`) over Alif's peripheral drivers. The board support in `boards/alif-e8/firmware/` implements them only over a buffer the host writes; it drives no microphone, camera or sensor. `boards/alif-e8/toolchain.cmake` points CMake at the fetched compiler. From the repository root:

```bash
cmake -S catalog/audio/matchboxnet/arm -B /tmp/matchboxnet-lib -DCMAKE_TOOLCHAIN_FILE="$PWD/boards/alif-e8/toolchain.cmake"
cmake --build /tmp/matchboxnet-lib
```

The entry also ships programs for the other NPUs of the same parts; the DK-E8 image does not use them:

1. `arm/npu/matchboxnet_ethosu55-128.pte`: the program Vela compiled for the Ethos-U55-128 on the Cortex-M55-HE
1. `arm/npu/matchboxnet_ethosu55-256.pte`: the program Vela compiled for the Ethos-U55-256 on the Cortex-M55-HP

<!-- /build-path -->

## Prebuilt DK-E8 image

`arm/prebuilt/matchboxnet_alif-e8.elf` is this app built for the DK-E8's Cortex-M55-HP with the ExecuTorch runtime and `arm/npu/matchboxnet_ethosu85.pte` linked in. It runs from RAM and takes its audio from a buffer the host writes instead of the PDM mic:

```bash
python boards/alif-e8/run.py audio/matchboxnet                  # the bundled input/real_yes.wav
python boards/alif-e8/run.py audio/matchboxnet my_clip.wav      # 16 kHz mono 16-bit WAV
```

In that mode (`E8_SAMPLE_MODE`) the app scores every 1 s window and reports the first window's keyword and confidence, the second of audio the laptop demo classifies. `arm/prebuilt/matchboxnet_alif-e8.json` lists the sha256 of the image, of the program and of this app's own sources, and a digest of every build input. See `boards/alif-e8/README.md`.
