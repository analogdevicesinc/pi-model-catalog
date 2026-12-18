# Speech-Intent-Micro: ARM Build

`app.c` classifies one 1.6 s window per call, 25,600 samples at 16 kHz:

1. `intent_capture_window` reads the window: microphone samples on a board with a microphone, the clip the host wrote in the DK-E8 image.
2. `intent_speech_modulation` scores the 2.5 to 11.9 Hz modulation of the window's log energy envelope on the Cortex-M55. Below `INTENT_GATE_THRESHOLD` the app reports `no command` and does not run the model.
3. `intent_compute_mfcc` computes 13 MFCCs over 50 frames (512-point FFT, hop 512, 40 Slaney mel bands) on the Cortex-M55.
4. The program takes one `[1, 1, 13, 50]` float tensor and returns three logit vectors: action (4), object (5) and location (4).
5. `intent_postprocess` takes the top word of each head and its softmax confidence.

```
   audio[25600] -> speech gate --no--> "no command"
                       |
                      yes
                       v
                 MFCC [13 x 50] -> program -> action[4], object[5], location[4]
                                                      |
                                                      v
                                       argmax + softmax per head -> triple
```

<!-- build-path: generated; do not hand-edit -->

## Building

From the repository root, this builds the DK-E8 firmware image from source:

```bash
python3 boards/alif-e8/build.py audio/speech-intent-micro
```

The first build fetches what it needs into `boards/alif-e8/deps/`: the Arm GNU Toolchain 14.2.rel1, ExecuTorch, the CMSIS 6 and Alif Ensemble packs, CMSIS-DSP and flatc, each pinned by sha256. Later builds reuse them.

`boards/alif-e8/build.py` writes `arm/build/alif-e8/speech-intent-micro_alif-e8.elf`, prints its sha256 and says whether it is identical to the shipped `arm/prebuilt/speech-intent-micro_alif-e8.elf`. The image links the C sources `CMakeLists.txt` lists, in that order, with `arm/npu/speech-intent-micro_ethosu85.pte` (the program Vela compiled for the Ethos-U85-256), the ExecuTorch runtime and the DK-E8 board support in `boards/alif-e8/firmware/`. The settings it was built with (program, memory layout, defines) are in `arm/prebuilt/speech-intent-micro_alif-e8.json`.

`CMakeLists.txt` also builds the entry's C sources as a static library for your own firmware, which then supplies the ExecuTorch runtime and the `board_hal.h` functions (declared in `boards/alif-e8/firmware/include/`) over Alif's peripheral drivers. The board support in `boards/alif-e8/firmware/` implements them only over a buffer the host writes; it drives no microphone, camera or sensor. `boards/alif-e8/toolchain.cmake` points CMake at the fetched compiler. From the repository root:

```bash
cmake -S catalog/audio/speech-intent-micro/arm -B /tmp/speech-intent-micro-lib -DCMAKE_TOOLCHAIN_FILE="$PWD/boards/alif-e8/toolchain.cmake"
cmake --build /tmp/speech-intent-micro-lib
```

The entry also ships programs for the other NPUs of the same parts; the DK-E8 image does not use them:

1. `arm/npu/speech-intent-micro_ethosu55-128.pte`: the program Vela compiled for the Ethos-U55-128 on the Cortex-M55-HE
1. `arm/npu/speech-intent-micro_ethosu55-256.pte`: the program Vela compiled for the Ethos-U55-256 on the Cortex-M55-HP

<!-- /build-path -->

## Prebuilt DK-E8 image

`arm/prebuilt/speech-intent-micro_alif-e8.elf` is this app built for the DK-E8's Cortex-M55-HP with the ExecuTorch runtime and `arm/npu/speech-intent-micro_ethosu85.pte` linked in. It runs from RAM and takes its audio from a buffer the host writes instead of the microphone:

```bash
python boards/alif-e8/run.py audio/speech-intent-micro                  # the bundled input/command.wav
python boards/alif-e8/run.py audio/speech-intent-micro my_clip.wav      # 16 kHz mono 16-bit WAV
```

In that mode (`E8_SAMPLE_MODE`) the app reads the first 1.6 s of the clip, zero padded when the clip is shorter, the window `python/demo.py` reads. The speech gate runs first; a window it turns away reports `no command` and its modulation score, and a window it passes reports the action, object and location words and each slot's softmax confidence. `arm/prebuilt/speech-intent-micro_alif-e8.json` lists the sha256 of the image, of the program and of this app's own sources, and a digest of every build input. See `boards/alif-e8/README.md`.
