# EfficientAT MN04: Arm application

`app.c` tags a 2 s window of 32 kHz mono audio every second (`EFFICIENTAT_HOP_SAMPLES`, 32,000 samples by default), reading from the `board_hal.h` audio input (a PDM microphone on a product, through Alif's drivers; a host-written buffer in the DK-E8 image), and repeats in a loop.

1. `board_audio_read` fills the 64,000-sample window once, then reads one hop of new samples per call into a window that slides by a hop.
2. `efficientat_compute_mel` computes the 128-band log-mel spectrogram on the Cortex-M55, the front end the checkpoint was trained on: pre-emphasis 0.97, a centred 1024-point FFT (CMSIS-DSP `arm_rfft_fast_f32`) of an 800-sample symmetric Hann window at a 320-sample hop, 128 Kaldi mel triangles over 0 to 15 kHz, natural log at eps 1e-5, scaled `(log_mel + 4.5) / 5` as upstream. 64,000 samples give exactly the program's 200 frames. After the first window `efficientat_compute_mel_shift` moves the 97 frames the two windows share and computes the other 103; the result is the same.
3. The program takes one `[1, 1, 128, 200]` float tensor and returns 527 logits, one per AudioSet class in the order of `weights/audioset_labels.csv`.
4. `efficientat_postprocess` applies the sigmoid and picks the top five tags, which the app prints over UART.

`efficientat_mel.c` holds the window and the mel triangles as constant tables, the same ones `python/features.py` computes the reference feature with.

<!-- build-path: generated; do not hand-edit -->

## Building

From the repository root, this builds the DK-E8 firmware image from source:

```bash
python3 boards/alif-e8/build.py audio/efficientat-mn04
```

The first build fetches what it needs into `boards/alif-e8/deps/`: the Arm GNU Toolchain 14.2.rel1, ExecuTorch, the CMSIS 6 and Alif Ensemble packs, CMSIS-DSP and flatc, each pinned by sha256. Later builds reuse them.

`boards/alif-e8/build.py` writes `arm/build/alif-e8/efficientat-mn04_alif-e8.elf`, prints its sha256 and says whether it is identical to the shipped `arm/prebuilt/efficientat-mn04_alif-e8.elf`. The image links the C sources `CMakeLists.txt` lists, in that order, with `arm/npu/efficientat-mn04_ethosu85.pte` (the program Vela compiled for the Ethos-U85-256), the ExecuTorch runtime and the DK-E8 board support in `boards/alif-e8/firmware/`. The settings it was built with (program, memory layout, defines) are in `arm/prebuilt/efficientat-mn04_alif-e8.json`.

`CMakeLists.txt` also builds the entry's C sources as a static library for your own firmware, which then supplies the ExecuTorch runtime and the `board_hal.h` functions (declared in `boards/alif-e8/firmware/include/`) over Alif's peripheral drivers. The board support in `boards/alif-e8/firmware/` implements them only over a buffer the host writes; it drives no microphone, camera or sensor. `boards/alif-e8/toolchain.cmake` points CMake at the fetched compiler. From the repository root:

```bash
cmake -S catalog/audio/efficientat-mn04/arm -B /tmp/efficientat-mn04-lib -DCMAKE_TOOLCHAIN_FILE="$PWD/boards/alif-e8/toolchain.cmake"
cmake --build /tmp/efficientat-mn04-lib
```

The entry also ships programs for the other NPUs of the same parts; the DK-E8 image does not use them:

1. `arm/npu/efficientat-mn04_ethosu55-128.pte`: the program Vela compiled for the Ethos-U55-128 on the Cortex-M55-HE
1. `arm/npu/efficientat-mn04_ethosu55-256.pte`: the program Vela compiled for the Ethos-U55-256 on the Cortex-M55-HP

<!-- /build-path -->

## Prebuilt DK-E8 image

`arm/prebuilt/efficientat-mn04_alif-e8.elf` is this app built for the DK-E8's Cortex-M55-HP with the ExecuTorch runtime and `arm/npu/efficientat-mn04_ethosu85.pte` linked in. It runs from RAM and takes its audio from a buffer the host writes instead of the PDM mic. It uses the `full8` memory layout, so it needs a DK-E8 whose boot configuration powers SRAM1:

```bash
python boards/alif-e8/run.py audio/efficientat-mn04                  # the bundled input/event_dog_32k.wav
python boards/alif-e8/run.py audio/efficientat-mn04 my_clip.wav      # 32 kHz mono 16-bit WAV
```

In that mode (`E8_SAMPLE_MODE`) the app tags a 2 s window every second and reports the first window's top-5 AudioSet class indices and scores (`answer` is the top-1 index; `weights/audioset_labels.csv` names it). `arm/prebuilt/efficientat-mn04_alif-e8.json` lists the sha256 of the image, of the program and of this app's own sources, and a digest of every build input. See `boards/alif-e8/README.md`.
