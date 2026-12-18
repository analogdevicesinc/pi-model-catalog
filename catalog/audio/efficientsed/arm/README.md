# `efficientsed`: ARM Build

`arm/npu/efficientsed_ethosu85.pte` is the Ethos-U85 program: the whole network on the NPU with 16-bit activations and 8-bit weights, reading one `(1, 1, 128, 1000)` log-mel window and returning `(1, 250, 447)` class logits. `npu/efficientsed_ethosu85_manifest.json` records its operator placement, memory and the calibration it was built from. No Ethos-U55 program ships.

What the firmware does per 10 ms and per 10 s window is laid out at the top of `app.c`. The log-mel front end, the 9-frame median filter, the threshold and the sigmoid over the program's logits all run on the Cortex-M in `pre_post.c`; the sigmoid is computed only for the event peaks and tags it prints, because thresholding the median logit against the threshold's logit gives the same events.

## Prerequisites

- ethos-u-vela 5.2.0 on `PATH` for Ethos-U targets, the compiler the shipped programs were built with

## Expected output

After flashing, the UART prints one block per 10 s window: each event as a start and end in milliseconds with its class and peak probability, then the window's top five tags. The program's 16-bit arithmetic is not fp32, so against `python demo.py` on the same audio the classes agree and an event edge can differ by one 40 ms frame.

<!-- build-path: generated; do not hand-edit -->

## Building

From the repository root, this builds the DK-E8 firmware image from source:

```bash
python3 boards/alif-e8/build.py audio/efficientsed
```

The first build fetches what it needs into `boards/alif-e8/deps/`: the Arm GNU Toolchain 14.2.rel1, ExecuTorch, the CMSIS 6 and Alif Ensemble packs, CMSIS-DSP and flatc, each pinned by sha256. Later builds reuse them.

`boards/alif-e8/build.py` writes `arm/build/alif-e8/efficientsed_alif-e8.elf`, prints its sha256 and says whether it is identical to the shipped `arm/prebuilt/efficientsed_alif-e8.elf`. The image links the C sources `CMakeLists.txt` lists, in that order, with `arm/npu/efficientsed_ethosu85.pte` (the program Vela compiled for the Ethos-U85-256), the ExecuTorch runtime and the DK-E8 board support in `boards/alif-e8/firmware/`. The settings it was built with (program, memory layout, defines) are in `arm/prebuilt/efficientsed_alif-e8.json`.

`CMakeLists.txt` also builds the entry's C sources as a static library for your own firmware, which then supplies the ExecuTorch runtime and the `board_hal.h` functions (declared in `boards/alif-e8/firmware/include/`) over Alif's peripheral drivers. The board support in `boards/alif-e8/firmware/` implements them only over a buffer the host writes; it drives no microphone, camera or sensor. `boards/alif-e8/toolchain.cmake` points CMake at the fetched compiler. From the repository root:

```bash
cmake -S catalog/audio/efficientsed/arm -B /tmp/efficientsed-lib -DCMAKE_TOOLCHAIN_FILE="$PWD/boards/alif-e8/toolchain.cmake"
cmake --build /tmp/efficientsed-lib
```

<!-- /build-path -->

## Prebuilt DK-E8 image

`arm/prebuilt/efficientsed_alif-e8.elf` is this app built for the DK-E8's Cortex-M55-HP with the ExecuTorch runtime. It runs from RAM and takes its audio from a buffer the host writes instead of the microphone:

```bash
python boards/alif-e8/run.py audio/efficientsed              # the bundled input/scene_speech_alarm_music.wav
python boards/alif-e8/run.py audio/efficientsed my_clip.wav  # 16 kHz mono WAV
```

The image keeps `arm/npu/efficientsed_ethosu85.pte` in the DevKit's external PSRAM, where the ExecuTorch runtime and the Ethos-U85 read it in place, and the on-chip SRAM holds the program's working memory. The program is compiled for that placement (Vela's `Shared_Sram` memory mode): the NPU buffers the weights it needs into its SRAM scratch rather than reading them from the PSRAM on every pass. The first run after the board powers up copies the program into the PSRAM over the J-Link; later runs find it there. The host writes the clip into SRAM and the image moves it to the PSRAM before the method is loaded, so a clip can be as long as the input room `boards/alif-e8/README.md` lists.

In that mode (`E8_SAMPLE_MODE`) the clip is read as `python/demo.py` reads it: consecutive 10 s windows, the last one zero-filled past the end of the clip, and output rows past the end of the clip dropped. The app reports the clip-level top tag, the class with the highest logit in any kept 40 ms row, and its probability, then the top five tags and every event (onset and offset in seconds, label, peak probability) as JSON output text. The image runs only on a DK-E8 whose SRAM1 is powered (`full8` layout). Its latency on the board includes the PSRAM reads, so it is slower than the same program reading its weights from on-chip memory. `arm/prebuilt/efficientsed_alif-e8.json` lists the sha256 of the image, of the program and of this app's own sources, and a digest of every build input.
