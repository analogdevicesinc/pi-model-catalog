# GTCRN: ARM Build

```bash
python3 boards/alif-e8/build.py audio/gtcrn   # from the repository root
```

`alif-e8` takes the Ethos-U85 program in `arm/npu/gtcrn_ethosu85.pte`: one 16 ms frame of the network with its temporal-conv caches and GRU states as program input and output, 16-bit activations and 8-bit weights. The STFT, magnitude, mask multiplication and inverse STFT stay in `stft.c` and `pre_post.c` on the Cortex-M55 (CMSIS-DSP, Helium).

The target is `alif-e8` (the DK-E8, Alif Ensemble E8). The Alif Ensemble E4 and E6 carry the same Ethos-U85-256 and run the same program.

## Pipeline (per 16 ms hop)

| stage | where |
|-------|-------|
| board read | `board_read_audio_hop()` (`board_hal.h`) |
| STFT (sqrt-Hann, 512-pt) and magnitude | C + Helium |
| network, one frame | Ethos-U85-256 at 400 MHz |
| carry state (18,048 values) | memcpy |
| apply mask + iSTFT | C + Helium |
| board write | `board_write_audio_hop()` (`board_hal.h`) |

The program's input and output layout is in `pre_post.h`: `[|X|, Re X, Im X]` (3 x 257) then the state in, the complex mask (2 x 257) then the new state out.

<!-- build-path: generated; do not hand-edit -->

## Building

From the repository root, this builds the DK-E8 firmware image from source:

```bash
python3 boards/alif-e8/build.py audio/gtcrn
```

The first build fetches what it needs into `boards/alif-e8/deps/`: the Arm GNU Toolchain 14.2.rel1, ExecuTorch, the CMSIS 6 and Alif Ensemble packs, CMSIS-DSP and flatc, each pinned by sha256. Later builds reuse them.

`boards/alif-e8/build.py` writes `arm/build/alif-e8/gtcrn_alif-e8.elf`, prints its sha256 and says whether it is identical to the shipped `arm/prebuilt/gtcrn_alif-e8.elf`. The image links the C sources `CMakeLists.txt` lists, in that order, with `arm/npu/gtcrn_ethosu85.pte` (the program Vela compiled for the Ethos-U85-256), the ExecuTorch runtime and the DK-E8 board support in `boards/alif-e8/firmware/`. The settings it was built with (program, memory layout, defines) are in `arm/prebuilt/gtcrn_alif-e8.json`.

`CMakeLists.txt` also builds the entry's C sources as a static library for your own firmware, which then supplies the ExecuTorch runtime and the `board_hal.h` functions (declared in `boards/alif-e8/firmware/include/`) over Alif's peripheral drivers. The board support in `boards/alif-e8/firmware/` implements them only over a buffer the host writes; it drives no microphone, camera or sensor. `boards/alif-e8/toolchain.cmake` points CMake at the fetched compiler. From the repository root:

```bash
cmake -S catalog/audio/gtcrn/arm -B /tmp/gtcrn-lib -DCMAKE_TOOLCHAIN_FILE="$PWD/boards/alif-e8/toolchain.cmake"
cmake --build /tmp/gtcrn-lib
```

<!-- /build-path -->

## Prebuilt DK-E8 image

`arm/prebuilt/gtcrn_alif-e8.elf` is this app built for the DK-E8's Cortex-M55-HP with the ExecuTorch runtime and `arm/npu/gtcrn_ethosu85.pte` linked in. It runs from RAM and takes its audio from a buffer the host writes instead of the codec:

```bash
python boards/alif-e8/run.py audio/gtcrn       # the bundled input/noisy_cafe.wav
python boards/alif-e8/run.py audio/gtcrn my_clip.wav --out clean.wav  # 16 kHz mono
```

In that mode (`E8_SAMPLE_MODE`) the app runs the whole clip hop by hop (16 ms hops) exactly as on the codec path and writes the enhanced clip to a buffer the host reads, with the output latency removed so it lines up with the input. The longest clip that fits is in the table in `boards/alif-e8/README.md`. The clip comes back as a 16 kHz WAV of the input's length, with the hop count in the result line. `arm/prebuilt/gtcrn_alif-e8.json` lists the sha256 of the image, of the program and of this app's own sources, and a digest of every build input. See `boards/alif-e8/README.md`.
