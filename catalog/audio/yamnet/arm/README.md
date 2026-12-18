# YAMNet - ARM Build

```bash
python3 boards/alif-e8/build.py audio/yamnet   # from the repository root; DK-E8, Alif Ensemble E8: the Ethos-U85 program in npu/
```

`alif-e8` takes `npu/yamnet_ethosu85.pte`, the whole network on the Ethos-U85 with 16-bit activations and 8-bit weights; `npu/yamnet_ethosu85_manifest.json` gives its sizes and operator placement. `prebuilt/yamnet-xnnpack.pte` is the same network in fp32 for the Cortex-M55 alone; no image here is built around it. On device the app reads 16 kHz mono microphone PCM in 10 ms blocks. `frontend.c` computes one log-mel frame per block (periodic Hann, 512-point FFT from the shared audio DSP C code, 64 HTK mel bins over 125-7500 Hz, log(x + 0.001)) and hands a 96 x 64 patch to the program every 48 frames (0.48 s), the first after 0.98 s. The program returns logits[521] and embedding[1024]; `pre_post.c` applies the sigmoid and `ym_topk` scans for the top 3 AudioSet tags.

Both programs are built from `weights/yamnet.safetensors`. The Ethos-U85 program is calibrated on 512 patches of FSD50K development clips licensed CC0 or CC BY.

<!-- build-path: generated; do not hand-edit -->

## Building

From the repository root, this builds the DK-E8 firmware image from source:

```bash
python3 boards/alif-e8/build.py audio/yamnet
```

The first build fetches what it needs into `boards/alif-e8/deps/`: the Arm GNU Toolchain 14.2.rel1, ExecuTorch, the CMSIS 6 and Alif Ensemble packs, CMSIS-DSP and flatc, each pinned by sha256. Later builds reuse them.

`boards/alif-e8/build.py` writes `arm/build/alif-e8/yamnet_alif-e8.elf`, prints its sha256 and says whether it is identical to the shipped `arm/prebuilt/yamnet_alif-e8.elf`. The image links the C sources `CMakeLists.txt` lists, in that order, with `arm/npu/yamnet_ethosu85.pte` (the program Vela compiled for the Ethos-U85-256), the ExecuTorch runtime and the DK-E8 board support in `boards/alif-e8/firmware/`. The settings it was built with (program, memory layout, defines) are in `arm/prebuilt/yamnet_alif-e8.json`.

`CMakeLists.txt` also builds the entry's C sources as a static library for your own firmware, which then supplies the ExecuTorch runtime and the `board_hal.h` functions (declared in `boards/alif-e8/firmware/include/`) over Alif's peripheral drivers. The board support in `boards/alif-e8/firmware/` implements them only over a buffer the host writes; it drives no microphone, camera or sensor. `boards/alif-e8/toolchain.cmake` points CMake at the fetched compiler. From the repository root:

```bash
cmake -S catalog/audio/yamnet/arm -B /tmp/yamnet-lib -DCMAKE_TOOLCHAIN_FILE="$PWD/boards/alif-e8/toolchain.cmake"
cmake --build /tmp/yamnet-lib
```

<!-- /build-path -->

## Prebuilt DK-E8 image

`arm/prebuilt/yamnet_alif-e8.elf` is this app built for the DK-E8's Cortex-M55-HP with the ExecuTorch runtime and `arm/npu/yamnet_ethosu85.pte` linked in. It runs from RAM and takes its audio from a buffer the host writes instead of the microphone:

```bash
python boards/alif-e8/run.py audio/yamnet      # the bundled input/music_16k.wav
python boards/alif-e8/run.py audio/yamnet my_clip.wav      # 16 kHz mono
```

In that mode (`E8_SAMPLE_MODE`) the app computes 0.96 s log-mel patches every 0.48 s in C, runs the network on each and reports the AudioSet class index ranked first over the clip (names in `weights/yamnet_class_map.csv`), its share of the summed scores, the top 3, and the mean 1024-value embedding as an output vector. The image runs only on a DK-E8 whose SRAM1 is powered (`full8` layout). `arm/prebuilt/yamnet_alif-e8.json` lists the sha256 of the image, of the program and of this app's own sources, and a digest of every build input. See `boards/alif-e8/README.md`.
