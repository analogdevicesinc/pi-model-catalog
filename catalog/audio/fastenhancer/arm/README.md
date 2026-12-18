# FastEnhancer-S: ARM build

The firmware makes one program call per 256-sample hop at 16 kHz:

    board_read_audio_hop(in, 256)
    fastenhancer_pre_step    periodic Hann over the previous hop and this one, rFFT,
                             Nyquist bin dropped, X * |X|^(0.3 - 1): 256 bins of (re, im)
    input  [1, 5696]         spectrum[512] | GRU state 0 [1728] | state 1 | state 2
    et_method_execute
    output [1, 5696]         complex mask[512] | next state 0 | state 1 | state 2
    fastenhancer_post_step   mask applied, magnitude re-expanded, irFFT, synthesis
                             window, overlap-add
    board_write_audio_hop(out, 256), one hop (16 ms) behind the input

`app.c` copies the three state slices of each output into the input of the next hop, so the recurrence is a copy in the loop and the whole network sits in one delegated partition. `pre_post.c` is built on the shared STFT in the shared audio DSP C code.

## Programs

`npu/fastenhancer_ethosu85.pte` is the int8 program for the Ethos-U85-256 of the Alif Ensemble E4 / E6 / E8. The whole graph runs on the NPU; the Cortex-M55 runs only the input quantize and the output dequantize inside the call. Weights, command stream and working memory are held in on-chip SRAM (`Sram_Only`); `npu/fastenhancer_ethosu85_manifest.json` lists the sizes, the operator placement and the digest of the weights the program was exported from.

There is no Ethos-U55 program. Each attention block multiplies two activation matrices, and that product has no Ethos-U55 form that both runs and fits in the 16 ms hop.

## Output against the Python path

The program is int8 and `python/demo.py` runs fp32, so the samples do not match exactly. `performance.yaml` holds the int8 graph's scores beside fp32's.

The UART prints `fastenhancer app`, then `ready hop=256 sr=16000 bins=256` once the STFT context is set up, and `exec err` for any hop whose program call fails; that hop is written out as silence.

<!-- build-path: generated; do not hand-edit -->

## Building

From the repository root, this builds the DK-E8 firmware image from source:

```bash
python3 boards/alif-e8/build.py audio/fastenhancer
```

The first build fetches what it needs into `boards/alif-e8/deps/`: the Arm GNU Toolchain 14.2.rel1, ExecuTorch, the CMSIS 6 and Alif Ensemble packs, CMSIS-DSP and flatc, each pinned by sha256. Later builds reuse them.

`boards/alif-e8/build.py` writes `arm/build/alif-e8/fastenhancer_alif-e8.elf`, prints its sha256 and says whether it is identical to the shipped `arm/prebuilt/fastenhancer_alif-e8.elf`. The image links the C sources `CMakeLists.txt` lists, in that order, with `arm/npu/fastenhancer_ethosu85.pte` (the program Vela compiled for the Ethos-U85-256), the ExecuTorch runtime and the DK-E8 board support in `boards/alif-e8/firmware/`. The settings it was built with (program, memory layout, defines) are in `arm/prebuilt/fastenhancer_alif-e8.json`.

`CMakeLists.txt` also builds the entry's C sources as a static library for your own firmware, which then supplies the ExecuTorch runtime and the `board_hal.h` functions (declared in `boards/alif-e8/firmware/include/`) over Alif's peripheral drivers. The board support in `boards/alif-e8/firmware/` implements them only over a buffer the host writes; it drives no microphone, camera or sensor. `boards/alif-e8/toolchain.cmake` points CMake at the fetched compiler. From the repository root:

```bash
cmake -S catalog/audio/fastenhancer/arm -B /tmp/fastenhancer-lib -DCMAKE_TOOLCHAIN_FILE="$PWD/boards/alif-e8/toolchain.cmake"
cmake --build /tmp/fastenhancer-lib
```

<!-- /build-path -->

## Prebuilt DK-E8 image

`arm/prebuilt/fastenhancer_alif-e8.elf` is this app built for the DK-E8's Cortex-M55-HP with the ExecuTorch runtime and `arm/npu/fastenhancer_ethosu85.pte` linked in. It runs from RAM and takes its audio from a buffer the host writes instead of the codec:

```bash
python boards/alif-e8/run.py audio/fastenhancer                      # the bundled input/noisy_p232_013.wav
python boards/alif-e8/run.py audio/fastenhancer my_clip.wav --out out.wav
```

In that mode (`E8_SAMPLE_MODE`) the app runs the clip hop by hop exactly as it does on the codec path and writes the enhanced audio to a buffer the host reads, with the one-hop synthesis latency removed so it lines up with the input. The longest clip that fits is in the table in `boards/alif-e8/README.md`. `arm/prebuilt/fastenhancer_alif-e8.json` lists the sha256 of the image, of the program and of this app's own sources, and a digest of every build input. See `boards/alif-e8/README.md`.
