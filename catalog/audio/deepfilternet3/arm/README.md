# DeepFilterNet3: ARM Build

```bash
python3 boards/alif-e8/build.py audio/deepfilternet3   # from the repository root
```

Takes the int8 Ethos-U85 program from `arm/npu/` and builds the DK-E8 image; `## Building` has the steps. The STFT, ERB filter bank, feature normalisation, deep-filter convolution and iSTFT stay in C (`pre_post.c`, `dfn3_stft.c`), on the 960-point grid the Python path uses.

The target is `alif-e8` (the Alif DK-E8, Ensemble E8; Ethos-U85 program). `arm/prebuilt/deepfilternet3-xnnpack.pte` is the same network in fp32 for the Cortex-M55 alone; no image here is built around it.

## Streaming pipeline (per 10 ms hop)

| stage | where | cost |
|---|---|---|
| board read | I2S codec | DMA-driven |
| STFT (960-pt, Vorbis window) | C | not measured |
| ERB matmul + feature normalise | C + Helium | not measured |
| pack IFM: features at their gains, state copied from the last OFM | C | 2720 floats |
| network (encoder, ERB-mask decoder, deep-filter decoder) | Ethos-U85 | one program call; the measured time is in `performance.yaml` |
| unpack OFM: mask, 5-tap coefficients, state | C | 3489 floats |
| ERB mask apply + 5-tap deep filter | C + Helium | not measured |
| iSTFT + OLA | C | not measured |
| board write | I2S codec | DMA-driven |

The program call includes the int8 quantize on the way in and the dequantize on the way out on the Cortex-M55; the DSP stages around it run on the Cortex-M55 and have not been timed on the part.

## Why hybrid DSP+NN

DFN3's full graph mixes complex-valued ops (complex STFT, complex deep-filter convolution) with a conventional convolutional + recurrent core. ExecuTorch edge dialect does not ingest complex tensors, and `libdf` (the Rust DSP crate the model ships with) has no export path. The pipeline is factored:

```
+---------- DSP (C) ----------+  +--- NN (.pte) ---+  +---- DSP (C) ----+
 STFT -> ERB + feat + unit-norm ->> enc -> erb_dec ->> ERB mask apply
                                  +-> df_dec --+                        \
                                                +-> deep filter -> iSTFT -> audio
```

The C stages do libdf's arithmetic, so for the same input the features and the enhanced audio match the Python path to float rounding:

- `dfn3_stft_analysis` / `dfn3_stft_synthesis` (`dfn3_stft.c`): libdf's STFT, a 960-point mixed-radix FFT (4 x 4 x 4 x 3 x 5) with its Vorbis window and scaling, and a 50 % overlap-add. The window and twiddles are generated tables in `dfn3_stft_tables.c`.
- `audio_erb_apply_power` (shared audio DSP C code): the 32 ERB band means of the power spectrum, with the bank in `dfn3_erb_weights.c` built from the band widths libdf derives from the model's `config.ini`.

The other DFN3-specific DSP is the 5-tap complex FIR in `pre_post.c::dfn3_deep_filter`. It carries 5 frames of history in the first 96 FFT bins and convolves against the coefficients the NN emits each hop.

## The program boundary

One flat input and one flat output per hop. `pre_post.h` holds the offsets (`DFN3_IFM_*`, `DFN3_OFM_*`) and the packing gains (`DFN3_GAIN_*`); `app.c` packs this hop's 32 ERB and 192 spectral features into the input beside the 2496 state values the last call returned, runs the program, and reads the 32-band gain, the 960 deep-filter coefficients and the local SNR out of the output. The five state slices are contiguous and in the same order on both sides, so the state copy is one `memcpy`. The int8 and fp32 programs share this layout.

## Delay

The enhanced output lags the input by 1440 samples (30 ms) at 48 kHz: n_fft - hop = 480 samples of analysis delay plus the two hops of lookahead the network's output sits behind (`DFN3_ALGO_DELAY` in `pre_post.h`).

<!-- build-path: generated; do not hand-edit -->

## Building

From the repository root, this builds the DK-E8 firmware image from source:

```bash
python3 boards/alif-e8/build.py audio/deepfilternet3
```

The first build fetches what it needs into `boards/alif-e8/deps/`: the Arm GNU Toolchain 14.2.rel1, ExecuTorch, the CMSIS 6 and Alif Ensemble packs, CMSIS-DSP and flatc, each pinned by sha256. Later builds reuse them.

`boards/alif-e8/build.py` writes `arm/build/alif-e8/deepfilternet3_alif-e8.elf`, prints its sha256 and says whether it is identical to the shipped `arm/prebuilt/deepfilternet3_alif-e8.elf`. The image links the C sources `CMakeLists.txt` lists, in that order, with `arm/npu/deepfilternet3_ethosu85.pte` (the program Vela compiled for the Ethos-U85-256), the ExecuTorch runtime and the DK-E8 board support in `boards/alif-e8/firmware/`. The settings it was built with (program, memory layout, defines) are in `arm/prebuilt/deepfilternet3_alif-e8.json`.

`CMakeLists.txt` also builds the entry's C sources as a static library for your own firmware, which then supplies the ExecuTorch runtime and the `board_hal.h` functions (declared in `boards/alif-e8/firmware/include/`) over Alif's peripheral drivers. The board support in `boards/alif-e8/firmware/` implements them only over a buffer the host writes; it drives no microphone, camera or sensor. `boards/alif-e8/toolchain.cmake` points CMake at the fetched compiler. From the repository root:

```bash
cmake -S catalog/audio/deepfilternet3/arm -B /tmp/deepfilternet3-lib -DCMAKE_TOOLCHAIN_FILE="$PWD/boards/alif-e8/toolchain.cmake"
cmake --build /tmp/deepfilternet3-lib
```

<!-- /build-path -->

## Prebuilt DK-E8 image

`arm/prebuilt/deepfilternet3_alif-e8.elf` is this app built for the DK-E8's Cortex-M55-HP with the ExecuTorch runtime and `arm/npu/deepfilternet3_ethosu85.pte` linked in. It runs from RAM and takes its audio from a buffer the host writes instead of the codec:

```bash
python boards/alif-e8/run.py audio/deepfilternet3 # the bundled input/speech_noisy_48k.wav
python boards/alif-e8/run.py audio/deepfilternet3 my_clip.wav --out clean.wav  # 48 kHz mono
```

In that mode (`E8_SAMPLE_MODE`) the app runs the whole clip hop by hop (10 ms hops) through the same STFT, ERB features, network, mask, deep filter and synthesis as on the codec path, and writes the enhanced 48 kHz clip to a buffer the host reads, with the pipeline's latency removed so it lines up with the input. The longest clip that fits is in the table in `boards/alif-e8/README.md`. The result line carries the hop count and the last hop's local SNR estimate. The C front end and synthesis compute what libdf computes for `python/demo.py`, so the board's output differs from the Python path's through the int8 program alone. The image runs only on a DK-E8 whose SRAM1 is powered (`full8` layout). `arm/prebuilt/deepfilternet3_alif-e8.json` lists the sha256 of the image, of the program and of this app's own sources, and a digest of every build input. See `boards/alif-e8/README.md`.
