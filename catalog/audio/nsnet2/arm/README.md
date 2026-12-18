# NSNet2: ARM Build

Resolves the model artifact for the target (`## Building` below names the exact file it takes) and compiles a firmware that cycles:

    160 PCM samples -> 257 STFT bins -> .pte -> spectral mask -> enhanced audio

at a 10 ms hop with a 512-point (32 ms) analysis window. The STFT and iSTFT are the shared audio DSP C code primitives (radix-2 FFT + overlap-add ring buffer), so the firmware matches the Python demo to float noise. Two GRU(400) hidden states (800 floats total) persist across frames.

## Signal path

```
   mic -> ADC -> [pcm[160]] -> ring -> STFT(512) -> [mag[257]] --+--> et_method_execute -> [mask[257]]
                                                                  |
                                                  gru1_state[400] + gru2_state[400]
                      mask * STFT -> iSTFT(512) -> OLA ring -> DAC -> speaker
```

<!-- build-path: generated; do not hand-edit -->

## Building

From the repository root, this builds the DK-E8 firmware image from source:

```bash
python3 boards/alif-e8/build.py audio/nsnet2
```

The first build fetches what it needs into `boards/alif-e8/deps/`: the Arm GNU Toolchain 14.2.rel1, ExecuTorch, the CMSIS 6 and Alif Ensemble packs, CMSIS-DSP and flatc, each pinned by sha256. Later builds reuse them.

`boards/alif-e8/build.py` writes `arm/build/alif-e8/nsnet2_alif-e8.elf`, prints its sha256 and says whether it is identical to the shipped `arm/prebuilt/nsnet2_alif-e8.elf`. The image links the C sources `CMakeLists.txt` lists, in that order, with `arm/npu/nsnet2_ethosu85.pte` (the program Vela compiled for the Ethos-U85-256), the ExecuTorch runtime and the DK-E8 board support in `boards/alif-e8/firmware/`. The settings it was built with (program, memory layout, defines) are in `arm/prebuilt/nsnet2_alif-e8.json`.

`CMakeLists.txt` also builds the entry's C sources as a static library for your own firmware, which then supplies the ExecuTorch runtime and the `board_hal.h` functions (declared in `boards/alif-e8/firmware/include/`) over Alif's peripheral drivers. The board support in `boards/alif-e8/firmware/` implements them only over a buffer the host writes; it drives no microphone, camera or sensor. `boards/alif-e8/toolchain.cmake` points CMake at the fetched compiler. From the repository root:

```bash
cmake -S catalog/audio/nsnet2/arm -B /tmp/nsnet2-lib -DCMAKE_TOOLCHAIN_FILE="$PWD/boards/alif-e8/toolchain.cmake"
cmake --build /tmp/nsnet2-lib
```

The entry also ships programs for the other NPUs of the same parts; the DK-E8 image does not use them:

1. `arm/npu/nsnet2_ethosu55-128.pte`: the program Vela compiled for the Ethos-U55-128 on the Cortex-M55-HE
1. `arm/npu/nsnet2_ethosu55-256.pte`: the program Vela compiled for the Ethos-U55-256 on the Cortex-M55-HP

<!-- /build-path -->

## Prebuilt DK-E8 image

`arm/prebuilt/nsnet2_alif-e8.elf` is this app built for the DK-E8's Cortex-M55-HP with the ExecuTorch runtime and `arm/npu/nsnet2_ethosu85.pte` linked in. It runs from RAM and takes its audio from a buffer the host writes instead of the codec:

```bash
python boards/alif-e8/run.py audio/nsnet2                      # the bundled input/noisy_cafe.wav
python boards/alif-e8/run.py audio/nsnet2 my_clip.wav --out clean.wav
```

In that mode (`E8_SAMPLE_MODE`) the app reads 160-sample hops from the host buffer, then at least 512 samples of silence so the last frame is synthesised. Analysis, the network, the masked inverse STFT and the overlap-add all run on the board. The output trails the input by 480 samples (three hops to fill the first 512-sample frame); the image reports that latency and `run.py` removes it, so the WAV it writes has the input's length and alignment. The image uses the `full8` memory layout. `arm/prebuilt/nsnet2_alif-e8.json` lists the sha256 of the image, of the program and of this app's own sources, and a digest of every build input. See `boards/alif-e8/README.md`.
