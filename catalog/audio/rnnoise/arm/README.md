# RNNoise: ARM build

```bash
python3 boards/alif-e8/build.py audio/rnnoise   # from the repository root
```

Builds a firmware that runs the whole suppressor at a 10 ms frame rate on 48 kHz mono audio:

    mic -> [pcm 480] -> rnnoise_frame_analyse -> [feat 65]
                                                  |
             three-frame window + conv2 history + three GRU states -> ifm[1603]
                                                  |
                                          et_method_execute
                                                  |
               ofm[1441] = gains[32] | vad | conv2_hist | gru1 | gru2 | gru3
                                                  |
                       rnnoise_frame_apply -> rnnoise_frame_synthesise -> [pcm 480] -> speaker

`alif-e8` takes the Ethos-U85 program in `arm/npu/`, which runs the whole network on the NPU, one call per 10 ms hop. No Ethos-U55 program ships, so the Ethos-U55-256 and Ethos-U55-128 of these parts have no NPU path for this entry.

## What runs where

Everything either side of the network runs on the Cortex-M55 in fp32, from `rnnoise_dsp.c`: the DC blocker, the 960-point analysis transform, the 32 band energies, the pitch estimator, the two DCTs, the comb filter, the gain interpolation, the inverse transform and the overlap-add. That file is portable C99 with no ARM intrinsics and no allocation.

Per 10 ms frame the M55 side runs three 960-point transforms and a pitch search over 768 lags, and carries its stream state (overlap buffers, pitch history, the spectra held back one hop) from one call to the next beside the program input the network reads back; `artifacts.yaml` gives the total as `app.state_bytes`. The network runs on the Ethos-U85 as one program: both convolutions, the three GRUs and both heads, with only the input quantize and the output dequantize on the M55.

Each convolution runs once per hop over its own three-frame history. `pre_post.c` keeps the last three feature frames in the input tensor, each feature multiplied by the power of two in `rnnoise_npu.h` so that features and states share the program's one input scale. Conv1's output for the two previous hops and the three GRU states are inputs to the program as well as outputs. A graph cannot hold a cycle, so the recurrence is one copy in `pre_post.c`: the state slice of the output tensor, everything after the VAD, goes straight back into the state slice of the input tensor. Without that the network would restart from a zero state every hop and estimate the noise floor from 50 ms of context and nothing else. A fresh stream starts the conv1 history at `rnnoise_conv1_rest`, conv1's response to zero features.

A frame whose total band energy falls below the silence threshold skips the program entirely. Its features carry no information, and running the network on them would drag the recurrent state through the pause; the audio passes through and the states are held.

## Sample scale

The DSP works in int16 units: the band energies, the silence threshold in `rnnoise_dsp.h` and the feature the published weights consume are all on that scale, and so is `python/demo.py`. `board_read_audio_hop` hands a normalized float hop, so `app.c` multiplies by 32767 on the way in and divides by it on the way to `board_write_audio_hop`. A codec that already delivers int16 units needs neither line; what a port must not do is feed the front end one scale while the threshold is written for the other.

## Latency

Output lags input by two hops, 20 ms. One hop is the overlap-add. The other is the algorithm: a frame's gains are chosen after that frame's own spectrum has been observed, so they are applied to the frame before it.

## Flash

The prebuilt image and the one `boards/alif-e8/build.py` writes run from RAM through `boards/alif-e8/run.py` and need no flashing. To keep an image in MRAM, the Alif Security Toolkit (SETOOLS) writes it over the board's SE UART: `$SETOOLS/build/config/app-cfg.json` lists the image with its load address and the core that boots it, and `tools-config` selects the serial port once per board.

<!-- build-path: generated; do not hand-edit -->

## Building

From the repository root, this builds the DK-E8 firmware image from source:

```bash
python3 boards/alif-e8/build.py audio/rnnoise
```

The first build fetches what it needs into `boards/alif-e8/deps/`: the Arm GNU Toolchain 14.2.rel1, ExecuTorch, the CMSIS 6 and Alif Ensemble packs, CMSIS-DSP and flatc, each pinned by sha256. Later builds reuse them.

`boards/alif-e8/build.py` writes `arm/build/alif-e8/rnnoise_alif-e8.elf`, prints its sha256 and says whether it is identical to the shipped `arm/prebuilt/rnnoise_alif-e8.elf`. The image links the C sources `CMakeLists.txt` lists, in that order, with `arm/npu/rnnoise_ethosu85.pte` (the program Vela compiled for the Ethos-U85-256), the ExecuTorch runtime and the DK-E8 board support in `boards/alif-e8/firmware/`. The settings it was built with (program, memory layout, defines) are in `arm/prebuilt/rnnoise_alif-e8.json`.

`CMakeLists.txt` also builds the entry's C sources as a static library for your own firmware, which then supplies the ExecuTorch runtime and the `board_hal.h` functions (declared in `boards/alif-e8/firmware/include/`) over Alif's peripheral drivers. The board support in `boards/alif-e8/firmware/` implements them only over a buffer the host writes; it drives no microphone, camera or sensor. `boards/alif-e8/toolchain.cmake` points CMake at the fetched compiler. From the repository root:

```bash
cmake -S catalog/audio/rnnoise/arm -B /tmp/rnnoise-lib -DCMAKE_TOOLCHAIN_FILE="$PWD/boards/alif-e8/toolchain.cmake"
cmake --build /tmp/rnnoise-lib
```

<!-- /build-path -->

## Prebuilt DK-E8 image

`arm/prebuilt/rnnoise_alif-e8.elf` is this app built for the DK-E8's Cortex-M55-HP with the ExecuTorch runtime and `arm/npu/rnnoise_ethosu85.pte` linked in. It runs from RAM and takes its audio from a buffer the host writes instead of the codec:

```bash
python boards/alif-e8/run.py audio/rnnoise                      # the bundled input/noisy_48k.wav
python boards/alif-e8/run.py audio/rnnoise my_clip.wav --out clean.wav
```

In that mode (`E8_SAMPLE_MODE`) the app reads 480-sample frames of 48 kHz audio from the host buffer. The feature extraction, the network, the band gains and the synthesis all run on the board, on the same frame grid as `python/demo.py`, and the clip comes back with the input's length. The image uses the `full8` memory layout. `arm/prebuilt/rnnoise_alif-e8.json` lists the sha256 of the image, of the program and of this app's own sources, and a digest of every build input. See `boards/alif-e8/README.md`.
