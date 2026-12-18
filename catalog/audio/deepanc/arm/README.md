# DeepANC: ARM Build

Resolves the model artifact for the target (`## Building` below names the exact file it takes) and compiles a firmware that cycles:

    16 reference-mic samples -> .pte -> 16 anti-noise samples

at a 1 ms hop. The two recurrent state tensors (`conv_state`, `gru_state`) live in `deepanc_ctx_t` on the stack; they round-trip through the .pte on every hop so the network retains memory across blocks without the exporter needing to see a recurrent cycle.

## Latency budget

One call covers one 1 ms hop, so a call has to finish inside the hop for the loop to run live. The measured call time of each program is in `performance.yaml`; the Ethos-U85 program is the one the DK-E8 image runs.

## Signal path

The firmware is close to the minimum possible feedforward ANC loop:

```
   ref mic -> ADC -> [ref_in[16]] --+--> et_method_execute --+--> [anti_noise[16]] -> DAC -> speaker
                                    |                        |
                           state[conv,gru]           state[conv,gru]
```

No STFT, no ring buffer, no overlap-add. Every sample of anti-noise depends on only prior reference samples; the network is strictly causal by construction (see `python/model.py`).

The loop reads a hop, executes, then writes a hop, so the anti-noise computed from reference sample t leaves the DAC at t + 16. The primary path's own bulk delay is 5 samples, so the controller is 11 samples behind the noise and the weights are trained to forecast that gap rather than to filter what they have already heard. The attenuation figures in `performance.yaml` are scored at this placement.

<!-- build-path: generated; do not hand-edit -->

## Building

From the repository root, this builds the DK-E8 firmware image from source:

```bash
python3 boards/alif-e8/build.py audio/deepanc
```

The first build fetches what it needs into `boards/alif-e8/deps/`: the Arm GNU Toolchain 14.2.rel1, ExecuTorch, the CMSIS 6 and Alif Ensemble packs, CMSIS-DSP and flatc, each pinned by sha256. Later builds reuse them.

`boards/alif-e8/build.py` writes `arm/build/alif-e8/deepanc_alif-e8.elf`, prints its sha256 and says whether it is identical to the shipped `arm/prebuilt/deepanc_alif-e8.elf`. The image links the C sources `CMakeLists.txt` lists, in that order, with `arm/npu/deepanc_ethosu85.pte` (the program Vela compiled for the Ethos-U85-256), the ExecuTorch runtime and the DK-E8 board support in `boards/alif-e8/firmware/`. The settings it was built with (program, memory layout, defines) are in `arm/prebuilt/deepanc_alif-e8.json`.

`CMakeLists.txt` also builds the entry's C sources as a static library for your own firmware, which then supplies the ExecuTorch runtime and the `board_hal.h` functions (declared in `boards/alif-e8/firmware/include/`) over Alif's peripheral drivers. The board support in `boards/alif-e8/firmware/` implements them only over a buffer the host writes; it drives no microphone, camera or sensor. `boards/alif-e8/toolchain.cmake` points CMake at the fetched compiler. From the repository root:

```bash
cmake -S catalog/audio/deepanc/arm -B /tmp/deepanc-lib -DCMAKE_TOOLCHAIN_FILE="$PWD/boards/alif-e8/toolchain.cmake"
cmake --build /tmp/deepanc-lib
```

The entry also ships programs for the other NPUs of the same parts; the DK-E8 image does not use them:

1. `arm/npu/deepanc_ethosu55-128.pte`: the program Vela compiled for the Ethos-U55-128 on the Cortex-M55-HE
1. `arm/npu/deepanc_ethosu55-256.pte`: the program Vela compiled for the Ethos-U55-256 on the Cortex-M55-HP

<!-- /build-path -->

## Prebuilt DK-E8 image

`arm/prebuilt/deepanc_alif-e8.elf` is this app built for the DK-E8's Cortex-M55-HP with the ExecuTorch runtime and `arm/npu/deepanc_ethosu85.pte` linked in. It runs from RAM and takes its reference-mic signal from a buffer the host writes instead of the codec:

```bash
python boards/alif-e8/run.py audio/deepanc                      # the bundled input/noise_ref_16k.wav
python boards/alif-e8/run.py audio/deepanc my_clip.wav --out out.wav
```

In that mode (`E8_SAMPLE_MODE`) the app runs the clip in the same 1 ms hops as on the codec path, carrying the conv and GRU state through the program every hop, and writes the anti-noise to a buffer the host reads. The program carries that state through 16-bit tensors. The longest clip that fits is in the table in `boards/alif-e8/README.md`. `arm/prebuilt/deepanc_alif-e8.json` lists the sha256 of the image, of the program and of this app's own sources, and a digest of every build input. See `boards/alif-e8/README.md`.
