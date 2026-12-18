# ARM Build

The exported `.pte` is a **single** denoising step (the UNet forward pass). `app.c` drives the full DDPM reverse process in C: it starts from Gaussian noise and runs the 20-step denoising loop, calling the UNet once per step and applying the DDPM update between calls. This mirrors `DDPMScheduler.denoise_loop` in `python/model.py` and carries the same 20-step cosine schedule, precomputed into three coefficient tables. 20 steps per action chunk.

`pre_post.c` carries the two ends of the same pipeline: `encode_observation` builds the conditioning from a joint-position history, and `decode_action` turns the denoised chunk back into joint commands in radians, rate limited. Both use the scaling constants from the checkpoint, so the C path and the Python path agree value for value.

The Ethos-U85 program has 16-bit activations and 8-bit weights and runs the network in one NPU partition, with a layout copy on the Cortex-M55; the Ethos-U55-256 program is int8 in three partitions. Activation scales are observed on the conditioning and the sampler states of ALOHA windows from training episodes rather than on noise; no evaluation episode and no bundled scenario is among them.

<!-- build-path: generated; do not hand-edit -->

## Building

From the repository root, this builds the DK-E8 firmware image from source:

```bash
python3 boards/alif-e8/build.py robotics/diffusion-policy
```

The first build fetches what it needs into `boards/alif-e8/deps/`: the Arm GNU Toolchain 14.2.rel1, ExecuTorch, the CMSIS 6 and Alif Ensemble packs, CMSIS-DSP and flatc, each pinned by sha256. Later builds reuse them.

`boards/alif-e8/build.py` writes `arm/build/alif-e8/diffusion-policy_alif-e8.elf`, prints its sha256 and says whether it is identical to the shipped `arm/prebuilt/diffusion-policy_alif-e8.elf`. The image links the C sources `CMakeLists.txt` lists, in that order, with `arm/npu/diffusion-policy_ethosu85.pte` (the program Vela compiled for the Ethos-U85-256), the ExecuTorch runtime and the DK-E8 board support in `boards/alif-e8/firmware/`. The settings it was built with (program, memory layout, defines) are in `arm/prebuilt/diffusion-policy_alif-e8.json`.

`CMakeLists.txt` also builds the entry's C sources as a static library for your own firmware, which then supplies the ExecuTorch runtime and the `board_hal.h` functions (declared in `boards/alif-e8/firmware/include/`) over Alif's peripheral drivers. The board support in `boards/alif-e8/firmware/` implements them only over a buffer the host writes; it drives no microphone, camera or sensor. `boards/alif-e8/toolchain.cmake` points CMake at the fetched compiler. From the repository root:

```bash
cmake -S catalog/robotics/diffusion-policy/arm -B /tmp/diffusion-policy-lib -DCMAKE_TOOLCHAIN_FILE="$PWD/boards/alif-e8/toolchain.cmake"
cmake --build /tmp/diffusion-policy-lib
```

The entry also ships programs for the other NPUs of the same parts; the DK-E8 image does not use them:

1. `arm/npu/diffusion-policy_ethosu55-256.pte`: the program Vela compiled for the Ethos-U55-256 on the Cortex-M55-HP

<!-- /build-path -->

## Prebuilt DK-E8 image

`arm/prebuilt/diffusion-policy_alif-e8.elf` is this app built for the DK-E8's Cortex-M55-HP with the ExecuTorch runtime and `arm/npu/diffusion-policy_ethosu85.pte` linked in. It runs from RAM and takes its joint history from a buffer the host writes instead of the robot's state stream:

```bash
python boards/alif-e8/run.py robotics/diffusion-policy # the bundled input/coffee_left.npz
python boards/alif-e8/run.py robotics/diffusion-policy my_state.npz     # a `state` array, 14 joint positions per row
```

In that mode (`E8_SAMPLE_MODE`) the app takes the last 8 rows as the history, runs 20 DDPM denoising steps from the entry's fixed-seed noise and reports the first of 16 joint-command waypoints in radians, with the denoised normalised 16 x 7 chunk as an output vector. The image runs only on a DK-E8 whose SRAM1 is powered (`full8` layout). `arm/prebuilt/diffusion-policy_alif-e8.json` lists the sha256 of the image, of the program and of this app's own sources, and a digest of every build input. See `boards/alif-e8/README.md`.
