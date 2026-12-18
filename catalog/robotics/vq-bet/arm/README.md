# VQ-BeT: Arm application

`app.c` predicts one 8-step action sequence per call:

1. `preprocess_sample` in `pre_post.c` copies one 8-step observation window, 20 values per step, into the input buffer in native units; the observation standardisation is inside the program.
2. The program takes one `[1, 8, 20]` float tensor and returns one `[1, 8, 7]` tensor: per step, the pose delta (6) and the gripper opening (1). Inside the call the transformer predicts two codebook indices per step and the VQ-VAE decoder turns them into continuous actions; on the Ethos-U85 the NPU runs both stages in three partitions, with the argmax and index arithmetic between them on the Cortex-M55.
3. `postprocess_result` prints the 56 action values over UART.

The app keeps no state between windows.

<!-- build-path: generated; do not hand-edit -->

## Building

From the repository root, this builds the DK-E8 firmware image from source:

```bash
python3 boards/alif-e8/build.py robotics/vq-bet
```

The first build fetches what it needs into `boards/alif-e8/deps/`: the Arm GNU Toolchain 14.2.rel1, ExecuTorch, the CMSIS 6 and Alif Ensemble packs, CMSIS-DSP and flatc, each pinned by sha256. Later builds reuse them.

`boards/alif-e8/build.py` writes `arm/build/alif-e8/vq-bet_alif-e8.elf`, prints its sha256 and says whether it is identical to the shipped `arm/prebuilt/vq-bet_alif-e8.elf`. The image links the C sources `CMakeLists.txt` lists, in that order, with `arm/npu/vq-bet_ethosu85.pte` (the program Vela compiled for the Ethos-U85-256), the ExecuTorch runtime and the DK-E8 board support in `boards/alif-e8/firmware/`. The settings it was built with (program, memory layout, defines) are in `arm/prebuilt/vq-bet_alif-e8.json`.

`CMakeLists.txt` also builds the entry's C sources as a static library for your own firmware, which then supplies the ExecuTorch runtime and the `board_hal.h` functions (declared in `boards/alif-e8/firmware/include/`) over Alif's peripheral drivers. The board support in `boards/alif-e8/firmware/` implements them only over a buffer the host writes; it drives no microphone, camera or sensor. `boards/alif-e8/toolchain.cmake` points CMake at the fetched compiler. From the repository root:

```bash
cmake -S catalog/robotics/vq-bet/arm -B /tmp/vq-bet-lib -DCMAKE_TOOLCHAIN_FILE="$PWD/boards/alif-e8/toolchain.cmake"
cmake --build /tmp/vq-bet-lib
```

The entry also ships programs for the other NPUs of the same parts; the DK-E8 image does not use them:

1. `arm/npu/vq-bet_ethosu55-256.pte`: the program Vela compiled for the Ethos-U55-256 on the Cortex-M55-HP

<!-- /build-path -->

## Prebuilt DK-E8 image

`arm/prebuilt/vq-bet_alif-e8.elf` is this app built for the DK-E8's Cortex-M55-HP with the ExecuTorch runtime and `arm/npu/vq-bet_ethosu85.pte` linked in. It runs from RAM and takes its observations from a buffer the host writes instead of the robot's observation stream:

```bash
python boards/alif-e8/run.py robotics/vq-bet   # the bundled input/pick_block.npz
python boards/alif-e8/run.py robotics/vq-bet my_obs.npz       # an `obs` array, 20 values per row
```

In that mode (`E8_SAMPLE_MODE`) the app runs consecutive 8-step windows and reports the first predicted action and the window count, with every window's 8 x 7 actions as an output vector. `arm/prebuilt/vq-bet_alif-e8.json` lists the sha256 of the image, of the program and of this app's own sources, and a digest of every build input. See `boards/alif-e8/README.md`.
