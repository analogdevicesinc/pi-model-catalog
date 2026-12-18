# Quadruped RL Policy - ARM Build

On device the firmware assembles the 112-dim proprioceptive observation (`pre_post.c`: torso rates from the IMU, joint state + contact forces from the joint bus, plus the time feature), runs the MLP actor to 8 joint torque commands, clips them to the `[-1, 1]` actuator limits (`quad_postprocess`), and streams them over UART. The actor reads the raw observation: the upstream PPO agent was trained behind a VecNormalize observation scaling that is not part of this program, so its commands are not the upstream agent's control law.

Note: `imu_i2c` (6-axis body IMU) is available on the Alif Ensemble E4/E6/E8. A full quadruped integration also needs joint-encoder and foot-force feedback, which the robot's low-level controller streams into the observation buffer.

<!-- build-path: generated; do not hand-edit -->

## Building

From the repository root, this builds the DK-E8 firmware image from source:

```bash
python3 boards/alif-e8/build.py robotics/quadruped-rl-policy
```

The first build fetches what it needs into `boards/alif-e8/deps/`: the Arm GNU Toolchain 14.2.rel1, ExecuTorch, the CMSIS 6 and Alif Ensemble packs, CMSIS-DSP and flatc, each pinned by sha256. Later builds reuse them.

`boards/alif-e8/build.py` writes `arm/build/alif-e8/quadruped-rl-policy_alif-e8.elf`, prints its sha256 and says whether it is identical to the shipped `arm/prebuilt/quadruped-rl-policy_alif-e8.elf`. The image links the C sources `CMakeLists.txt` lists, in that order, with `arm/npu/quadruped-rl-policy_ethosu85.pte` (the program Vela compiled for the Ethos-U85-256), the ExecuTorch runtime and the DK-E8 board support in `boards/alif-e8/firmware/`. The settings it was built with (program, memory layout, defines) are in `arm/prebuilt/quadruped-rl-policy_alif-e8.json`.

`CMakeLists.txt` also builds the entry's C sources as a static library for your own firmware, which then supplies the ExecuTorch runtime and the `board_hal.h` functions (declared in `boards/alif-e8/firmware/include/`) over Alif's peripheral drivers. The board support in `boards/alif-e8/firmware/` implements them only over a buffer the host writes; it drives no microphone, camera or sensor. `boards/alif-e8/toolchain.cmake` points CMake at the fetched compiler. From the repository root:

```bash
cmake -S catalog/robotics/quadruped-rl-policy/arm -B /tmp/quadruped-rl-policy-lib -DCMAKE_TOOLCHAIN_FILE="$PWD/boards/alif-e8/toolchain.cmake"
cmake --build /tmp/quadruped-rl-policy-lib
```

The entry also ships programs for the other NPUs of the same parts; the DK-E8 image does not use them:

1. `arm/npu/quadruped-rl-policy_ethosu55-128.pte`: the program Vela compiled for the Ethos-U55-128 on the Cortex-M55-HE
1. `arm/npu/quadruped-rl-policy_ethosu55-256.pte`: the program Vela compiled for the Ethos-U55-256 on the Cortex-M55-HP

<!-- /build-path -->

## Prebuilt DK-E8 image

`arm/prebuilt/quadruped-rl-policy_alif-e8.elf` is this app built for the DK-E8's Cortex-M55-HP with the ExecuTorch runtime and `arm/npu/quadruped-rl-policy_ethosu85.pte` linked in. It runs from RAM and takes its observations from a buffer the host writes instead of the robot's observation stream:

```bash
python boards/alif-e8/run.py robotics/quadruped-rl-policy # the bundled input/observations.npy
python boards/alif-e8/run.py robotics/quadruped-rl-policy my_obs.npy       # 112 values per row
```

In that mode (`E8_SAMPLE_MODE`) the app runs the policy on every row and reports the 8 joint commands for the first row, clipped to [-1, 1], their mean and peak norm and the saturated fraction, with every row's commands as an output vector. `arm/prebuilt/quadruped-rl-policy_alif-e8.json` lists the sha256 of the image, of the program and of this app's own sources, and a digest of every build input. See `boards/alif-e8/README.md`.
