# PrNet - ARM Build

On device the GNSS receiver front-end decodes raw measurements (NMEA/UBX over the console UART) into per-satellite feature rows; the RouteR head predicts each satellite's pseudorange bias and the app subtracts it from the pre-fit residual before the position solver runs. The MLP is per-satellite (no cross-satellite state). The program reads `(1, 64, 6)`, so the app runs it once per epoch with the epoch's satellites in the first rows and zeros after them.

The receiver is the integrator's, and so is the call that hands its epochs to the app: `board_gnss_read_epoch` is declared weak, and a firmware that links nothing behind it runs one epoch of zeroed features and prints the mean correction that produces. That number is arithmetic on zeros, not a measurement, so a first bring-up should confirm the epoch source is wired before reading anything into it.

<!-- build-path: generated; do not hand-edit -->

## Building

From the repository root, this builds the DK-E8 firmware image from source:

```bash
python3 boards/alif-e8/build.py sensor/prnet
```

The first build fetches what it needs into `boards/alif-e8/deps/`: the Arm GNU Toolchain 14.2.rel1, ExecuTorch, the CMSIS 6 and Alif Ensemble packs, CMSIS-DSP and flatc, each pinned by sha256. Later builds reuse them.

`boards/alif-e8/build.py` writes `arm/build/alif-e8/prnet_alif-e8.elf`, prints its sha256 and says whether it is identical to the shipped `arm/prebuilt/prnet_alif-e8.elf`. The image links the C sources `CMakeLists.txt` lists, in that order, with `arm/npu/prnet_ethosu85.pte` (the program Vela compiled for the Ethos-U85-256), the ExecuTorch runtime and the DK-E8 board support in `boards/alif-e8/firmware/`. The settings it was built with (program, memory layout, defines) are in `arm/prebuilt/prnet_alif-e8.json`.

`CMakeLists.txt` also builds the entry's C sources as a static library for your own firmware, which then supplies the ExecuTorch runtime and the `board_hal.h` functions (declared in `boards/alif-e8/firmware/include/`) over Alif's peripheral drivers. The board support in `boards/alif-e8/firmware/` implements them only over a buffer the host writes; it drives no microphone, camera or sensor. `boards/alif-e8/toolchain.cmake` points CMake at the fetched compiler. From the repository root:

```bash
cmake -S catalog/sensor/prnet/arm -B /tmp/prnet-lib -DCMAKE_TOOLCHAIN_FILE="$PWD/boards/alif-e8/toolchain.cmake"
cmake --build /tmp/prnet-lib
```

The entry also ships programs for the other NPUs of the same parts; the DK-E8 image does not use them:

1. `arm/npu/prnet_ethosu55-128.pte`: the program Vela compiled for the Ethos-U55-128 on the Cortex-M55-HE
1. `arm/npu/prnet_ethosu55-256.pte`: the program Vela compiled for the Ethos-U55-256 on the Cortex-M55-HP

<!-- /build-path -->

## Prebuilt DK-E8 image

`arm/prebuilt/prnet_alif-e8.elf` is this app built for the DK-E8's Cortex-M55-HP with the ExecuTorch runtime and `arm/npu/prnet_ethosu85.pte` linked in. It runs from RAM and takes its GNSS epoch from a buffer the host writes instead of the GNSS receiver:

```bash
python boards/alif-e8/run.py sensor/prnet      # the bundled input/gnss_epoch.csv
python boards/alif-e8/run.py sensor/prnet my_epoch.csv     # one row per satellite
```

In that mode (`E8_SAMPLE_MODE`) the app reads every satellite row (the six named columns), runs them 64 per program call and reports the mean absolute pseudorange bias correction in metres and the satellite count, with every satellite's correction as an output vector. `arm/prebuilt/prnet_alif-e8.json` lists the sha256 of the image, of the program and of this app's own sources, and a digest of every build input. See `boards/alif-e8/README.md`.
