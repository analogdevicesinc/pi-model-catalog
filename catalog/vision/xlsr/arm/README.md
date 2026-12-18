# XLSR: Arm application

## Pipeline

`app.c` per frame:

1. `board_camera_read_frame` - a 128x128 RGB tile from the camera/ISP, uint8 HWC.
2. `xl_preprocess` repacks the tile to CHW and divides each byte by 255 into a float in [0, 1]. The program's input scale is 1/255, so the runtime's quantize step turns it back into the int8 codes the NPU reads; that quantize is the one step of the program on the Cortex-M55.
3. ExecuTorch forward pass. `npu/xlsr_ethosu85.pte` is one delegated partition covering the whole graph. It returns the 3x512x512 image as int8 codes.
4. `xl_postprocess` turns each code into a uint8 pixel with the output scale and zero point, `XL_OUT_SCALE` and `XL_OUT_ZERO_POINT` in `pre_post.h` (recorded in `npu/manifest.json` under `outputs`), clamped to [0, 255], and writes it straight into the 512x512 HWC framebuffer tile. The float input is consumed before the codes come back, so the two share one buffer; with the low-res tile and the HWC tile, that is every copy of the image the app holds.

Tile a larger frame into 128x128 patches. `npu/manifest.json` records the program's placement, memory sizes and calibration set; `artifacts.yaml` at the entry root lists both programs with their memory and whether they fit on chip.

## Quantization

The program is `weights/xlsr_w8a8.onnx` re-quantized to symmetric int8 for the Ethos-U (per-channel weights, per-tensor activations), calibrated on 200 Open Images V7 photographs (CC BY 2.0, credited in `NOTICE`), each degraded to a 128x128 tile the way `python/demo.py` degrades its input. It returns int8 codes rather than floats: a float output would hold a float32 copy of the 512x512 image in the method arena, which does not fit the on-chip SRAM.

## Prebuilt DK-E8 image

`arm/prebuilt/xlsr_alif-e8.elf` runs `python/demo.py`'s measurement on one image instead of the camera loop:

```bash
python3 boards/alif-e8/run.py vision/xlsr                    # input/cat.jpg
python3 boards/alif-e8/run.py vision/xlsr catalog/vision/xlsr/input/street.jpg
```

1. `xl_reference` takes the centre square of the image and resizes it to a 512x512 reference with OpenCV's `INTER_CUBIC`, and `xl_area_down` reduces that to the 128x128 input with OpenCV's `INTER_AREA`. Both follow OpenCV's integer and floating-point steps one for one, so the board builds the same reference and input as the demo.
2. The program upscales the input as in the pipeline above.
3. `xl_psnr_sr` reads the PSNR of the upscaled pixels against the reference straight from the program's codes, and `xl_psnr_bicubic` the PSNR of an OpenCV bicubic upscale of the same input, row by row. Neither keeps a 512x512 image of its own, so the image holds the reference in place of the HWC tile.

The answer is the PSNR in dB, the bicubic PSNR and the gain over it, and the mean output byte. An image larger than 512x512 is reduced to the reference on the host, with the same arithmetic, before it is sent; the board then copies it unchanged. The image needs all 8 MiB of SRAM with SRAM1 powered.

## Ethos-U55-256 program

`npu/xlsr_ethosu55-256.pte` is the same graph for the Ethos-U55-256 on the Cortex-M55-HP; the firmware here drives the Ethos-U85-256. That program runs as 2 NPU partitions; the pixel shuffle's reshape and permute between them run on the Cortex-M55, because the U55 does not run a rank-6 permute.

<!-- build-path: generated; do not hand-edit -->

## Building

From the repository root, this builds the DK-E8 firmware image from source:

```bash
python3 boards/alif-e8/build.py vision/xlsr
```

The first build fetches what it needs into `boards/alif-e8/deps/`: the Arm GNU Toolchain 14.2.rel1, ExecuTorch, the CMSIS 6 and Alif Ensemble packs, CMSIS-DSP and flatc, each pinned by sha256. Later builds reuse them.

`boards/alif-e8/build.py` writes `arm/build/alif-e8/xlsr_alif-e8.elf`, prints its sha256 and says whether it is identical to the shipped `arm/prebuilt/xlsr_alif-e8.elf`. The image links the C sources `CMakeLists.txt` lists, in that order, with `arm/npu/xlsr_ethosu85.pte` (the program Vela compiled for the Ethos-U85-256), the ExecuTorch runtime and the DK-E8 board support in `boards/alif-e8/firmware/`. The settings it was built with (program, memory layout, defines) are in `arm/prebuilt/xlsr_alif-e8.json`.

`CMakeLists.txt` also builds the entry's C sources as a static library for your own firmware, which then supplies the ExecuTorch runtime and the `board_hal.h` functions (declared in `boards/alif-e8/firmware/include/`) over Alif's peripheral drivers. The board support in `boards/alif-e8/firmware/` implements them only over a buffer the host writes; it drives no microphone, camera or sensor. `boards/alif-e8/toolchain.cmake` points CMake at the fetched compiler. From the repository root:

```bash
cmake -S catalog/vision/xlsr/arm -B /tmp/xlsr-lib -DCMAKE_TOOLCHAIN_FILE="$PWD/boards/alif-e8/toolchain.cmake"
cmake --build /tmp/xlsr-lib
```

The entry also ships programs for the other NPUs of the same parts; the DK-E8 image does not use them:

1. `arm/npu/xlsr_ethosu55-256.pte`: the program Vela compiled for the Ethos-U55-256 on the Cortex-M55-HP

<!-- /build-path -->
