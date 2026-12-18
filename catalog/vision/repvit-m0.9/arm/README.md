# RepViT-M0.9 - ARM Build

On device the classifier consumes a 224x224 RGB frame from the camera pipeline (resize + center-crop upstream in `board_hal`), normalizes with ImageNet mean/std, runs the model, and emits the top-5 ImageNet class indices with softmax probabilities over UART.

## Expected output

```
repvit-m0.9 v1.0 app
ready
1. idx=282 p=0.649
2. idx=285 p=0.258
3. idx=281 p=0.028
4. idx=287 p=0.025
5. idx=283 p=0.002
---
```

That is the top-5 `python demo.py` produces for the same `input/cat.jpg` in fp32 (idx 282 = tiger cat).

## The Ethos-U programs

`npu/` holds three committed Vela builds of the same fused deploy graph, one per part: `repvit-m0.9_ethosu85.pte` for the Ethos-U85 and `repvit-m0.9_ethosu55-256.pte` / `repvit-m0.9_ethosu55-128.pte` for the two Ethos-U55 configurations. Each places all 824 operators on the NPU in one partition, leaving the input quantize and the output dequantize on the Cortex-M55. `npu/manifest.json` and the per-program manifests beside it record the placement and the sizes.

The programs are calibrated on 210 photographs, 200 Open Images V7 photographs (CC BY 2.0) and ten Pexels photographs, credited in `../NOTICE`, each read through `python/demo.py::preprocess` with this model's own timm data configuration, which is the tensor `pre_post.c` builds on the device: divide by 255, then normalize with the ImageNet mean and standard deviation. Each activation's int8 range runs from the 0.05th to the 99.95th percentile of the values those photographs produce in it. All three programs carry the same input quantizer. The top-5 above is the fp32 answer. The int8 programs change the top-1 class against fp32 on many photographs, mostly where fp32 is unsure, so expect their top-5 to differ; `../performance.yaml` has the measured agreement.

`../weights/repvit-m0.9_int8.onnx` is a separate onnxruntime int8 quantization of the same fused graph (per-channel int8 weights, uint8 activations), calibrated on the same 210 photographs, for CPU runtimes; it is not what the Ethos-U programs run.

<!-- build-path: generated; do not hand-edit -->

## Building

From the repository root, this builds the DK-E8 firmware image from source:

```bash
python3 boards/alif-e8/build.py vision/repvit-m0.9
```

The first build fetches what it needs into `boards/alif-e8/deps/`: the Arm GNU Toolchain 14.2.rel1, ExecuTorch, the CMSIS 6 and Alif Ensemble packs, CMSIS-DSP and flatc, each pinned by sha256. Later builds reuse them.

`boards/alif-e8/build.py` writes `arm/build/alif-e8/repvit-m0.9_alif-e8.elf`, prints its sha256 and says whether it is identical to the shipped `arm/prebuilt/repvit-m0.9_alif-e8.elf`. The image links the C sources `CMakeLists.txt` lists, in that order, with `arm/npu/repvit-m0.9_ethosu85.pte` (the program Vela compiled for the Ethos-U85-256), the ExecuTorch runtime and the DK-E8 board support in `boards/alif-e8/firmware/`. The settings it was built with (program, memory layout, defines) are in `arm/prebuilt/repvit-m0.9_alif-e8.json`.

`CMakeLists.txt` also builds the entry's C sources as a static library for your own firmware, which then supplies the ExecuTorch runtime and the `board_hal.h` functions (declared in `boards/alif-e8/firmware/include/`) over Alif's peripheral drivers. The board support in `boards/alif-e8/firmware/` implements them only over a buffer the host writes; it drives no microphone, camera or sensor. `boards/alif-e8/toolchain.cmake` points CMake at the fetched compiler. From the repository root:

```bash
cmake -S catalog/vision/repvit-m0.9/arm -B /tmp/repvit-m0.9-lib -DCMAKE_TOOLCHAIN_FILE="$PWD/boards/alif-e8/toolchain.cmake"
cmake --build /tmp/repvit-m0.9-lib
```

The entry also ships programs for the other NPUs of the same parts; the DK-E8 image does not use them:

1. `arm/npu/repvit-m0.9_ethosu55-128.pte`: the program Vela compiled for the Ethos-U55-128 on the Cortex-M55-HE
1. `arm/npu/repvit-m0.9_ethosu55-256.pte`: the program Vela compiled for the Ethos-U55-256 on the Cortex-M55-HP

<!-- /build-path -->

## Prebuilt DK-E8 image

`arm/prebuilt/repvit-m0.9_alif-e8.elf` is this app built for the DK-E8's Cortex-M55-HP with the ExecuTorch runtime and `arm/npu/repvit-m0.9_ethosu85.pte` linked in. It runs from RAM and takes its image from a buffer the host writes instead of the camera:

```bash
python boards/alif-e8/run.py vision/repvit-m0.9 # the bundled input/alif-e8/golden-retriever-small.jpg
python boards/alif-e8/run.py vision/repvit-m0.9 my_image.jpg     # RGB image
```

In that mode (`E8_SAMPLE_MODE`) the host decodes the image to RGB bytes and the app resizes and crops it in C as `python/demo.py` does (bicubic, short side 235, centre crop 224x224), then reports the top-1 ImageNet class index, its probability and the top 5. The image runs only on a DK-E8 whose SRAM1 is powered (`full8` layout). `arm/prebuilt/repvit-m0.9_alif-e8.json` lists the sha256 of the image, of the program and of this app's own sources, and a digest of every build input. See `boards/alif-e8/README.md`.
