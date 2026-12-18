# Alif DK-E8

Run a catalog model on an Alif Ensemble E8 development kit (DK-E8) as native firmware, or build that firmware from source. Commands run from the repository root.

## Run a prebuilt image

```bash
python3 -m pip install pylink-square   # plus Pillow for image inputs
python3 boards/alif-e8/run.py audio/ds-cnn-s
python3 boards/alif-e8/run.py audio/ds-cnn-s my_clip.wav
```

`run.py` needs the SEGGER J-Link Software and Documentation Pack (or `JLINK_LIB` pointing at its `libjlinkarm`) and the kit's debug USB port connected. Without either, or for an entry that has no DK-E8 image, it stops with a message saying which, and lists the entries that have one.

An entry whose image keeps files in the board's external PSRAM (a language model's weights) has `run.py` copy them there the first time, and again after a power cycle; see "External memory". An entry whose input or output needs work on the host that the firmware does not do, such as a tokenizer, ships a small module that `run.py` calls to encode the input file and decode the output; it may need the entry's own `python/requirements.txt`.

It prints the answer, the NPU cycles per call (per inference for a program split into several NPU delegates) and the time at a 400 MHz NPU clock, the whole call (the Cortex-M55-HP cycles from the start of an ExecuTorch method execute to its end, NPU and CPU work together: the median of the warm repeats of the first call, beside the first call itself) and its time at 400 MHz, the CPU cycles from start to finish, the sha256 of the firmware image and program that ran, and the J-Link serial number.

| option | meaning |
|---|---|
| `input` | input file; default is the entry's bundled sample |
| `--npu u85` | the NPU the image targets: `u85`, the global Ethos-U85-256 (the shipped image, default), or `u55`, the Cortex-M55-HP's core-local Ethos-U55-256 (an image you build with `build.py --npu u55`; none ships) |
| `--image FILE` | the image's sidecar or `.elf`, instead of `arm/prebuilt/` (or `arm/build/alif-e8-u55/` for `--npu u55`) |
| `--warm-calls N` | how many times the image repeats its first call to time it warm (default 10; 0 for none) |
| `--serial N` | J-Link serial number when more than one probe is attached (or `JLINK_SERIAL`) |
| `--jlink-lib PATH` | SEGGER `libjlinkarm` when it is not installed in the default place (or `JLINK_LIB`) |
| `--out FILE` | where to write audio output, for entries that produce audio. The image reports its fixed output latency in samples and `run.py` removes it, so output sample 0 lines up with input sample 0 |
| `--no-reset` | halt the core instead of resetting it, before and after the run, for a kit where a debug reset is not safe; reset the board your own way afterwards |
| `--no-prescale` | send an image input as it is, instead of resizing it on the host (see "What the image holds") |
| `--json` | print one JSON record instead of text |

## Clear the board

**`clear_board.py` erases the board's whole application MRAM. Every application the kit has in its flash, on any core, is gone afterwards.**

`run.py` runs an image on the Cortex-M55-HP. The other cores keep running whatever the board's flash boots on them, and an application on the M55-HE that writes the shared SRAM overwrites the image's program or buffers while it runs: the run then fails with an execute error and a program CRC that does not match the `.pte`, and `run.py` says so. Every core can reach all of SRAM0 and SRAM1, so no memory layout avoids this; the board has to run nothing else. Clear it once, before the first run on a kit, and again after other firmware has been written to it:

```bash
python3 -m pip install pylink-square
python3 boards/alif-e8/clear_board.py --setools /path/to/setools
python3 boards/alif-e8/clear_board.py --setools /path/to/setools --check   # report only, write nothing
```

It needs Alif's Security Toolkit (SETOOLS), installed by you and set up for the kit's part with its `tools-config`, and the kit's SE UART (`--port`, default: the only USB serial port; on the DK-E8 it is the J-Link's virtual COM port). It prints what the application MRAM holds, erases all of it (`app-write-mram -e app`), and writes SETOOLS's debug stub package (`build/config/app-cpu-stubs.json`): the device configuration and, for each core, a stub that runs from that core's own TCM. It then checks over the J-Link that nothing else writes the shared SRAM and that SRAM1 answers, and prints `board clear` (exit status 0) or what is still wrong. The `build/` files of SETOOLS that packaging rewrites are put back as they were. Clearing takes about two minutes. To put your own application back afterwards, write it with SETOOLS as usual.

## Build an image from source

```bash
python3 boards/alif-e8/build.py audio/ds-cnn-s
```

Before it builds, `build.py` fetches whatever it needs and does not have yet into `boards/alif-e8/deps/`, checking every download against a pinned sha256: the Arm GNU Toolchain 14.2.rel1 for the host, ExecuTorch at the commit the images were built from with its Ethos-U core driver and FlatBuffers, the ARM CMSIS 6.3.0 and Alif Ensemble 2.1.0 CMSIS packs, CMSIS-DSP 1.16.0 and flatc 24.3.25. Later builds reuse them. `build.py --fetch-deps` fetches them without building and `build.py --check-deps` reports what is in place and fetches nothing. It runs on macOS and Linux (x86_64 or aarch64; on Linux aarch64, build flatc 24.3.25 yourself and set `E8_FLATC`); on Windows, use WSL 2. To use installs you already have, set `E8_GCC_BIN`, `E8_EXECUTORCH`, `E8_CMSIS_PACKS`, `E8_CMSIS_DSP` or `E8_FLATC`; `build.py` skips fetching what they point at.

For an entry that has no DK-E8 image, `build.py` says why and exits with status 1; `build.py --list` lists the entries that have one.

`build.py` takes its settings (program, memory layout, defines, run settings) from the entry's shipped sidecar, `arm/prebuilt/<entry>_alif-e8.json`, and the entry's sources from its `arm/CMakeLists.txt`. It writes `arm/build/alif-e8/<entry>_alif-e8.elf`, a sidecar and a link map, prints the image's sha256 and says whether it is identical to the shipped image. The build is deterministic, so with the fetched dependencies it reproduces the shipped image byte for byte; change a source and it reports the difference. `--out DIR` writes elsewhere. `python3 boards/alif-e8/run.py` runs the shipped image unless `--image` names your build.

An entry whose app drives the Ethos-U85 itself, with its own command stream rather than an ExecuTorch program (sidecar `"runtime": "none"`), builds the same way: its program file is placed in SRAM byte for byte like a `.pte`, and the image links the Ethos-U core driver, the board support and the entry's sources, without ExecuTorch. A sidecar `psram` list names entry files the image keeps in the PSRAM; the build compiles their sizes and CRC-32s into the image and links `firmware/psram/` and the pack's OSPI drivers. `set_source_files_properties(... PROPERTIES COMPILE_OPTIONS ...)` in the entry's `arm/CMakeLists.txt` adds per-file compiler options after the build's own.

`build.py <entry> --npu u55` builds the same app, with the same settings, around the entry's Ethos-U55-256 program (`arm/npu/<entry>_ethosu55-256.pte`) for the Cortex-M55-HP's core-local Ethos-U55-256, in the layout the sidecar names for it (`u55_memory_map`), else the shipped image's layout or the next larger one the program needs, into `arm/build/alif-e8-u55/`; `run.py <entry> --npu u55` runs it. No Ethos-U55 image ships in `arm/prebuilt/`.

`toolchain.cmake` points CMake at the fetched compiler, for building an entry's C code as a static library for your own firmware (see the entry's `arm/README.md`).

## What the image holds

- the entry's own C sources (feature extraction and post-processing), compiled with `E8_SAMPLE_MODE`
- the entry's Ethos-U85 program from `arm/npu/`, byte for byte (its Ethos-U55-256 program in an image built with `--npu u55`)
- the ExecuTorch runtime with the Ethos-U delegate and driver, and the CPU kernels the program needs, compiled from source; for an app that drives the NPU itself, the Ethos-U core driver alone
- for an image that keeps files in the PSRAM, `firmware/psram/` (the PSRAM bring-up, the check at every run and the staging session) and the pack's OSPI drivers
- the sample-mode board support in `firmware/`: start-up, the host mailbox, the NPU glue and the `board_hal.h` functions an entry's `app.c` calls
- the Alif Ensemble system files from the device-family pack (clocks, MPU, vectors)

`run.py` halts the Cortex-M55-HP, cleans and invalidates its data cache (the board's boot code leaves the cache on, and a line it still holds for that SRAM would otherwise be written back over the image), loads the image into the core's TCM and on-chip SRAM over the kit's J-Link, writes the input samples, starts the core and reads back one result line (and, for entries that produce audio, a vector or a long answer, an output buffer). Python reads the file: a WAV is unpacked with the standard `wave` module (mono 16-bit at the entry's rate, no resampling), an image is decoded to RGB bytes by Pillow, and sensor recordings (`.csv`, `.npy`, `.npz`, raw `.f32`) are read as rows of float32 values. Every model computation happens on the board.

An image entry's app resizes its input in C before the program runs (a centre crop after a short-side resize, a fixed resize, or a letterbox). When that resize would shrink the image, `prescale.py` does it on the host instead and sends the result, so a photo larger than the image's input room still runs. It is the entry's C resize ported operation for operation, including the fused multiply-adds of the board's build, so the host's pixels are the board's; the C resize then runs at scale 1, where it copies every pixel unchanged, and the program sees the tensor it would have computed from the original photo. The sidecar's `run.prescale` names the resize. For a letterbox entry the board reports boxes in the resized image's pixels, and `run.py` maps them back to the original photo's. `--no-prescale` sends the image as it is.

Before it reports, `run.py` checks that the image and program match the sidecar's sha256, and that the CRC-32 the board computes over the program in its own memory equals the CRC-32 of the shipped `.pte` file.

## Deploy with Alif's tools

The images here run from RAM for measurement and checking. To put a catalog model into a product firmware, start from Alif's own software:

- The Alif SDK for Zephyr (`sdk-alif`) fetches ExecuTorch as a west module pinned to commit 45fe55c4, the commit these images are built from, so a catalog `.pte` runs on the same runtime there. Its ExecuTorch keyword-spotting sample, `kws_ethosu`, takes its program from `ET_PTE_FILE_PATH`; point that at the entry's `arm/npu/<entry>_ethosu85.pte` (or `_ethosu55-256.pte` for the Cortex-M55-HP's Ethos-U55).
- The Alif Ensemble CMSIS pack (`AlifSemiconductor::Ensemble`) has a DevKit-E8 board layer for the Cortex-M55-HP with the Ethos-U85, `Board_HP-U85`, for csolution projects. The pack's drivers (PDM, I2S, CPI and CSI camera, SPI, I2C and others) are what a product's `board_hal.h` functions would read from.
- Alif's Security Toolkit (SETOOLS) writes a firmware image to the board's MRAM and sets up its boot configuration. `run.py` and `build.py` never do either.

## Safety

The image runs from RAM only. Neither `run.py` nor `build.py` writes the board's flash (MRAM), its boot configuration or its Secure Enclave run profile. When `run.py` finishes it resets the core, and the application already in the board's flash starts again. Only `clear_board.py` writes the flash: it erases the application MRAM and writes Alif's debug stubs, and only when you run it.

## Entries with a DK-E8 image

The input column says what the image reads and the answer column what it reports. Layout is the memory layout the image is built for (see below). Input room is how much input the image has room for; `run.py` refuses a larger input, and the input column states any shorter limit of the entry's own app. NPU per inference is the Ethos-U85 PMU cycle count the board measured running the shipped image on the entry's bundled input, and its time at a 400 MHz NPU clock; for a program split into several NPU delegates it is the sum over one inference. Whole call is the median Cortex-M55-HP cycle count of the warm repeats of the run's first ExecuTorch method execute, the NPU jobs and the CPU work in the call (input quantize, output dequantize, operators off the NPU) together, and its time at 400 MHz; the app's own pre- and post-processing is outside it. For an entry whose app drives the NPU itself, whole call is the median over the run of the app's own calls, which it does not repeat: for a language model, one generated token (the forward pass, the output head and the sampling), marked "per step". Most entries' READMEs also give an NPU-only figure for the same program from a separate DK-E8 run that held the program's weights and working memory in on-chip SRAM and fed it test inputs checked against the reference model; the memory placement and the inputs differ from the image's, so the two NPU figures differ, and the README figure is never the lower one. Most entries agree within a few percent. A few read about a tenth higher in the README, and on the smallest programs, a few thousand cycles per inference, the README figure carries several hundred more cycles, up to nearly twice the image's.

<!-- entries table: generated; do not hand-edit -->

| entry | input | answer | layout | input room | NPU per inference | whole call |
|---|---|---|---|---|---|---|
| `audio/cp-mobile-asc` | 16 kHz mono WAV, first 1.12 s | sound class (30 classes) and its softmax confidence | `full8` | 3.2 min | 4,411,202 cycles (11.03 ms) | 4,646,532 cycles (11.62 ms) |
| `audio/deepanc` | reference-mic noise as a 16 kHz mono WAV, in 1 ms hops | the anti-noise signal as a 16 kHz mono WAV (`--out`, default `<input>_e8.wav`), the same length as the input, plus the hop count. The program carries its recurrent state through 16-bit tensors every hop | `zoneAB` | 25.6 s | 185,783 cycles (0.464 ms) | 231,900 cycles (0.580 ms) |
| `audio/deepfilternet3` | 48 kHz mono WAV | the enhanced clip as a 48 kHz mono WAV (`--out`, default `<input>_e8.wav`), the same length as the input, plus the hop count and the last hop's local SNR estimate | `full8` | 20.4 s | 500,707 cycles (1.25 ms) | 570,014 cycles (1.43 ms) |
| `audio/ds-cnn-l` | 16 kHz mono WAV, scored in 1 s windows | keyword of the first window, its softmax confidence, and the window count | `zoneAB` | 18.4 s | 950,153 cycles (2.38 ms) | 991,884 cycles (2.48 ms) |
| `audio/ds-cnn-s` | 16 kHz mono WAV, scored in 1 s windows | keyword of the first window, its softmax confidence, and the window count | `zoneAB` | 33.7 s | 93,671 cycles (0.234 ms) | 135,288 cycles (0.338 ms) |
| `audio/efficientat-mn04` | 32 kHz mono WAV, back-to-back 2 s windows | AudioSet class index (527 classes, names in the entry's `weights/audioset_labels.csv`) ranked first in the first window, its probability, the top 5 and the window count | `full8` | 98.5 s | 568,595 cycles (1.42 ms) | 810,955 cycles (2.03 ms) |
| `audio/efficientsed` | 16 kHz mono WAV, consecutive 10 s windows, the last one zero-filled past the end of the clip | the clip-level top tag (447 AudioSet Strong classes, names in the entry's `weights/efficientsed_classes.csv`) and its probability, the window and event counts, and the top 5 and every event (onset and offset in seconds, label, peak probability) as JSON output text | `full8` | 2.6 min | 37,971,232 cycles (94.93 ms) | 53,910,231 cycles (134.8 ms) |
| `audio/esc-cnn-micro` | 16 kHz mono WAV, scored in 1 s windows | sound class of the first window (30 everyday sound classes), its softmax confidence, and the window count | `zoneAB` | 33.1 s | 34,561 cycles (0.086 ms) | 70,181 cycles (0.175 ms) |
| `audio/fastenhancer` | 16 kHz mono WAV | the enhanced clip as a 16 kHz mono WAV (`--out`, default `<input>_e8.wav`), the same length as the input, plus the hop count | `zoneAB` | 24.6 s | 521,228 cycles (1.30 ms) | 634,043 cycles (1.59 ms) |
| `audio/gtcrn` | 16 kHz mono WAV | the enhanced clip as a 16 kHz mono WAV (`--out`, default `<input>_e8.wav`), the same length as the input, plus the hop count | `zoneAB` | 15.5 s | 473,461 cycles (1.18 ms) | 2,669,795 cycles (6.67 ms) |
| `audio/matchboxnet` | 16 kHz mono WAV, scored in 1 s windows | keyword of the first window (12 classes), its softmax confidence, and the window count | `zoneAB` | 31.8 s | 221,920 cycles (0.555 ms) | 314,622 cycles (0.787 ms) |
| `audio/nsnet2` | 16 kHz mono WAV | the denoised clip as a 16 kHz mono WAV (`--out`), the same length as the input, plus the hop count | `full8` | 6.1 s | 143,432 cycles (0.359 ms) | 184,744 cycles (0.462 ms) |
| `audio/pitch-cnn` | 16 kHz mono WAV, 1,024-sample windows every 160 samples | median F0 in Hz over the voiced frames, the voiced and total frame counts, and every frame's F0 (0 below the voicing threshold) as an output vector | `zoneAB` | 14.5 s | 10,701,561 cycles (26.75 ms) | 10,737,895 cycles (26.84 ms) |
| `audio/rnnoise` | 48 kHz mono WAV | the denoised clip as a 48 kHz mono WAV (`--out`), the same length as the input, plus the hop count | `full8` | 2.6 s | 199,406 cycles (0.499 ms) | 248,008 cycles (0.620 ms) |
| `audio/speech-intent-micro` | 16 kHz mono WAV, first 1.6 s | action, object and location words with each slot's confidence, or `no command` when the speech gate turns the window away | `zoneAB` | 34 s | 43,339 cycles (0.108 ms) | 76,372 cycles (0.191 ms) |
| `audio/whisper-tiny-en` | 16 kHz mono WAV (another rate or channel count is converted on the host). A recording of up to 10 s is one 15 s encoder window; a longer one is decoded as overlapping windows of 10 s of audio, 7.5 s apart, merged on their token ids on the host | the greedy transcript as text, detokenized on the host against the entry's `weights/hf/tokenizer.json`, with the window and token counts, each stage's time and the real-time factor | `full8` | 2,087,168 bytes | 59,349 cycles (0.148 ms) | 26,242,349 cycles (65.61 ms) per step |
| `audio/yamnet` | 16 kHz mono WAV, 0.96 s patches every 0.48 s | AudioSet class index (521 classes, names in the entry's `weights/yamnet_class_map.csv`) ranked first over the clip, its share of the summed scores, the top 3, and the mean 1024-D embedding as an output vector | `full8` | 115 s | 1,447,763 cycles (3.62 ms) | 2,156,455 cycles (5.39 ms) |
| `robotics/diffusion-policy` | joint-position rows of 14 values in radians (`.npz` with a `state` array, `.npy`, `.csv`); the last 8 rows are the history | 20 DDPM steps from the entry's fixed-seed noise: the first of 16 joint-command waypoints in radians, and the denoised normalised 16 x 7 chunk as an output vector | `full8` | 104,971 rows of 14 | 325,147 cycles (0.813 ms) | 384,577 cycles (0.961 ms) |
| `robotics/quadruped-rl-policy` | observation rows of 112 values (`.npy`, `.npz`, `.csv`) | the 8 joint commands for the first row, clipped to [-1, 1], their mean and peak norm and saturated fraction, and every row's commands as an output vector | `zoneAB` | 2,446 rows of 112 | 1,673 cycles (0.004 ms) | 28,129 cycles (0.070 ms) |
| `robotics/vq-bet` | observation rows of 20 values (`.npz` with an `obs` array, `.npy`, `.csv`), consecutive 8-step windows | the first predicted action, the window count, and every window's 8 x 7 actions as an output vector | `zoneAB` | 5,333 rows of 20 | 403,953 cycles (1.01 ms) | 1,637,928 cycles (4.09 ms) |
| `sensor/prnet` | one GNSS epoch, a row per satellite (`.csv` with `cn0_dbhz`, `elevation_deg`, `azimuth_deg`, `pr_residual_m`, `pr_rate_mps`, `sv_clock_bias_m` columns), 64 satellites per program call | the mean absolute pseudorange bias correction in metres, the satellite count, and every satellite's correction as an output vector | `zoneAB` | 44,216 rows of 6 | 78,167 cycles (0.195 ms) | 142,769 cycles (0.357 ms) |
| `sensor/tinierhar` | 6-axis IMU at 50 Hz (`.csv`: ax, ay, az, gx, gy, gz), 128-sample windows every 64 | activity (one of 6 classes) most windows give, the window count and every window's class in order | `zoneAB` | 41,106 rows of 6 (13.7 min) | 110,827 cycles (0.277 ms) | 142,740 cycles (0.357 ms) |
| `vision/edgenext-xx-small` | RGB image (`.jpg`, `.png`), resized in C as `python/demo.py` does (bicubic, short side 248, centre crop 224x224) | ImageNet class index (names in the entry's `weights/imagenet_classes.txt`), its softmax probability, and the top 3 | `full8` | 1,744,618 pixels | 5,447,519 cycles (13.62 ms) | 6,706,085 cycles (16.77 ms) |
| `vision/l2cs-gaze` | RGB image (`.png`, `.jpg`) of a face crop, resized in C to 224x224 (bilinear, as `python/demo.py` does) | gaze pitch and yaw in degrees, also as two output values | `zoneAB` | 320,554 pixels | 309,758 cycles (0.774 ms) | 1,561,433 cycles (3.90 ms) |
| `vision/mobilenetv4-conv-s` | RGB image (`.jpg`, `.png`), resized in C as `python/demo.py` does (bicubic, short side 256, centre crop 224x224) | ImageNet class index (names in the entry's `weights/imagenet_classes.txt`), its softmax probability, and the top 3 | `full8` | 787,114 pixels | 1,304,184 cycles (3.26 ms) | 2,562,752 cycles (6.41 ms) |
| `vision/nanodet-plus-m` | RGB image (`.png`, `.jpg`), resized in C to 320x320 (Pillow's bicubic, aspect not kept, as `python/demo.py` does) | the detection count and the top detection's COCO class and score, and every box (COCO class, name, score, corners in input-image pixels) as JSON output text | `full8` | 390,912 pixels | 17,824,406 cycles (44.56 ms) | 21,985,012 cycles (54.96 ms), one cold call |
| `vision/repvit-m0.9` | RGB image (`.jpg`, `.png`), resized in C as `python/demo.py` does (bicubic, short side 235, centre crop 224x224) | ImageNet class index (names in the entry's `weights/imagenet_classes.txt`), its softmax probability, and the top 5 | `full8` | 309,994 pixels | 4,102,143 cycles (10.26 ms) | 5,360,661 cycles (13.40 ms) |
| `vision/squeezenet-1.1` | RGB image (`.jpg`, `.png`), resized in C as `python/demo.py` does (bilinear, short side 256, centre crop 224x224) | ImageNet class index (names in the entry's `weights/imagenet_classes.txt`), its softmax probability, and the top 3 | `full8` | 1,732,586 pixels | 2,097,677 cycles (5.24 ms) | 3,356,399 cycles (8.39 ms) |
| `vision/xlsr` | RGB image (`.jpg`, `.png`): its centre square resized in C to a 512x512 reference with OpenCV's bicubic, as `python/demo.py` does, and that reference reduced to the 128x128 input | the PSNR in dB of the x4 output against that reference, the bicubic upscale's PSNR and the gain over it, and the mean output byte | `full8` | 285,845 pixels | 17,245,346 cycles (43.11 ms) | 20,696,117 cycles (51.74 ms) |
| `vision/yolov10n` | RGB image (`.png`, `.jpg`), letterboxed in C to 256x256 (aspect kept, grey border, as the Ultralytics predictor does) | the detection count and the top detection's COCO class and score, and every box (COCO class, name, score, corners in input-image pixels; score 0.25 or above, class-aware NMS at IoU 0.7, at most 32) as JSON output text; the one-to-many head with NMS, not the model's NMS-free head. The int8 program's boxes differ from those the fp32 Python path finds at the same size: most land in the same place with a different score, and some appear or vanish | `full8` | 676,416 pixels | 2,939,344 cycles (7.35 ms) | 5,901,462 cycles (14.75 ms) |
| `vision/yolov11n` | RGB image (`.png`, `.jpg`), letterboxed in C to 384x384 (aspect kept, grey border, as the Ultralytics predictor does) | the detection count and the top detection's COCO class and score, and every box (COCO class, name, score, corners in input-image pixels; score 0.25 or above, class-aware NMS at IoU 0.7, at most 32) as JSON output text. The int8 program's boxes differ from those the fp32 Python path finds at the same size: most land in the same place with a different score, and some appear or vanish | `full8` | 206,336 pixels | 6,682,653 cycles (16.71 ms) | 10,085,639 cycles (25.21 ms) |
| `vision/yolov11n-seg` | RGB image (`.png`, `.jpg`), letterboxed in C to 256x256 (aspect kept, grey border, as the Ultralytics predictor does) | the instance count, the top instance's COCO class and score and the free-space fraction of the 64x64 occupancy grid, and every instance box (COCO class, name, score, corners in input-image pixels; score 0.25 or above, class-aware NMS at IoU 0.7, at most 32) as JSON output text. The int8 program's boxes differ from those the fp32 Python path finds at the same size: most land in the same place with a different score, and some appear, vanish or change class | `full8` | 336,789 pixels | 4,135,888 cycles (10.34 ms) | 8,298,056 cycles (20.75 ms) |
| `vision/yolov26n` | RGB image (`.png`, `.jpg`), letterboxed in C to 256x256 (aspect kept, grey border, as the Ultralytics predictor does) | the detection count and the top detection's COCO class and score, and every box (COCO class, name, score, corners in input-image pixels; score 0.25 or above, class-aware NMS at IoU 0.7, at most 32) as JSON output text; the one-to-many head with NMS, not the model's NMS-free head. The int8 program's boxes differ from those the fp32 Python path finds at the same size: most land in the same place with a different score, and some appear or vanish | `full8` | 726,229 pixels | 2,645,281 cycles (6.61 ms) | 5,053,691 cycles (12.63 ms) |
| `vision/yolov5n` | RGB image (`.png`, `.jpg`), letterboxed in C to 320x320 (aspect kept, grey border, as the Ultralytics predictor does) | the detection count and the top detection's COCO class and score, and every box (COCO class, name, score, corners in input-image pixels; score 0.25 or above, class-aware NMS at IoU 0.7, at most 32) as JSON output text. The int8 program's boxes differ from those the fp32 Python path finds at the same size: most land in the same place with a different score, and some appear or vanish | `full8` | 726,144 pixels | 4,717,464 cycles (11.79 ms) | 7,088,559 cycles (17.72 ms) |
| `vision/yolov8n` | RGB image (`.png`, `.jpg`), letterboxed in C to 320x320 (aspect kept, grey border, as the Ultralytics predictor does) | the detection count and the top detection's COCO class and score, and every box (COCO class, name, score, corners in input-image pixels; score 0.25 or above, class-aware NMS at IoU 0.7, at most 32) as JSON output text | `full8` | 369,152 pixels | 13,424,400 cycles (33.56 ms) | 15,795,690 cycles (39.49 ms) |
| `vision/yolov9t` | RGB image (`.png`, `.jpg`), letterboxed in C to 384x384 (aspect kept, grey border, as the Ultralytics predictor does) | the detection count and the top detection's COCO class and score, and every box (COCO class, name, score, corners in input-image pixels; score 0.25 or above, class-aware NMS at IoU 0.7, at most 32) as JSON output text. The int8 program's boxes differ from those the fp32 Python path finds at the same size: most land in the same place with a different score, and some appear or vanish | `full8` | 293,696 pixels | 7,788,629 cycles (19.47 ms) | 11,191,691 cycles (27.98 ms) |
| `language/tiny-slm-e8` | a text prompt (`.txt`), tokenized on the host against the entry's `weights/tokenizer.json`, 1 to 255 tokens | the greedy continuation as text, up to 64 new tokens or the end-of-text token, with the token count, the stop reason and the prefill and per-token cycle counts | `full8` | 3,790,848 bytes | 123,756 cycles (0.309 ms) | 802,300 cycles (2.01 ms) per step |

<!-- /entries table -->

## Memory layouts

An image uses one of two layouts, named in its sidecar's `memory_map` field:

| layout | SRAM it uses | runs on |
|---|---|---|
| `zoneAB` | two windows of SRAM0 (0x02020000-0x0212FFFF and 0x02200000-0x023FFFFF) | every DK-E8, including one whose boot configuration keeps SRAM1 powered off and whose M55-HE uses the rest of SRAM0 |
| `full8` | all 8 MiB of SRAM0 and SRAM1, from 0x02001000 | a DK-E8 whose boot configuration powers SRAM1 and whose other cores write no shared SRAM (a kit cleared with `clear_board.py`) |

Each image is built for the smaller layout it fits. Before it writes anything, `run.py` checks that a `full8` image's board answers reads of SRAM1, and stops with a message if it does not. It also stops, with nothing written, when any part of the image, the mailbox, the input or the image's working memory would land outside the windows of the layout its sidecar names. The SRAM1 power state belongs to the board's boot configuration (its Secure Enclave run profile), which `run.py` never changes.

## External memory

The DK-E8 carries a 64 MB AP Memory APS512XXN octal PSRAM on OSPI0, mapped at 0xA0000000. An image whose sidecar lists `psram` files keeps them there, one after another from the start of the PSRAM on 4 KiB boundaries, and reads them in place. The board's JP7 jumper must be at 1.8 V (pins 1-2): at the 3.3 V default the PSRAM is held in reset and the run ends with an `external memory` error.

At every run the image brings the PSRAM up and checks each file's CRC-32 against the one built into it. When a file differs, as after a power cycle, the image sets the mailbox state to 5 (`staging`) and `run.py` copies the files from the entry through a 2 MiB landing buffer in SRAM, which the image then copies into the PSRAM and reads back, chunk by chunk; then the image checks every file again. The J-Link writes about 0.16 MB/s, so 15 MB takes about a minute and a half, and it happens once per power cycle: a core reset keeps the PSRAM's contents. `run.py` reports whether it staged, and before it reports it checks the CRC-32 the board computed over each file in the PSRAM against the file's. The run's timeout counts from the end of staging.

The PSRAM is shared with whatever else the board runs. An image that keeps files there overwrites what another application left in the same addresses, so that application finds its own data changed afterwards. When the run ends, `run.py` resets the core and the board's own application starts again; one that brings this PSRAM up with the pack's OSPI driver can then stall in its first command, because a core reset leaves OSPI0 as the image set it up. Power-cycle or reset the board before using that application again.

## Limits

- Inputs must fit the on-chip SRAM the image leaves free for them. `run.py` refuses a larger input and says how much fits.
- NPU cycles are read from the Ethos-U85 PMU. The microsecond figure assumes a 400 MHz NPU clock.
- The whole call is counted with the Cortex-M55-HP cycle counter (DWT) around each method execute and converted at a 400 MHz core clock. The image times the first call of a run as it happens (cold), then repeats that call on the same input up to 10 times (at least 3, fewer than 10 once the repeats pass 2 s) and reports their median as the warm figure; every repeat must write the first call's outputs bit for bit, so the answer is the same either way. `run.py --warm-calls N` asks for N repeats, `--warm-calls 0` for none. The per-call log holds the first 1,024 calls, the repeats included.
- The image expects the core to have been started once by the board's own flash application (it uses the clocks and power that application sets up). `run.py` does this with a core reset before every run.

## Host protocol

The image's first 4 KiB of DTCM (0x20000000) is a mailbox. The host zeroes it, writes the input address, length and format, sets `go` to 0xC0DE0001 last and starts the core. The host may also write `warm_req` (offset 0x08C): 0 for the image's default number of warm repeats, 0xFFFFFFFF for none, any other value for that many. An image that keeps files in the PSRAM may set `state` to 5 (staging) before it finishes: the host then runs the staging session through the 104-byte block at the sidecar's `memory.stage` (in DTCM; layout and protocol in `firmware/psram/e8fw_psram.h`), and the image sets `state` back to 2 when it continues. Such an image adds two error codes: 10, the PSRAM did not come up, and 11, staging failed or a file still differs afterwards. The firmware sets `state` to 3 (done) or 4 (error) last, after writing a JSON result line at offset 0x100 and its counters (NPU calls and cycles, method executes and their CPU cycles, the first call's cycles and the warm repeats' count, median, minimum and maximum, CPU cycles start to finish). Two logs in the image's working memory hold the NPU cycles of each Ethos-U job (first 3,072) and the CPU cycles of each method execute (first 1,024); the mailbox gives their addresses. `e8link.py` holds the full field table and the loader. The mailbox is version 2.

## Third-party code in the images

The images contain ExecuTorch (BSD-3-Clause), the Arm Ethos-U core driver (Apache-2.0), Arm CMSIS-Core (Apache-2.0), Arm CMSIS-DSP (Apache-2.0, `audio/gtcrn` only), newlib (BSD-style licences) and Alif Ensemble device-family system code (Copyright Alif Semiconductor, used under the Alif Semiconductor Software License Agreement, which permits use only on Alif Semiconductor devices; its text is `LICENSE-ALIF-SLA.txt` next to this README). `NOTICE` lists them, and the files in `firmware/` that follow a vendor template.
