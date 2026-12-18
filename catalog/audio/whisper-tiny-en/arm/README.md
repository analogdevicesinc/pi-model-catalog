# Whisper-tiny.en: ARM Build

Bare-metal firmware for the Cortex-M55-HP of the Alif Ensemble E8 that transcribes a recording with 39 Ethos-U85 programs and the Cortex-M55 between them: the log-mel front end, the LayerNorms, attention and the argmax. It keeps the board model, `weights/whisper_tiny_en_e8.psram.bin` (the weights, the programs' descriptors and the tables the Cortex-M55 reads), in the DevKit's external PSRAM, and drives the Ethos-U85 through the Arm Ethos-U core driver from the programs' own command streams, `weights/whisper_tiny_en_e8.cms.bin`. One run transcribes one recording: the host writes 16 kHz mono PCM, and the firmware returns one record per decoded window, with its token ids.

`whole-model/` is a second application, which runs the fp32 model as two ExecuTorch programs on the CPU.

<!-- build-path: generated; do not hand-edit -->

## Building

From the repository root, this builds the DK-E8 firmware image from source:

```bash
python3 boards/alif-e8/build.py audio/whisper-tiny-en
```

The first build fetches what it needs into `boards/alif-e8/deps/`: the Arm GNU Toolchain 14.2.rel1, ExecuTorch, the CMSIS 6 and Alif Ensemble packs, CMSIS-DSP and flatc, each pinned by sha256. Later builds reuse them.

`boards/alif-e8/build.py` writes `arm/build/alif-e8/whisper-tiny-en_alif-e8.elf`, prints its sha256 and says whether it is identical to the shipped `arm/prebuilt/whisper-tiny-en_alif-e8.elf`. The image links the C sources `CMakeLists.txt` lists, in that order, with `weights/whisper_tiny_en_e8.cms.bin` (the entry's own Ethos-U85 program, which its app runs through the Ethos-U core driver), the core driver and the DK-E8 board support in `boards/alif-e8/firmware/`; it links no ExecuTorch runtime. It keeps `weights/whisper_tiny_en_e8.psram.bin` in the DevKit's external PSRAM, which `boards/alif-e8/run.py` fills when the board does not hold it yet. The settings it was built with (program, PSRAM files, memory layout, defines) are in `arm/prebuilt/whisper-tiny-en_alif-e8.json`.

`CMakeLists.txt` also builds the entry's C sources as a static library for your own firmware, which then supplies the Ethos-U core driver and the board functions the app calls: `board_init()` (declared in `boards/alif-e8/firmware/include/`) and the `e8fw_*` input, output and PSRAM functions (declared in `boards/alif-e8/firmware/hal/` and `boards/alif-e8/firmware/psram/`). The board support in `boards/alif-e8/firmware/` implements them over a buffer the host writes and the DevKit's PSRAM. `boards/alif-e8/toolchain.cmake` points CMake at the fetched compiler. From the repository root:

```bash
cmake -S catalog/audio/whisper-tiny-en/arm -B /tmp/whisper-tiny-en-lib -DCMAKE_TOOLCHAIN_FILE="$PWD/boards/alif-e8/toolchain.cmake"
cmake --build /tmp/whisper-tiny-en-lib
```

<!-- /build-path -->

## Prebuilt DK-E8 image

`arm/prebuilt/whisper-tiny-en_alif-e8.elf` is this firmware built for the DK-E8's Cortex-M55-HP with `weights/whisper_tiny_en_e8.cms.bin` linked in. It runs from RAM, keeps `weights/whisper_tiny_en_e8.psram.bin` in the PSRAM and takes its recording from a buffer the host writes:

```bash
python3 -m pip install pylink-square -r catalog/audio/whisper-tiny-en/python/requirements.txt   # soundfile, scipy, numpy
python3 boards/alif-e8/run.py audio/whisper-tiny-en                    # the bundled input/speech_clean_16k.wav
python3 boards/alif-e8/run.py audio/whisper-tiny-en my_recording.wav   # any WAV
```

The first run after the board powers up copies `weights/whisper_tiny_en_e8.psram.bin` into the PSRAM over the J-Link; later runs find it there. `python/whisper_tiny_e8/board_io.py` is the host half: it reads the WAV, mixes it to mono and resamples it to 16 kHz, writes the request `app.c` reads (`wh_request_t`: a header, then the PCM), and turns the window records the image returns back into text with `weights/hf/tokenizer.json`, merging overlapping windows on their token ids (`python/whisper_tiny_e8/records.py`). The result line carries the window count, the recording's length, the time of each stage, the high-water mark of each memory bank and whether the PSRAM was staged. `arm/prebuilt/whisper-tiny-en_alif-e8.json` lists the sha256 of the image, of the command-stream file, of `weights/whisper_tiny_en_e8.psram.bin` and of this app's own sources, and a digest of every build input. See `boards/alif-e8/README.md` for the board's input room.

The kit needs its SRAM1 powered: the image uses all 8 MiB of on-chip SRAM.

## What a run does

The image brings the PSRAM up and checks `weights/whisper_tiny_en_e8.psram.bin` against the CRC-32 built into it, then reads the model image's header and its directory of tensors and programs (`app/wh_model.h`), copies the recording into the PSRAM above the model, and transcribes it:

| step | where |
|---|---|
| log-mel spectrogram: 400-sample frames every 160 samples, each frame's DFT by Bluestein's method over 1024-point FFTs, 80 mel bins, Whisper's log clamp, int8 | Cortex-M55 (CMSIS-DSP) |
| the two convolutions of the encoder stem | Ethos-U85 |
| per encoder layer: LayerNorm, the Q, K, V and output projections | Cortex-M55, Ethos-U85 |
| self-attention over the 750 encoder positions, in tiles of query rows | Ethos-U85 |
| LayerNorm, the MLP (fc1, GELU, fc2), residual adds | Cortex-M55, Ethos-U85 |
| per decoder layer, once per window: the cross-attention keys and values | Ethos-U85 |
| per token: embedding row and position | Cortex-M55 |
| per decoder layer: LayerNorm, the Q, K, V projections, self-attention over the cache, the output projection | Cortex-M55, Ethos-U85 |
| LayerNorm, the cross-attention query, attention over the encoder output, the output projection, LayerNorm, the MLP | Cortex-M55, Ethos-U85 |
| final LayerNorm, the output head over the 51,864-token vocabulary, argmax | Ethos-U85, Cortex-M55 |

Every program has int8 per-channel weights. 34 of the 39 have 16-bit activations; the other 5, the first stem convolution and the encoder's four attention-projection programs, have int8 activations. Most weights are copied once from the PSRAM into SRAM; the largest are streamed by DMA from the PSRAM into ring buffers in SRAM as their programs run; the first stage of the output head and two decoder weight tensors are read in place from the PSRAM over the Ethos-U85's EXT port.

A recording of up to 10 s is padded with silence to the 15 s encoder window and decoded once. A longer one is decoded as a sliding window: windows of 15 s carrying 10 s of audio each, 7.5 s apart, the last one flush with the end of the recording. Decoding is greedy and stops at the end-of-text token, at a cap derived from the window's speech length, or when the last tokens repeat.

## Memory map

| region | address | contents |
|---|---|---|
| ITCM | 0x00000000 | code |
| DTCM | 0x20000000 | the host mailbox, then data and bss with the DTCM arena (the front end's FFT tables and buffers, the encoder's tile buffers), heap and stack |
| SRAM | 0x02001000 | `weights/whisper_tiny_en_e8.cms.bin` as linked, then the SRAM0 arena (the Ethos-U85 scratch arenas, the weight rings, the encoder activations and the resident decoder weights; the PSRAM staging buffer sits in its place before them), then the host's input, which once the recording has moved to the PSRAM is the SRAM1 arena (the key and value caches, the mel ring, the window records) |
| PSRAM | 0xA0000000 | `weights/whisper_tiny_en_e8.psram.bin`, then the recording |

## Files

| file | role |
|---|---|
| `app.c` | the request, PSRAM load, arenas, image, the recording, the window records and the result line |
| `pre_post.h`, `pre_post.c` | the one-window front end over the recording |
| `app/wh_model.h`, `app/wh_model.c` | the model image's format and reader |
| `app/wh_mel.h`, `app/wh_mel.c`, `app/wh_audio.h`, `app/wh_audio.c` | the log-mel front end and the PCM and mel rings |
| `app/wh_engine.h`, `app/wh_engine.c` | program binding, weight residency, the weight rings, profiling |
| `app/wh_encoder.c`, `app/wh_decoder_tiny.c`, `app/wh_tk.c`, `app/wh_quant.c` | the encoder and decoder loops and their Cortex-M55 arithmetic |
| `app/wh_live.h`, `app/wh_live.c` | the sliding window over a recording, and its window records |
| `app/wh_result.h`, `app/wh_stages.h`, `app/wh_stages.c` | the result and control blocks, and the stage interface |
| `platform/` | cycle counter, arenas, cache helpers, the Ethos-U85 wrapper (polled), the DMA weight streamer, word-wide memory copies |
| `export/` | the exporter of `whole-model/`'s programs |
| `whole-model/` | the whole-model application |
