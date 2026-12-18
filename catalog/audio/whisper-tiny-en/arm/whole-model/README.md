# Whisper-tiny.en: whole-model application

A second application, separate from the DK-E8 firmware in `../`, that runs the fp32 model as two ExecuTorch programs. Two fp32 XNNPACK programs in `../prebuilt/` link into it; they run on the Cortex-M55, not on an Ethos-U NPU:

- `whisper-tiny-en-encoder.pte`: one-shot per 30-s audio window, (1, 80, 3000) float32 in, (1, 1500, 384) float32 out.
- `whisper-tiny-en-decoder-step.pte`: one token step, (token_id, encoder_hidden) in, (1, 51864) logits out.

`../prebuilt/whisper-tiny-en-xnnpack.pte` is the encoder alone with int8 weights, same input and output shapes; this application does not use it. `../../artifacts.yaml` and the files themselves give their sizes.

## Prerequisites

- External RAM config in the linker script. The fp32 .pte pair goes to external RAM; activations stay in SRAM.

## Runtime flow

```
PDM mic ---> audio_buf[480000]      30 s capture (blocking)
          |
          v
   whisper_pre_run                   STFT -> mel -> log -> normalise
          |
          v
   encoder_pte (ExecuTorch)          one-shot per 30-s window
          |
          v
 +--- encoder_hidden[1500 x 384] ----+
 |                                   |
 |   token_id = <|startoftranscript|> ---\\
 |                                         >---> decoder_pte
 |   (emit over UART)              <-----/     autoregressive loop,
 |                                              greedy argmax per step,
 +----------------------------------+        until <|endoftext|>
```

The decoder step is stateless: cross-attention reads `encoder_hidden` as a persistent input every step, so each step recomputes the cross-attention K/V as well as the self-attention KV.

## Expected output

UART emits the banner, then one line per 30-s window:

```
whisper-tiny-en v1.0 app
ready
 The forecast calls for cloudy skies and a chance of light rain by morning.
---
```

## MODEL_PERIPHERALS

- `audio_pdm_mic`: 16 kHz mono capture over PDM. The board HAL decimates and delivers float32 samples.

## Building

`CMakeLists.txt` builds the application's C sources as a static library for your own firmware, which then supplies the ExecuTorch runtime, the two programs and the `board_hal.h` functions (declared in `boards/alif-e8/firmware/include/`) over Alif's peripheral drivers. `boards/alif-e8/toolchain.cmake` points CMake at the fetched compiler. From the repository root:

```bash
cmake -S catalog/audio/whisper-tiny-en/arm/whole-model -B /tmp/whisper-whole-model-lib -DCMAKE_TOOLCHAIN_FILE="$PWD/boards/alif-e8/toolchain.cmake"
cmake --build /tmp/whisper-whole-model-lib
```
