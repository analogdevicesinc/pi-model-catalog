# TinyStories SLM: ARM Build

Bare-metal firmware for the Cortex-M55-HP of the Alif Ensemble E8. It keeps `weights/model.bin` in the DevKit's external PSRAM, copies the hot tensors on chip, runs the upstream `runtime/llm.h` core with Helium kernels, and runs the output head on the Ethos-U85 from its own command stream, `weights/head_u85.bin`, through the Arm Ethos-U core driver. One run continues one prompt: the host writes the prompt as token ids, and the firmware generates up to the requested number of tokens and returns one record per token, its id and its cycle count.

## Per token

Every token takes the same steps, and they do not all run on the same engine:

| step | engine | what it reads |
| --- | --- | --- |
| token embedding lookup | Cortex-M55-HP | the int4 embedding table, on chip |
| per-layer embedding row | Cortex-M55-HP | external PSRAM, one row read in place |
| attention, 6 layers | Cortex-M55-HP with Helium | the KV cache, on chip |
| SwiGLU feed-forward, 6 layers | Cortex-M55-HP with Helium | the int8 dense core, in DTCM |
| per-layer embedding gate | Cortex-M55-HP with Helium | the row read above |
| output head | Ethos-U85 | the int4 head codes widened to int8 with per-row scales, on chip |
| sampling | Cortex-M55-HP | the candidates the head returns |

The output head carries most of a token's multiply-accumulates, which is why it is the step on the NPU. The tokenizer never runs on the device: the host turns text into token ids and back.

Weights are int4 with a group size of 128, symmetric, as published upstream, and activations are quantized to int8 at each matvec. The dense core is expanded to int8 in DTCM at setup, and the Ethos-U85 head runs the same int4 codes as int8 weights with per-row scales, built from `weights/model.bin` with Vela 5.2.0.

<!-- build-path: generated; do not hand-edit -->

## Building

From the repository root, this builds the DK-E8 firmware image from source:

```bash
python3 boards/alif-e8/build.py language/tiny-slm-e8
```

The first build fetches what it needs into `boards/alif-e8/deps/`: the Arm GNU Toolchain 14.2.rel1, ExecuTorch, the CMSIS 6 and Alif Ensemble packs, CMSIS-DSP and flatc, each pinned by sha256. Later builds reuse them.

`boards/alif-e8/build.py` writes `arm/build/alif-e8/tiny-slm-e8_alif-e8.elf`, prints its sha256 and says whether it is identical to the shipped `arm/prebuilt/tiny-slm-e8_alif-e8.elf`. The image links the C sources `CMakeLists.txt` lists, in that order, with `weights/head_u85.bin` (the entry's own Ethos-U85 program, which its app runs through the Ethos-U core driver), the core driver and the DK-E8 board support in `boards/alif-e8/firmware/`; it links no ExecuTorch runtime. It keeps `weights/model.bin` in the DevKit's external PSRAM, which `boards/alif-e8/run.py` fills when the board does not hold it yet. The settings it was built with (program, PSRAM files, memory layout, defines) are in `arm/prebuilt/tiny-slm-e8_alif-e8.json`.

`CMakeLists.txt` also builds the entry's C sources as a static library for your own firmware, which then supplies the Ethos-U core driver and the board functions the app calls: `board_init()` (declared in `boards/alif-e8/firmware/include/`) and the `e8fw_*` input, output and PSRAM functions (declared in `boards/alif-e8/firmware/hal/` and `boards/alif-e8/firmware/psram/`). The board support in `boards/alif-e8/firmware/` implements them over a buffer the host writes and the DevKit's PSRAM. `boards/alif-e8/toolchain.cmake` points CMake at the fetched compiler. From the repository root:

```bash
cmake -S catalog/language/tiny-slm-e8/arm -B /tmp/tiny-slm-e8-lib -DCMAKE_TOOLCHAIN_FILE="$PWD/boards/alif-e8/toolchain.cmake"
cmake --build /tmp/tiny-slm-e8-lib
```

<!-- /build-path -->

## Prebuilt DK-E8 image

`arm/prebuilt/tiny-slm-e8_alif-e8.elf` is this firmware built for the DK-E8's Cortex-M55-HP with `weights/head_u85.bin` linked in. It runs from RAM, keeps `weights/model.bin` in the PSRAM and takes its prompt from a buffer the host writes:

```bash
python3 -m pip install -r catalog/language/tiny-slm-e8/python/requirements.txt   # the tokenizer
python3 boards/alif-e8/run.py language/tiny-slm-e8                    # the bundled input/prompt_story.txt
python3 boards/alif-e8/run.py language/tiny-slm-e8 my_prompt.txt      # a plain-text prompt
```

The first run after the board powers up copies `weights/model.bin` into the PSRAM; later runs find it there. `python/tiny_slm/board_io.py` is the host half: it tokenizes the prompt into the request `app.c` reads (`slm_request_t`: the prompt ids, at most 64 new tokens, greedy, stopping at the end-of-text token) and turns the token records the image returns (`slm_token_rec_t`) back into text. The result line carries the token count, the stop reason, the prefill and decode cycle counts, the head engine that ran and the self-test results. `arm/prebuilt/tiny-slm-e8_alif-e8.json` lists the sha256 of the image, of the head program, of `weights/model.bin` and of this app's own sources, and a digest of every build input. See `boards/alif-e8/README.md` for the board's input room and the measured figures.

The kit needs its JP7 jumper at 1.8 V (pins 1-2), or the PSRAM stays in reset, and its SRAM1 powered: the image uses all 8 MiB of on-chip SRAM.

`run.py` sends the same request every time. For more tokens, or sampling instead of greedy decoding, build the request with `board_io.request()` and run the image through `boards/alif-e8/e8link.py`, from the repository root:

```python
import json, sys
from pathlib import Path
sys.path[:0] = ["boards/alif-e8", "catalog/language/tiny-slm-e8/python"]
import e8link
from tiny_slm import board_io

entry = Path("catalog/language/tiny-slm-e8")
side = json.loads((entry / "arm/prebuilt/tiny-slm-e8_alif-e8.json").read_text())
ids = board_io.tokenizer().encode("The little dog found a ball").ids
req = board_io.request(ids, max_new_tokens=120, temperature=0.8, top_k=40, top_p=0.9, seed=3)
with e8link.Board(lib=e8link.default_jlink_lib(), device=side["target"]["jlink_device"]) as board:
    rr = e8link.run_image(board, side, entry / "arm/prebuilt/tiny-slm-e8_alif-e8.elf",
                          e8link.Input(Path("request"), e8link.IN_BYTES, req), timeout_s=120,
                          entry_dir=entry)
print(board_io.decode(rr.output, rr.result, side["run"])["text"])
```

`max_new_tokens` is at most 255 and is clamped to the room the 256-position context leaves after the prompt; `temperature` 0 is greedy, `top_k` 0 and `top_p` 1.0 are off. `python/demo.py` takes the same settings (`--max-new-tokens`, `--temperature`, `--top-k`, `--top-p`, `--seed`), so the laptop runs the same request.

## Memory map

| region | address | contents |
|---|---|---|
| ITCM | 0x00000000 | code |
| DTCM | 0x20000000 | the host mailbox, then data and bss with the 753 KiB arena (int8 dense core, norms, activations, logits, RoPE table), heap and stack |
| SRAM | 0x02001000 | `weights/head_u85.bin` as linked, then the 2.5 MiB arena (int4 head, KV cache and the Ethos-U85 arena, with the 2 MiB staging buffer in its place before them), then the host's input |
| PSRAM | 0xA0000000 | `weights/model.bin`; the per-layer embedding table is read in place, one 396-byte row per token |

At setup `model.c` binds the model in PSRAM, checks every tensor against its bounds, copies the token embedding (tied to the output head) to SRAM and the norms and the per-layer projection to DTCM, and expands the int4 dense core to int8 in DTCM. `head.c` points the Ethos-U85 at the command stream and weights inside the linked head program and checks its boot test vector, and `kernels/kern_selftest.c` checks every Helium kernel against its scalar reference; a kernel that disagrees turns the Helium path off for the run.

## The output head

Two engines produce the sorted candidate list the sampler reads. The Cortex-M55 head computes every one of the 25,353 logits exactly from the int4 codes. The Ethos-U85 head computes coarse int8 logits for every row on the NPU, then refines on the Cortex-M55, with the M55 head's arithmetic, only the rows the sampler can read:

- Greedy (temperature 0): the rows within `SLM_HEAD_MARGIN` coarse LSB of the maximum, the set the exact argmax is guaranteed to be in, and the runner-up for an exact gap. A set larger than `SLM_HEAD_GREEDY_SET` (64) runs that token on the Cortex-M55 head.
- Sampled, `top_k` 1 to 255: the rows within the margin of the k-th largest coarse value, which hold the exact top k; the sampler receives exactly those k (two when k is 1). A set larger than `SLM_HEAD_TOPK_SET` (1,024) falls back to the 256-row selection for that token.
- Sampled, `top_k` 0 or 256: the top 256 rows by coarse value. When no cut-off selects between 256 and `SLM_HEAD_MAX_SET` (4,096) rows, the token runs on the Cortex-M55 head.

The image uses the Ethos-U85 head whenever its vector test passed and the Helium kernels are on; the result line names the engine and counts the fallbacks.

## Files

| file | role |
|---|---|
| `app.c` | the request, PSRAM load, setup, prefill and generation loop, the token records and the result line |
| `status.h`, `status.c` | the request limits and the setup and per-run diagnostics |
| `model.h`, `model.c` | binds `model.bin`, checks it, promotes the hot tensors, int8 core staging, scratch and KV allocation |
| `llm_cfg.h` | the one place `runtime/llm.h` is configured and included |
| `forward_e8.c` | forward pass with the E8 attention loop |
| `head.c`, `head_blob.h`, `npu.c` | Cortex-M55 and Ethos-U85 output heads, the head program's layout, the Ethos-U driver wrapper |
| `sample.c`, `fastmath.c` | sampler and polynomial `expf`/`erff`, shared with the host reference |
| `pre_post.c`, `pre_post.h` | the work either side of the forward pass, for an integrator's own loop |
| `kernels/` | Helium kernels, strict-FP references, the layer matvec hook, the self-test |
| `platform/` | cycle counter, arenas, cache helpers |
| `runtime/llm.h` | the upstream inference core, unmodified |
