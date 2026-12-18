<!-- Generated from metadata.yaml, artifacts.yaml and performance.yaml. Do not edit. -->

# TinyStories SLM

**Continues the opening of a children's story, one token at a time.** A six-layer transformer whose per-layer embedding table, most of its parameters, stays in the DevKit's PSRAM and is read one row per token.

**Intended use:** Demonstrating on-device text generation by continuing a simple children's story; not for chat, question answering or instructions.

> **AI-generated output:** Output of this model is AI-generated and may be inaccurate. The reference implementation marks each output in a machine-readable format as artificially generated using an `ai_generated: true` field in every result of the laptop demo and the DK-E8 runner. Do not remove or disable this marking.

**On the chip:** A language model larger than the on-chip memory runs on the E8, the dense core on the Cortex-M55 with Helium and the output head on the Ethos-U85.

> **Licence: LicenseRef-ADI-SHAREALIKE-GENERAL (copyleft).** Any distribution must comply with the applicable share-alike terms.

## On the Alif Ensemble E8

| | |
|---|---|
| Runs on | Ethos-U85-256 at 400 MHz, driven by the entry's own firmware from its own command streams through the Ethos-U core driver; no ExecuTorch runtime. The Cortex-M55 runs the transformer layers with Helium, refines the head's candidate rows and samples the next token. |
| Board image | `arm/prebuilt/tiny-slm-e8_alif-e8.elf` with `head_u85.bin`; needs all 8 MiB of SRAM, SRAM1 powered; keeps `weights/model.bin` in the DevKit's external PSRAM |
| Latency | 2.006 ms per model call on silicon |
| Size | 28.9 M parameters, 3.14 M MACs per call |

## Run it

From the repository root:

```bash
# On a DK-E8: the prebuilt image (SEGGER J-Link software, the kit's debug USB port)
python3 -m pip install pylink-square -r catalog/language/tiny-slm-e8/python/requirements.txt
python3 boards/alif-e8/run.py language/tiny-slm-e8

# On a laptop: the int4 model
python3 -m pip install -r catalog/language/tiny-slm-e8/python/requirements.txt
python3 catalog/language/tiny-slm-e8/python/demo.py

# Rebuild the image from source (the first build fetches the pinned toolchain)
python3 boards/alif-e8/build.py language/tiny-slm-e8
```

`boards/alif-e8/README.md` covers inputs; `arm/README.md` covers the C application.

## Limitations

- Writes TinyStories-style English only; no question answering, instructions or chat, and no safety tuning.
- The weights do not fit on chip; a board without the DevKit's PSRAM, or with JP7 at 3.3 V, cannot run it.
- The context is 256 positions, and the firmware does not re-prefill to continue past it.
- Board and laptop greedy runs agree on a prefix; a near-tied token can then send them apart.
- Perplexity is upstream's figure, not measured here. TinyStories is CDLA-Sharing-1.0 and is not redistributed.

## Source and licence

Licence: LicenseRef-ADI-SHAREALIKE-GENERAL, the MIT License with one added term; the text is in [LICENSE](LICENSE). Any distribution must comply with the applicable share-alike terms. Base licence: <https://huggingface.co/slvDev/esp32-ai-tinystories/blob/main/LICENSE>.

Upstream: <https://github.com/slvDev/esp32-ai>.

Weights: Upstream checkpoint ple-cleandeploy-s0 trained on TinyStories, int4 with group size 128, shipped unmodified.

Reference: Eldan and Li, TinyStories, How Small Can Language Models Be and Still Speak Coherent English?, arXiv 2023 (corpus CDLA-Sharing-1.0; upstream training only).

Reference: slvDev, esp32-ai, the upstream model and transformer runtime (MIT).

Every program, size and measurement: `artifacts.yaml` and `performance.yaml`.
