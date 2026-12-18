<!-- Generated from metadata.yaml, artifacts.yaml and performance.yaml. Do not edit. -->

# Whisper-tiny.en

**English speech recognition with a small encoder-decoder transformer.** A transformer encoder reads an 80-band log-mel spectrogram of a fixed 30 s window, and a decoder greedily writes BPE text tokens.

**Intended use:** Transcribing English speech to text on the device, for voice notes, captions and voice interfaces.

> **AI-generated output:** Output of this model is AI-generated and may be inaccurate. The reference implementation marks each output in a machine-readable format as artificially generated using an `ai_generated: true` field in every result of the laptop demo and the DK-E8 runner. Do not remove or disable this marking.

**On the chip:** On the DK-E8 its own firmware runs Whisper as 39 Ethos-U85 programs, with the front end, LayerNorms and decoder attention on the Cortex-M55.

## On the Alif Ensemble E8

| | |
|---|---|
| Runs on | Ethos-U85-256 at 400 MHz, driven by the entry's own firmware from its own command streams through the Ethos-U core driver; no ExecuTorch runtime. The Cortex-M55 computes the log-mel, the LayerNorms and the decoder attention, and runs the greedy decode. |
| Board image | `arm/prebuilt/whisper-tiny-en_alif-e8.elf` with `whisper_tiny_en_e8.cms.bin`; needs all 8 MiB of SRAM, SRAM1 powered; keeps `weights/whisper_tiny_en_e8.psram.bin` in the DevKit's external PSRAM |
| Latency | 65.61 ms per decoded token on silicon, the median over one transcription |
| Size | checkpoint 144 MiB, 37.8 M parameters, 20.3 G MACs per call |
| Accuracy, fp32 | Word error rate 0.0536 (LibriSpeech test-clean, 5 utterances from each of the 40 speakers, greedy decode, no language model) |

## Run it

From the repository root:

```bash
# On a DK-E8: the prebuilt image (SEGGER J-Link software, the kit's debug USB port)
python3 -m pip install pylink-square -r catalog/audio/whisper-tiny-en/python/requirements.txt
python3 boards/alif-e8/run.py audio/whisper-tiny-en

# On a laptop: the fp32 model
python3 -m pip install -r catalog/audio/whisper-tiny-en/python/requirements.txt
python3 catalog/audio/whisper-tiny-en/python/demo.py

# Rebuild the image from source (the first build fetches the pinned toolchain)
python3 boards/alif-e8/build.py audio/whisper-tiny-en
```

`boards/alif-e8/README.md` covers inputs; `arm/README.md` covers the C application.

## Limitations

- An encoder with 8-bit activations throughout transcribes nothing; the DK-E8 image keeps 16 bits.
- Does not fit on chip; the DK-E8 image keeps its model in external PSRAM and uses all 8 MiB of SRAM.
- English only; on the DK-E8 a window holds at most 10 s of audio, and longer audio is decoded in windows.
- Word error rate is an upper bound; the unpublished training audio may include the LibriSpeech test speakers.
- Hallucinates on silence, tones and noise, and long hallucinations stretch decode time; gate it with a VAD.

## Source and licence

Licence: MIT, <https://github.com/openai/whisper/blob/main/LICENSE>.

Upstream: <https://huggingface.co/openai/whisper-tiny.en>; paper: <https://cdn.openai.com/papers/whisper.pdf>.

Weights: OpenAI whisper-tiny.en checkpoint from Hugging Face, unmodified.

Reference: Radford et al., Robust Speech Recognition via Large-Scale Weak Supervision, OpenAI, 2022.

Every program, size and measurement: `artifacts.yaml` and `performance.yaml`.
