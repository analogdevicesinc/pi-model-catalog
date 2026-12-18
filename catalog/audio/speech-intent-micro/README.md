<!-- Generated from metadata.yaml, artifacts.yaml and performance.yaml. Do not edit. -->

# Speech-Intent-Micro

**Three-slot spoken command recognition from 1.6 s of audio.** A small 2D CNN reads 13-coefficient MFCCs over a 1.6 s window and fills action, object and location slots in one pass.

**Intended use:** Turning a short spoken command into an action, an object and a location, for voice control of appliances.

**On the chip:** The whole three-head graph runs on the Ethos-U85 from on-chip SRAM, and whole on both Ethos-U55s.

## On the Alif Ensemble E8

| | |
|---|---|
| Runs on | Ethos-U85-256 at 400 MHz, whole graph on the NPU. The Cortex-M55 runs the speech-presence gate and the MFCCs, then takes the top word of each head. |
| Board image | `arm/prebuilt/speech-intent-micro_alif-e8.elf` with `speech-intent-micro_ethosu85.pte` (int8) |
| Latency | 0.191 ms per model call on silicon, 5,236 calls per second; the Cortex-M55 work around the call is not included |
| NPU time | 0.110 ms on silicon |
| Memory | 67 KB of on-chip SRAM, weights included |
| Size | program 25 KB, checkpoint 62 KB, 14.5 K parameters, 9.08 M MACs per call |
| Accuracy, fp32 | Action accuracy 0.79, Exact-triple accuracy 0.6183 (600 commands from Speech Commands v2 testing-list talkers over FSD50K CC0 and CC BY ambience) |
| Accuracy, int8 graph on the host | Exact-triple accuracy 0.6150 against 0.6183 in fp32; Action accuracy 0.785 against 0.790 in fp32 |

## Across the NPUs

| NPU | Format | Graph | On-chip SRAM | NPU time, silicon |
|---|---|---|---|---|
| Ethos-U85-256 | int8 | whole graph on the NPU | 67 KB | 0.110 ms |
| Ethos-U55-256 on Cortex-M55-HP | int8 | whole graph on the NPU | 57 KB | 0.133 ms* |
| Ethos-U55-128 on Cortex-M55-HE | int8 | whole graph on the NPU | 57 KB | not measured |

\* Timed by running the program alone on the NPU with the whole program staged in SRAM; a product image that reads the weights from MRAM is not measured.

## Run it

From the repository root:

```bash
# On a DK-E8: the prebuilt image (SEGGER J-Link software, the kit's debug USB port)
python3 -m pip install pylink-square
python3 boards/alif-e8/run.py audio/speech-intent-micro

# On a laptop: the fp32 model
python3 -m pip install -r catalog/audio/speech-intent-micro/python/requirements.txt
python3 catalog/audio/speech-intent-micro/python/demo.py

# Rebuild the image from source (the first build fetches the pinned toolchain)
python3 boards/alif-e8/build.py audio/speech-intent-micro
```

`boards/alif-e8/README.md` covers inputs; `arm/README.md` covers the C application.

## Limitations

- Thirteen Speech Commands words in three fixed slots, not product words; a new vocabulary needs a retrain.
- One slot's words can flip another slot at high confidence; check the exact-triple rate, not per-slot.
- Trained and scored on separately recorded words assembled into commands, not phrases spoken as one.
- No "nothing said" class; the speech gate passes other speech and some music and ambience. Add a wake word.
- English only, mostly North American talkers; one command per fixed 1.6 s window.

## Source and licence

Licence: Apache-2.0, <https://www.apache.org/licenses/LICENSE-2.0>.

Upstream: <https://github.com/AIWintermuteAI/Speech-to-Intent-Micro>.

Weights: Trained here on Speech Commands v2 words assembled into three-word commands over public-domain and CC BY MUSAN noise.

Reference: Warden, Speech Commands: A Dataset for Limited-Vocabulary Speech Recognition, arxiv.org/abs/1804.03209. CC BY 4.0; training, evaluation and the command samples.

Reference: Snyder, Chen and Povey, MUSAN: A Music, Speech, and Noise Corpus, arxiv.org/abs/1510.08484. Public-domain and CC BY noise for training; public-domain and CC BY music for the speech gate.

Reference: Fonseca et al., FSD50K: an Open Dataset of Human-Labeled Sound Events, IEEE/ACM TASLP 30 (2022), zenodo.org/records/4060432. CC0 and CC BY clips for evaluation noise; CC0 clips in the command samples.

Reference: Panayotov et al., LibriSpeech, an ASR corpus based on public domain audio books, ICASSP 2015, openslr.org/12. CC BY 4.0; one bundled sample.

Related: [audio/ds-cnn-s](../../audio/ds-cnn-s/), [audio/matchboxnet](../../audio/matchboxnet/).

Every program, size and measurement: `artifacts.yaml` and `performance.yaml`.
