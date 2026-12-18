<!-- Generated from metadata.yaml, artifacts.yaml and performance.yaml. Do not edit. -->

# DS-CNN Large

**Twelve-class keyword spotting on one second of audio.** The large Hello Edge depthwise-separable CNN classifies a 40-band log-mel spectrogram into ten keywords, unknown or silence.

**Intended use:** Spotting a small fixed set of spoken command words in a short audio window, for voice-controlled devices.

**On the chip:** The whole network runs on the NPU, on the Ethos-U85 and on both Ethos-U55s; the Cortex-M55 keeps only the log-mel front end and the argmax.

## On the Alif Ensemble E8

| | |
|---|---|
| Runs on | Ethos-U85-256 at 400 MHz, whole graph on the NPU. The Cortex-M55 computes the log-mel spectrogram before the NPU call and picks the top class after. |
| Board image | `arm/prebuilt/ds-cnn-l_alif-e8.elf` with `ds-cnn-l_ethosu85.pte` (int8) |
| Latency | 2.480 ms per model call on silicon, 0.25% of the 1,000 ms hop; the Cortex-M55 work around the call is not included |
| NPU time | 2.377 ms on silicon |
| Memory | 732 KB of on-chip SRAM, weights included |
| Size | program 510 KB, checkpoint 1.62 MiB, 414 K parameters, 154 M MACs per call |
| Accuracy, fp32 | Top-1 accuracy 0.968195 (Speech Commands v2 official test split, 12 classes, plus 1,100 background-noise silence windows) |
| Accuracy, int8 graph on the host | Top-1 accuracy 0.967865 against 0.968195 in fp32; Recall, `off` 0.922886 against 0.922886 in fp32 |

## Across the NPUs

| NPU | Format | Graph | On-chip SRAM | NPU time, silicon |
|---|---|---|---|---|
| Ethos-U85-256 | int8 | whole graph on the NPU | 732 KB | 2.377 ms |
| Ethos-U55-256 on Cortex-M55-HP | int8 | whole graph on the NPU | 304 KB | 2.714 ms* |
| Ethos-U55-128 on Cortex-M55-HE | int8 | whole graph on the NPU | 312 KB | not measured |

\* Timed by running the program alone on the NPU with the whole program staged in SRAM; a product image that reads the weights from MRAM is not measured.

## Run it

From the repository root:

```bash
# On a DK-E8: the prebuilt image (SEGGER J-Link software, the kit's debug USB port)
python3 -m pip install pylink-square
python3 boards/alif-e8/run.py audio/ds-cnn-l

# On a laptop: the fp32 model
python3 -m pip install -r catalog/audio/ds-cnn-l/python/requirements.txt
python3 catalog/audio/ds-cnn-l/python/demo.py

# Rebuild the image from source (the first build fetches the pinned toolchain)
python3 boards/alif-e8/build.py audio/ds-cnn-l
```

`boards/alif-e8/README.md` covers inputs; `arm/README.md` covers the C application.

## Limitations

- `silence` means room tone: a muted or dead microphone reads `unknown`. Detect a dead input by level.
- Tones with no speech in them can trigger keywords, some confidently; put a voice-activity detector in front.
- Demo-trained; scored on held-out speakers of one corpus, silence on training recordings. Retrain to deploy.
- Speech Commands vocabulary only, on non-overlapping 1 s blocks; a keyword across two blocks can be missed.
- The 40-band mel layout is fixed by the weights; changing the front end means retraining.

## Source and licence

Licence: Apache-2.0, <https://www.apache.org/licenses/LICENSE-2.0>.

Upstream: <https://github.com/ARM-software/ML-KWS-for-MCU>; paper: <https://arxiv.org/abs/1711.07128>.

Weights: Trained here on the Google Speech Commands v2 official splits, 12 classes.

Reference: Zhang et al., Hello Edge: Keyword Spotting on Microcontrollers, 2017.

Reference: Warden, Speech Commands: A Dataset for Limited-Vocabulary Speech Recognition, arXiv preprint, 2018, arxiv.org/abs/1804.03209. CC BY 4.0.

Reference: Panayotov et al., LibriSpeech: an ASR corpus based on public domain audio books, ICASSP 2015, openslr.org/12. CC BY 4.0, one demo sample.

Related: [audio/ds-cnn-s](../../audio/ds-cnn-s/), [audio/matchboxnet](../../audio/matchboxnet/).

Every program, size and measurement: `artifacts.yaml` and `performance.yaml`.
