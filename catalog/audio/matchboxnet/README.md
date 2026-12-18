<!-- Generated from metadata.yaml, artifacts.yaml and performance.yaml. Do not edit. -->

# MatchboxNet-3x2x64

**Twelve-class keyword spotting on Speech Commands v2.** NVIDIA's MatchboxNet 1D time-channel separable CNN classifies one second of 64-band log-mel into ten keywords, unknown or silence.

**Intended use:** Spotting a small fixed set of spoken command words in a one-second audio window.

**On the chip:** The whole network runs on the Ethos-U85 from on-chip SRAM once per 1 s window, and whole on both Ethos-U55s.

## On the Alif Ensemble E8

| | |
|---|---|
| Runs on | Ethos-U85-256 at 400 MHz, whole graph on the NPU. The Cortex-M55 computes the 64-band log-mel front end and picks the top class from the 12 scores. |
| Board image | `arm/prebuilt/matchboxnet_alif-e8.elf` with `matchboxnet_ethosu85.pte` (int8) |
| Latency | 0.787 ms per model call on silicon, 0.08% of the 1,000 ms hop; the Cortex-M55 work around the call is not included |
| NPU time | 0.562 ms on silicon |
| Memory | 200 KB of on-chip SRAM, weights included |
| Size | program 93 KB, checkpoint 333 KB, 79.8 K parameters, 4.99 M MACs per call |
| Accuracy, fp32 | Top-1 accuracy 0.9599 (Google Speech Commands v2 official test split, 12 classes, held-out talkers) |
| Accuracy, int8 graph on the host | Top-1 accuracy 0.9599 against 0.9599 in fp32 |

## Across the NPUs

| NPU | Format | Graph | On-chip SRAM | NPU time, silicon |
|---|---|---|---|---|
| Ethos-U85-256 | int8 | whole graph on the NPU | 200 KB | 0.562 ms |
| Ethos-U55-256 on Cortex-M55-HP | int8 | whole graph on the NPU | 83 KB | 1.592 ms* |
| Ethos-U55-128 on Cortex-M55-HE | int8 | whole graph on the NPU | 83 KB | not measured |

\* Timed by running the program alone on the NPU with the whole program staged in SRAM; a product image that reads the weights from MRAM is not measured.

## Run it

From the repository root:

```bash
# On a DK-E8: the prebuilt image (SEGGER J-Link software, the kit's debug USB port)
python3 -m pip install pylink-square
python3 boards/alif-e8/run.py audio/matchboxnet

# On a laptop: the fp32 model
python3 -m pip install -r catalog/audio/matchboxnet/python/requirements.txt
python3 catalog/audio/matchboxnet/python/demo.py

# Rebuild the image from source (the first build fetches the pinned toolchain)
python3 boards/alif-e8/build.py audio/matchboxnet
```

`boards/alif-e8/README.md` covers inputs; `arm/README.md` covers the C application.

## Limitations

- Scored on Speech Commands only; other microphones, distances and accents are not measured.
- The keyword 'no' is weakest; silence recall is optimistic, scored on recordings training also used.
- Always names a class and fires on music; all-zero input reads unknown, so gate on level or voice activity.
- Non-overlapping 1 s blocks can miss a straddling keyword; for other keywords, replace the head and retrain.
- Int8 scales come from 256 Speech Commands train windows; a hotter microphone clips the input, so recalibrate.

## Source and licence

Licence: Apache-2.0, <https://www.apache.org/licenses/LICENSE-2.0>.

Upstream: <https://github.com/NVIDIA/NeMo>; paper: <https://arxiv.org/abs/2004.08531>.

Weights: Trained here on Speech Commands v2 (CC BY 4.0), 12 classes, through the shipped log-mel front end.

Reference: Majumdar and Ginsburg, MatchboxNet: 1D Time-Channel Separable Convolutional Neural Network Architecture for Speech Commands Recognition, INTERSPEECH 2020.

Reference: Warden, Speech Commands: A Dataset for Limited-Vocabulary Speech Recognition, arXiv preprint, 2018, arxiv.org/abs/1804.03209. CC BY 4.0.

Reference: Panayotov et al., LibriSpeech: an ASR corpus based on public domain audio books, ICASSP 2015, openslr.org/12. CC BY 4.0, one demo sample.

Related: [audio/ds-cnn-s](../../audio/ds-cnn-s/).

Every program, size and measurement: `artifacts.yaml` and `performance.yaml`.
