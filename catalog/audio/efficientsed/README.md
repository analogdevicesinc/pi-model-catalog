<!-- Generated from metadata.yaml, artifacts.yaml and performance.yaml. Do not edit. -->

# EfficientSED fmn04+TF

**Frame-level sound event detection over 447 AudioSet classes.** A width-0.4 MobileNetV3 reads a 10 s log-mel window and a two-layer rotary-attention head scores every 40 ms frame.

**Intended use:** Detecting which sound events occur in an audio clip and when each one starts and ends.

**On the chip:** A CNN with a rotary-attention head runs whole on the Ethos-U85 as an a16w8 program, sigmoids and softmaxes at 8-bit activations.

## On the Alif Ensemble E8

| | |
|---|---|
| Runs on | Ethos-U85-256 at 400 MHz, whole graph on the NPU. The Cortex-M55 computes the log-mel window, then median-filters and thresholds the logits into events. |
| Board image | `arm/prebuilt/efficientsed_alif-e8.elf` with `efficientsed_ethosu85.pte` (a16w8); needs all 8 MiB of SRAM, SRAM1 powered |
| Latency | 134.8 ms per model call on silicon, 7 calls per second; the Cortex-M55 work around the call is not included |
| Memory | 6,969 KB of on-chip SRAM, weights and command stream read in place from MRAM |
| Size | program 1.23 MiB, checkpoint 3.44 MiB, 865 K parameters, 294 M MACs per call |
| Accuracy, fp32 | Clip mAP 0.5041 (FSD50K eval, CC0 and CC BY clips, 150 classes shared with AudioSet tagging, clip score the max over frames) |
| Accuracy, a16w8 graph on the host | Clip mAP 0.4973 against 0.5041 in fp32 |

## Run it

From the repository root:

```bash
# On a DK-E8: the prebuilt image (SEGGER J-Link software, the kit's debug USB port)
python3 -m pip install pylink-square
python3 boards/alif-e8/run.py audio/efficientsed

# On a laptop: the fp32 model
python3 -m pip install -r catalog/audio/efficientsed/python/requirements.txt
python3 catalog/audio/efficientsed/python/demo.py

# Rebuild the image from source (the first build fetches the pinned toolchain)
python3 boards/alif-e8/build.py audio/efficientsed
```

`boards/alif-e8/README.md` covers inputs; `arm/README.md` covers the C application.

## Limitations

- No 8-bit or Ethos-U55 program; at 8-bit activations the network loses more than a quarter of its FSD50K mAP.
- An idle input is not silent; faint white noise reads as Background noise. Gate on input level.
- Finds under a fifth of assembled-scene events, few over steady sound; a level detector told the class wins.
- One threshold serves all 447 classes, unevenly calibrated; no instrument classes, so instruments read Music.
- Not streaming (10 s windows). Clip tagging ties audio/efficientat-mn04 run on its own training front end.

## Source and licence

Licence: MIT, <https://github.com/theMoro/EfficientSED/blob/main/LICENSE>.

Upstream: <https://github.com/theMoro/EfficientSED>; paper: <https://arxiv.org/abs/2503.11373>.

Weights: The authors' AudioSet Strong checkpoint fmn04+tf-104, unused clip-level head removed.

Reference: Morocutti et al., Exploring Performance-Complexity Trade-Offs in Sound Event Detection Models, EUSIPCO 2025 (code and checkpoint MIT).

Reference: Gemmeke et al., Audio Set, ICASSP 2017; Hershey et al., temporally-strong labels, ICASSP 2021 (labels CC BY 4.0; upstream training only).

Reference: Fonseca et al., FSD50K, an Open Dataset of Human-Labeled Sound Events, IEEE/ACM TASLP 2022 (CC0 and CC BY clips only).

Reference: Panayotov et al., LibriSpeech, an ASR corpus based on public domain audio books, ICASSP 2015 (CC BY 4.0).

Related: [audio/efficientat-mn04](../../audio/efficientat-mn04/), [audio/yamnet](../../audio/yamnet/).

Every program, size and measurement: `artifacts.yaml` and `performance.yaml`.
