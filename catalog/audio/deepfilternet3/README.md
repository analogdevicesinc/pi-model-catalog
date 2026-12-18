<!-- Generated from metadata.yaml, artifacts.yaml and performance.yaml. Do not edit. -->

# DeepFilterNet3

**Full-band 48 kHz speech enhancement with a hybrid DSP and neural network.** A conv encoder and two GRU decoders predict an ERB gain and a 5-tap complex deep filter per 10 ms hop, applied to the STFT.

**Intended use:** Removing background noise from full-band speech in real time, for calls, headsets and voice capture.

**On the chip:** The whole streaming network runs on the Ethos-U85 from on-chip SRAM each 10 ms hop, its GRU state carried between calls.

> **Licence: MIT.** The terms of the upstream DNS Challenge 4 training mixtures are not published, and their noise includes DEMAND clips (CC BY-SA 3.0). The upstream weights are trained on DEMAND, whose terms are share-alike.

## On the Alif Ensemble E8

| | |
|---|---|
| Runs on | Ethos-U85-256 at 400 MHz, whole graph on the NPU. The Cortex-M55 runs the STFT and ERB features, then applies the mask, the deep filter and the inverse STFT. |
| Board image | `arm/prebuilt/deepfilternet3_alif-e8.elf` with `deepfilternet3_ethosu85.pte` (int8); needs all 8 MiB of SRAM, SRAM1 powered |
| Latency | 1.425 ms per model call on silicon, 14.3% of the 10 ms hop; the Cortex-M55 work around the call is not included |
| NPU time | 1.270 ms on silicon |
| Memory | 2,394 KB of on-chip SRAM, weights included |
| Size | program 2.26 MiB, checkpoint 8.31 MiB, 2.14 M parameters, 5.39 M MACs per call |
| Accuracy, fp32 | SI-SDR improvement 8.9040 dB, PESQ-wb improvement 0.816 (LibriSpeech test-clean x FSD50K eval-split noise, -5 to 15 dB, 16 kHz upsampled to 48 kHz, out of corpus) |
| Accuracy, int8 graph on the host | PESQ-wb improvement 0.753 against 0.816 in fp32; SI-SDR 13.5800 dB against 13.9370 dB in fp32 |

## Run it

From the repository root:

```bash
# On a DK-E8: the prebuilt image (SEGGER J-Link software, the kit's debug USB port)
python3 -m pip install pylink-square
python3 boards/alif-e8/run.py audio/deepfilternet3

# On a laptop: the fp32 model
python3 -m pip install -r catalog/audio/deepfilternet3/python/requirements.txt
python3 catalog/audio/deepfilternet3/python/demo.py

# Rebuild the image from source (the first build fetches the pinned toolchain)
python3 boards/alif-e8/build.py audio/deepfilternet3
```

`boards/alif-e8/README.md` covers inputs; `arm/README.md` covers the C application.

## Limitations

- Very quiet input is suppressed rather than cleaned; check gain staging before low-level use.
- Music, alarms and steady tones are suppressed as noise; gate upstream if they must pass.
- Upstream training data is not inspectable and may share sources with the benchmark; read it as an upper bound.
- Benchmarked on 16 kHz speech upsampled to 48 kHz; quality above 8 kHz is not measured.
- English-centric training; moderate reverberation only, so long-T60 rooms need dereverberation first.

## Source and licence

Licence: MIT, <https://github.com/Rikorose/DeepFilterNet/blob/main/LICENSE>. The terms of the upstream DNS Challenge 4 training mixtures are not published, and their noise includes DEMAND clips (CC BY-SA 3.0).

Upstream: <https://github.com/Rikorose/DeepFilterNet>; paper: <https://arxiv.org/abs/2305.08957>.

Weights: Upstream DeepFilterNet3 checkpoint, shipped unmodified.

Reference: Schroeter et al., "DeepFilterNet: Perceptually Motivated Real-Time Speech Enhancement," https://arxiv.org/abs/2305.08957.

Reference: Dubey et al., ICASSP 2022 Deep Noise Suppression Challenge (upstream training data; terms of the mixtures not published).

Reference: Thiemann, Ito and Vincent, DEMAND, Diverse Environments Multichannel Acoustic Noise Database, 2013 (CC BY 4.0 rights field, CC BY-SA 3.0 description; part of the upstream training noise only).

Reference: Veaux, Yamagishi and MacDonald, CSTR VCTK Corpus, English Multi-speaker Corpus for CSTR Voice Cloning Toolkit, University of Edinburgh, 2019 (CC BY 4.0; calibration speech).

Reference: Fonseca et al., FSD50K: an Open Dataset of Human-Labeled Sound Events, IEEE/ACM TASLP 2022 (CC0 and CC BY clips only; calibration and benchmark noise).

Reference: Panayotov et al., LibriSpeech: an ASR corpus based on public domain audio books, ICASSP 2015 (CC BY 4.0; benchmark speech and the bundled samples' speech).

Related: [audio/gtcrn](../../audio/gtcrn/), [audio/nsnet2](../../audio/nsnet2/), [audio/rnnoise](../../audio/rnnoise/).

Every program, size and measurement: `artifacts.yaml` and `performance.yaml`.
