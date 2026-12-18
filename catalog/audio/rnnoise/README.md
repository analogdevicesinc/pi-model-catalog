<!-- Generated from metadata.yaml, artifacts.yaml and performance.yaml. Do not edit. -->

# RNNoise

**Real-time 48 kHz speech noise suppression with per-band gains.** A DSP front end summarises each 10 ms frame in 65 features; two Conv1d layers and three GRUs predict 32 band gains and a voice probability.

**Intended use:** Real-time noise suppression for full-band speech in calls and voice capture.

**On the chip:** A three-GRU network runs whole on the Ethos-U85 from on-chip SRAM each 10 ms hop, state carried between calls.

> **Licence: LicenseRef-ADI-BSD3-SA4 (copyleft).** Any distribution must comply with the applicable CC BY-SA 4.0 share-alike terms.

## On the Alif Ensemble E8

| | |
|---|---|
| Runs on | Ethos-U85-256 at 400 MHz, whole graph on the NPU. The Cortex-M55 computes the features and pitch, then applies the band gains and overlap-adds the audio. |
| Board image | `arm/prebuilt/rnnoise_alif-e8.elf` with `rnnoise_ethosu85.pte` (int8); needs all 8 MiB of SRAM, SRAM1 powered |
| Latency | 0.620 ms per model call on silicon, 6.2% of the 10 ms hop; the Cortex-M55 work around the call is not included |
| NPU time | 0.505 ms on silicon |
| Memory | 2,934 KB of on-chip SRAM, weights included |
| Size | program 2.85 MiB, checkpoint 11 MiB, 2.88 M parameters, 2.93 M MACs per call |
| Accuracy, fp32 | PESQ-wb 2.0161, SI-SDR improvement 2.4747 dB (VBD-style test (VCTK p232/p257 under FSD50K CC0/CC BY noise), all 824 pairs, resampled 16 kHz to 48 kHz and back) |
| Accuracy, int8 graph on the host | PESQ-wb 1.9944 against 2.0161 in fp32 |

## Run it

From the repository root:

```bash
# On a DK-E8: the prebuilt image (SEGGER J-Link software, the kit's debug USB port)
python3 -m pip install pylink-square
python3 boards/alif-e8/run.py audio/rnnoise

# On a laptop: the fp32 model
python3 -m pip install -r catalog/audio/rnnoise/python/requirements.txt
python3 catalog/audio/rnnoise/python/demo.py

# Rebuild the image from source (the first build fetches the pinned toolchain)
python3 boards/alif-e8/build.py audio/rnnoise
```

`boards/alif-e8/README.md` covers inputs; `arm/README.md` covers the C application.

## Limitations

- Lowers intelligibility (STOI) against the unprocessed mixture; use it for listener comfort, not ASR.
- Worse than doing nothing on about 30 percent of test clips, and it distorts clean speech.
- Measured on 16 kHz speech upsampled to 48 kHz; full-band accuracy is not measured.
- A speech denoiser; tones, music and other non-speech sources are suppressed as noise.
- No Ethos-U55 program ships. Output lags the input by 20 ms, two hops.

## Source and licence

Licence: LicenseRef-ADI-BSD3-SA4, the BSD 3-Clause License with one added term; the text is in [LICENSE](LICENSE). Any distribution must comply with the applicable CC BY-SA 4.0 share-alike terms. Base licence: <https://github.com/xiph/rnnoise/blob/main/COPYING>.

Upstream: <https://github.com/xiph/rnnoise>; paper: <https://arxiv.org/abs/1709.08243>.

Weights: Xiph's v0.2 checkpoint rnnoise10Ga_12.pth, unmodified.

Reference: Valin, A Hybrid DSP/Deep Learning Approach to Real-Time Full-Band Speech Enhancement, 2018.

Reference: Veaux, Yamagishi and MacDonald, CSTR VCTK Corpus, English Multi-speaker Corpus for CSTR Voice Cloning Toolkit, University of Edinburgh, 2019 (CC BY 4.0).

Reference: Valentini-Botinhao et al., Noisy speech database for training speech enhancement algorithms and TTS models, University of Edinburgh, 2017 (test utterance ids only).

Reference: Fonseca et al., FSD50K, an Open Dataset of Human-Labeled Sound Events, IEEE/ACM TASLP 2022 (CC0 and CC BY clips only).

Reference: Panayotov et al., LibriSpeech, an ASR corpus based on public domain audio books, ICASSP 2015 (CC BY 4.0).

Related: [audio/gtcrn](../../audio/gtcrn/), [audio/nsnet2](../../audio/nsnet2/), [audio/deepfilternet3](../../audio/deepfilternet3/).

Every program, size and measurement: `artifacts.yaml` and `performance.yaml`.
