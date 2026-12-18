<!-- Generated from metadata.yaml, artifacts.yaml and performance.yaml. Do not edit. -->

# NSNet2

**Real-time STFT-domain speech noise suppression with stacked GRUs.** Two 400-unit GRUs read each frame's 257-bin STFT magnitude and predict a per-bin mask that is applied to the noisy spectrum.

**Intended use:** Real-time noise suppression for speech in calls and voice capture.

**On the chip:** Both GRUs run whole on the Ethos-U85 each 10 ms hop, their state passed in and out of every call.

## On the Alif Ensemble E8

| | |
|---|---|
| Runs on | Ethos-U85-256 at 400 MHz, whole graph on the NPU. The Cortex-M55 runs the 512-point STFT, applies the mask, then the inverse FFT and overlap-add. |
| Board image | `arm/prebuilt/nsnet2_alif-e8.elf` with `nsnet2_ethosu85.pte` (int8); needs all 8 MiB of SRAM, SRAM1 powered |
| Latency | 0.462 ms per model call on silicon, 4.6% of the 10 ms hop; the Cortex-M55 work around the call is not included |
| NPU time | 0.363 ms on silicon |
| Memory | 2,133 KB of on-chip SRAM, weights included |
| Size | program 2.07 MiB, checkpoint 7.08 MiB, 1.86 M parameters, 1.85 M MACs per call |
| Accuracy, fp32 | SI-SDR improvement 8.1281 dB, PESQ-wb 2.4691 (VCTK speakers p232 and p257 under FSD50K noise at 2.5 to 17.5 dB SNR (VBD-style test)) |
| Accuracy, int8 graph on the host | SI-SDR improvement (100 mixtures) 6.6988 dB against 7.4313 dB in fp32 |

## Across the NPUs

| NPU | Format | Graph | On-chip SRAM | NPU time, silicon | Note |
|---|---|---|---|---|---|
| Ethos-U85-256 | int8 | whole graph on the NPU | 2,133 KB | 0.363 ms |   |
| Ethos-U55-256 on Cortex-M55-HP | int8 | whole graph on the NPU | 13 KB | 0.688 ms* |   |
| Ethos-U55-128 on Cortex-M55-HE | int8 | whole graph on the NPU | 13 KB | not measured | Its only whole-call measurement, on the FVP, is longer than the 10 ms hop. |

\* Timed by running the program alone on the NPU with the whole program staged in SRAM; a product image that reads the weights from MRAM is not measured.

## Run it

From the repository root:

```bash
# On a DK-E8: the prebuilt image (SEGGER J-Link software, the kit's debug USB port)
python3 -m pip install pylink-square
python3 boards/alif-e8/run.py audio/nsnet2

# On a laptop: the fp32 model
python3 -m pip install -r catalog/audio/nsnet2/python/requirements.txt
python3 catalog/audio/nsnet2/python/demo.py

# Rebuild the image from source (the first build fetches the pinned toolchain)
python3 boards/alif-e8/build.py audio/nsnet2
```

`boards/alif-e8/README.md` covers inputs; `arm/README.md` covers the C application.

## Limitations

- Headline is VCTK speech under FSD50K noise built the VoiceBank-DEMAND way, not that benchmark's recordings.
- Test speech and noise are held-out speakers and clips of the training corpora; no cross-corpus score.
- The int8 programs keep less of the gain than fp32; the input and both GRU states share one int8 scale.
- Magnitude-only mask; sustained tones are removed as noise and short clicks are confused with speech onsets.
- The 400-unit GRUs are large for small MCUs; the DK-E8 image needs all 8 MiB of SRAM.

## Source and licence

Licence: MIT, <https://opensource.org/licenses/MIT>.

Upstream: <https://github.com/microsoft/DNS-Challenge>; paper: <https://arxiv.org/abs/2008.06412>.

Weights: Trained here on LibriSpeech and VCTK speech over FSD50K, MUSAN and Speech Commands noise in simulated rooms.

Reference: Braun and Tashev, Data Augmentation and Loss Normalization for Deep Noise Suppression, SPECOM 2020 (NSNet2).

Reference: Xia et al., Weighted Speech Distortion Losses for Neural-Network-Based Real-Time Speech Enhancement, ICASSP 2020.

Reference: Panayotov et al., LibriSpeech, an ASR corpus based on public domain audio books, ICASSP 2015 (CC BY 4.0).

Reference: Veaux, Yamagishi and MacDonald, CSTR VCTK Corpus, English Multi-speaker Corpus for CSTR Voice Cloning Toolkit, University of Edinburgh, 2019 (CC BY 4.0).

Reference: Valentini-Botinhao et al., Noisy speech database for training speech enhancement algorithms and TTS models, University of Edinburgh, 2017 (test utterance ids only).

Reference: Fonseca et al., FSD50K, an Open Dataset of Human-Labeled Sound Events, IEEE/ACM TASLP 2022 (CC0 and CC BY clips only).

Reference: Snyder et al., MUSAN, a Music, Speech, and Noise Corpus, arXiv preprint, 2015 (public domain and CC BY 3.0 noise files only).

Reference: Warden, Speech Commands, a Dataset for Limited-Vocabulary Speech Recognition, arXiv preprint, 2018 (CC BY 4.0).

Reference: Ko et al., A study on data augmentation of reverberant speech for robust speech recognition, ICASSP 2017 (simulated room responses, Apache 2.0).

Related: [audio/rnnoise](../../audio/rnnoise/), [audio/gtcrn](../../audio/gtcrn/).

Every program, size and measurement: `artifacts.yaml` and `performance.yaml`.
