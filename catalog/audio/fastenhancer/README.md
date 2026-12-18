<!-- Generated from metadata.yaml, artifacts.yaml and performance.yaml. Do not edit. -->

# FastEnhancer-S

**Streaming speech enhancement with 16 ms of delay.** Convolutions encode each spectrum, a GRU tracks every band through time and attention compares bands, to predict a complex mask.

**Intended use:** Low-delay noise suppression for speech, for calls, headsets and voice front ends.

**On the chip:** A GRU and attention enhancer runs whole on the Ethos-U85 each 16 ms hop from on-chip SRAM, state carried between calls.

> **Licence: MIT.** The upstream weights are trained on DEMAND, whose terms are share-alike.

## On the Alif Ensemble E8

| | |
|---|---|
| Runs on | Ethos-U85-256 at 400 MHz, whole graph on the NPU. The Cortex-M55 runs the STFT and compression before the NPU, then applies the mask and overlap-adds. |
| Board image | `arm/prebuilt/fastenhancer_alif-e8.elf` with `fastenhancer_ethosu85.pte` (int8) |
| Latency | 1.585 ms per model call on silicon, 9.9% of the 16 ms hop; the Cortex-M55 work around the call is not included |
| NPU time | 1.304 ms on silicon |
| Memory | 414 KB of on-chip SRAM, weights included |
| Size | program 319 KB, checkpoint 839 KB, 194 K parameters, 9.17 M MACs per call |
| Accuracy, fp32 | PESQ-WB 1.8541 MOS-LQO, SI-SDR improvement 4.7978 dB (enh-green-v1, LibriSpeech test-clean speech over FSD50K CC0 / CC BY eval-split noise) |
| Accuracy, int8 graph on the host | PESQ-WB 1.8311 MOS-LQO against 1.8541 MOS-LQO in fp32; STOI 0.8624 against 0.8647 in fp32 |

## Run it

From the repository root:

```bash
# On a DK-E8: the prebuilt image (SEGGER J-Link software, the kit's debug USB port)
python3 -m pip install pylink-square
python3 boards/alif-e8/run.py audio/fastenhancer

# On a laptop: the fp32 model
python3 -m pip install -r catalog/audio/fastenhancer/python/requirements.txt
python3 catalog/audio/fastenhancer/python/demo.py

# Rebuild the image from source (the first build fetches the pinned toolchain)
python3 boards/alif-e8/build.py audio/fastenhancer
```

`boards/alif-e8/README.md` covers inputs; `arm/README.md` covers the C application.

## Limitations

- On enh-green-v1 audio/nsnet2 and audio/gtcrn score higher, and STOI barely moves from the unprocessed input.
- The VBD-style rows reuse the test speakers upstream validated on, so they are an upper bound for speech.
- At input 24 dB down, STOI and SI-SDR fall below the unprocessed input. Put gain control ahead of it.
- Alters clean speech more than audio/nsnet2; steady tones and same-voice babble pass through.
- Weights are the authors' VoiceBank-DEMAND checkpoint (DEMAND is CC BY-SA 3.0). Ethos-U85 only.

## Source and licence

Licence: MIT, <https://github.com/aask1357/fastenhancer/blob/main/LICENSE>.

Upstream: <https://github.com/aask1357/fastenhancer>; paper: <https://arxiv.org/abs/2509.21867>.

Weights: The authors' released FastEnhancer-S VoiceBank-DEMAND checkpoint, weights unchanged.

Reference: Ahn, Han, Woo and Kim, FastEnhancer, Speed-Optimized Streaming Neural Speech Enhancement, ICASSP 2026.

Reference: Valentini-Botinhao, Noisy speech database for training speech enhancement algorithms and TTS models, University of Edinburgh, 2017 (CC BY 4.0; the upstream training set, and the clean test utterances).

Reference: Veaux, Yamagishi and MacDonald, CSTR VCTK Corpus, English Multi-speaker Corpus for CSTR Voice Cloning Toolkit, University of Edinburgh, 2019 (CC BY 4.0).

Reference: Thiemann, Ito and Vincent, DEMAND, Diverse Environments Multichannel Acoustic Noise Database, 2013 (CC BY 4.0 rights field, CC BY-SA 3.0 description; upstream training noise only).

Reference: Panayotov et al., LibriSpeech, an ASR corpus based on public domain audio books, ICASSP 2015 (CC BY 4.0).

Reference: Fonseca et al., FSD50K, an Open Dataset of Human-Labeled Sound Events, IEEE/ACM TASLP 2022 (CC0 and CC BY clips only).

Related: [audio/gtcrn](../../audio/gtcrn/), [audio/nsnet2](../../audio/nsnet2/).

Every program, size and measurement: `artifacts.yaml` and `performance.yaml`.
