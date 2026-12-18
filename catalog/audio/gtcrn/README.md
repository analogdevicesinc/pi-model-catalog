<!-- Generated from metadata.yaml, artifacts.yaml and performance.yaml. Do not edit. -->

# GTCRN

**Streaming speech enhancement with a tiny recurrent mask network.** A small grouped temporal convolutional recurrent network predicts a complex mask for each 16 ms STFT frame, applied between a fixed STFT and inverse STFT.

**Intended use:** Streaming noise suppression for wideband speech on devices with very little compute.

**On the chip:** A recurrent enhancer runs whole on the Ethos-U85 from on-chip SRAM, one frame per call, its state carried as program input and output.

## On the Alif Ensemble E8

| | |
|---|---|
| Runs on | Ethos-U85-256 at 400 MHz, whole graph on the NPU. The Cortex-M55 runs the STFT, applies the complex mask, runs the inverse STFT and carries the state. |
| Board image | `arm/prebuilt/gtcrn_alif-e8.elf` with `gtcrn_ethosu85.pte` (a16w8) |
| Latency | 6.674 ms per model call on silicon, 41.7% of the 16 ms hop; the Cortex-M55 work around the call is not included |
| NPU time | 1.184 ms on silicon |
| Memory | 879 KB of on-chip SRAM, weights included |
| Size | program 601 KB, checkpoint 566 KB, 48.2 K parameters, 448 K MACs per call |
| Accuracy, fp32 | SI-SDR improvement 6.6617 dB (VCTK speakers p232 and p257 under FSD50K noise at 2.5 to 17.5 dB SNR (VBD-style test)) |
| Accuracy, a16w8 graph on the host | SI-SDR improvement 6.7478 dB against 6.6617 dB in fp32 |

## Run it

From the repository root:

```bash
# On a DK-E8: the prebuilt image (SEGGER J-Link software, the kit's debug USB port)
python3 -m pip install pylink-square
python3 boards/alif-e8/run.py audio/gtcrn

# On a laptop: the fp32 model
python3 -m pip install -r catalog/audio/gtcrn/python/requirements.txt
python3 catalog/audio/gtcrn/python/demo.py

# Rebuild the image from source (the first build fetches the pinned toolchain)
python3 boards/alif-e8/build.py audio/gtcrn
```

`boards/alif-e8/README.md` covers inputs; `arm/README.md` covers the C application.

## Limitations

- No Ethos-U55 program; 8-bit activations lose the mask, so only a 16-bit-activation program ships.
- Gain depends on input level; on one test mixture, 40 dB quieter keeps most but not all of it.
- The program's 16-bit input scale was calibrated on speech up to -10 dBFS; louder input saturates it.
- 16 kHz near-field speech; transient broadband noise is harder than stationary noise.
- Test noise is Freesound audio, as is part of DNS3's training noise, so the test figures are an upper bound.

## Source and licence

Licence: MIT, <https://github.com/Xiaobin-Rong/gtcrn/blob/main/LICENSE>.

Upstream: <https://github.com/Xiaobin-Rong/gtcrn>; paper: <https://ieeexplore.ieee.org/document/10448310>.

Weights: Upstream checkpoint trained on DNS Challenge 3, shipped unmodified.

Reference: Rong et al., GTCRN: A Speech Enhancement Model Requiring Ultralow Computational Resources, ICASSP 2024.

Reference: Panayotov et al., LibriSpeech: an ASR corpus based on public domain audio books, ICASSP 2015 (CC BY 4.0; calibration speech and the bundled samples' speech).

Reference: Fonseca et al., FSD50K: an Open Dataset of Human-Labeled Sound Events, IEEE/ACM TASLP 2022 (CC0 and CC BY clips only; calibration noise and the bundled samples' noise).

Reference: Veaux, Yamagishi and MacDonald, CSTR VCTK Corpus, English Multi-speaker Corpus for CSTR Voice Cloning Toolkit, University of Edinburgh, 2019 (CC BY 4.0; test speech).

Related: [audio/deepfilternet3](../../audio/deepfilternet3/).

Every program, size and measurement: `artifacts.yaml` and `performance.yaml`.
