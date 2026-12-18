<!-- Generated from metadata.yaml, artifacts.yaml and performance.yaml. Do not edit. -->

# Pitch-CNN

**Monophonic pitch tracking with CREPE-tiny.** Six convolution blocks read a normalised 64 ms window of raw audio and score 360 pitch bins, decoded to a frequency in Hz and a voicing confidence.

**Intended use:** Tracking the pitch of a single voice or instrument, for tuners, music tools and voice analysis.

**On the chip:** The whole graph runs on the Ethos-U85 from on-chip SRAM, and on both Ethos-U55s with weights read in place from MRAM.

## On the Alif Ensemble E8

| | |
|---|---|
| Runs on | Ethos-U85-256 at 400 MHz, whole graph on the NPU. The Cortex-M55 normalises each window, then decodes the 360 activations to Hz and a voicing confidence. |
| Board image | `arm/prebuilt/pitch-cnn_alif-e8.elf` with `pitch-cnn_ethosu85.pte` (int8) |
| Latency | 26.84 ms per model call on silicon, 268.4% of the 10 ms hop; the Cortex-M55 work around the call is not included |
| NPU time | 26.76 ms on silicon |
| Memory | 684 KB of on-chip SRAM, weights included |
| Size | program 617 KB, checkpoint 1.87 MiB, 487 K parameters, 36.8 M MACs per call |
| Accuracy, fp32 | Raw pitch accuracy within 50 cents 0.8589 (PTDB-TUG voiced frames from all 20 speakers, a corpus the weights never saw) |
| Accuracy, int8 graph on the host | Raw pitch accuracy within 50 cents 0.8607 against 0.8589 in fp32 |

## Across the NPUs

| NPU | Format | Graph | On-chip SRAM | NPU time, silicon |
|---|---|---|---|---|
| Ethos-U85-256 | int8 | whole graph on the NPU | 684 KB | 26.76 ms |
| Ethos-U55-256 on Cortex-M55-HP | int8 | whole graph on the NPU | 152 KB | 11.82 ms* |
| Ethos-U55-128 on Cortex-M55-HE | int8 | whole graph on the NPU | 152 KB | not measured |

\* Timed by running the program alone on the NPU with the whole program staged in SRAM; a product image that reads the weights from MRAM is not measured.

## Run it

From the repository root:

```bash
# On a DK-E8: the prebuilt image (SEGGER J-Link software, the kit's debug USB port)
python3 -m pip install pylink-square
python3 boards/alif-e8/run.py audio/pitch-cnn

# On a laptop: the fp32 model
python3 -m pip install -r catalog/audio/pitch-cnn/python/requirements.txt
python3 catalog/audio/pitch-cnn/python/demo.py

# Rebuild the image from source (the first build fetches the pinned toolchain)
python3 boards/alif-e8/build.py audio/pitch-cnn
```

`boards/alif-e8/README.md` covers inputs; `arm/README.md` covers the C application.

## Limitations

- Monophonic, one answer per 64 ms window; a chord gives one note and faster pitch changes are averaged.
- Roughly one voiced frame in seven misses by more than 50 cents; some misses are octave errors.
- Below the CREPE authors' weights on pitch accuracy and voiced recall, with fewer false alarms.
- Measured on close-mic read speech; singing, instruments and far-field capture are not covered.
- One call takes longer than the 10 ms hop on every NPU; track at a coarser hop to keep up live.

## Source and licence

This model was developed by Analog Devices, Inc. and is licensed under the MIT License.

Licence: MIT, <https://opensource.org/licenses/MIT>.

Trained for this entry; paper: <https://arxiv.org/abs/1802.06182>.

Weights: CREPE-tiny trained from scratch on NSynth, WORLD-resynthesised LibriSpeech and VCTK, tones and FSD50K noise.

Reference: Kim et al., CREPE, A Convolutional Representation for Pitch Estimation, ICASSP 2018.

Reference: Engel et al., Neural Audio Synthesis of Musical Notes with WaveNet Autoencoders, ICML 2017 (NSynth, CC BY 4.0).

Reference: Panayotov et al., LibriSpeech, an ASR corpus based on public domain audio books, ICASSP 2015 (CC BY 4.0).

Reference: Yamagishi et al., CSTR VCTK Corpus, University of Edinburgh, 2019, https://datashare.ed.ac.uk/handle/10283/3443 (CC BY 4.0).

Reference: Fonseca et al., FSD50K, an Open Dataset of Human-Labeled Sound Events, IEEE/ACM TASLP 2022 (CC0 and CC BY clips only).

Reference: Ko et al., A study on data augmentation of reverberant speech for robust speech recognition, ICASSP 2017 (simulated room responses, Apache 2.0).

Reference: Morise et al., WORLD, a vocoder-based high-quality speech synthesis system for real-time applications, IEICE 2016.

Reference: Pirker et al., A Pitch Tracking Corpus with Evaluation on Multipitch Tracking Scenario (PTDB-TUG), Interspeech 2011.

Every program, size and measurement: `artifacts.yaml` and `performance.yaml`.
