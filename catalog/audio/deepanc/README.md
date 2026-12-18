<!-- Generated from metadata.yaml, artifacts.yaml and performance.yaml. Do not edit. -->

# DeepANC

**Feedforward active noise cancellation for hearables at a 1 ms hop.** A causal conv and a GRU forecast the noise reaching the ear one hop ahead from the reference mic and emit its inverse.

**Intended use:** Feedforward active noise cancellation in hearables, forecasting the anti-noise signal from a reference microphone.

**On the chip:** A recurrent controller runs whole on the Ethos-U85 from on-chip SRAM every 1 ms hop, state carried between calls.

## On the Alif Ensemble E8

| | |
|---|---|
| Runs on | Ethos-U85-256 at 400 MHz, whole graph on the NPU. The Cortex-M55 packs the reference block with the carried state, then writes the anti-noise and keeps the new state. |
| Board image | `arm/prebuilt/deepanc_alif-e8.elf` with `deepanc_ethosu85.pte` (a16w8). On the board's bundled clip its output differs measurably from the laptop fp32 demo's. |
| Latency | 0.580 ms per model call on silicon, 58.0% of the 1 ms hop; the Cortex-M55 work around the call is not included |
| NPU time | 0.456 ms on silicon |
| Memory | 347 KB of on-chip SRAM, weights included |
| Size | program 285 KB, checkpoint 368 KB, 93.4 K parameters, 1.48 M MACs per call |
| Accuracy, fp32 | Attenuation, recorded noise 2.56 dB (held-out FSD50K and MUSAN noise, test split by uploader and file, 192 four-second segments, anti-noise one hop late); Attenuation, ReverbDB cross-corpus 6.01 dB (BUT ReverbDB room-noise recordings, never trained on, 192 four-second segments, anti-noise one hop late) |
| Accuracy, a16w8 graph on the host | Attenuation, 1 s segments 3.577 dB against 3.593 dB in fp32 |

## Across the NPUs

| NPU | Format | Graph | On-chip SRAM | NPU time, silicon | Note |
|---|---|---|---|---|---|
| Ethos-U85-256 | a16w8 | whole graph on the NPU | 347 KB | 0.456 ms | On the board's bundled clip its output differs measurably from the laptop fp32 demo's. |
| Ethos-U55-256 on Cortex-M55-HP | int8 | whole graph on the NPU | 13 KB | 0.564 ms* | Int8; cancels less than fp32 and misses the fp32 output on the board's bundled clip. |
| Ethos-U55-128 on Cortex-M55-HE | int8 | whole graph on the NPU | 13 KB | not measured | Same int8 quantization as the Ethos-U55-256 program, which misses fp32. |

\* Timed by running the program alone on the NPU with the whole program staged in SRAM; a product image that reads the weights from MRAM is not measured.

## Run it

From the repository root:

```bash
# On a DK-E8: the prebuilt image (SEGGER J-Link software, the kit's debug USB port)
python3 -m pip install pylink-square
python3 boards/alif-e8/run.py audio/deepanc

# On a laptop: the fp32 model
python3 -m pip install -r catalog/audio/deepanc/python/requirements.txt
python3 catalog/audio/deepanc/python/demo.py

# Rebuild the image from source (the first build fetches the pinned toolchain)
python3 boards/alif-e8/build.py audio/deepanc
```

`boards/alif-e8/README.md` covers inputs; `arm/README.md` covers the C application.

## Limitations

- No error mic or run-time adaptation; an NLMS filter with an error mic matches it for far less compute.
- Trained for one fixed primary path at a one-hop output delay; another cup, fit or hop needs a retrain.
- The secondary path is modelled as identity and no estimator ships; identify it offline before use.
- The int8 Ethos-U55 programs cancel less than fp32 and miss the 1 ms hop in the simulator.
- Plan against the recorded-noise figures, not the bundled tonal clip, which is far easier to forecast.

## Source and licence

This model was developed by Analog Devices, Inc. and is licensed under the MIT License.

Licence: MIT, <https://opensource.org/licenses/MIT>.

Trained for this entry; paper: <https://arxiv.org/abs/2006.12098>.

Weights: Trained here on licence-filtered FSD50K noise, MUSAN noise, Speech Commands background noise and generated noise.

Reference: Zhang and Wang, Deep ANC, A Deep Learning Approach to Active Noise Control, https://arxiv.org/abs/2006.12098.

Reference: Kuo and Morgan, Active Noise Control, A Tutorial Review, Proc. IEEE, 1999.

Reference: Fonseca et al., FSD50K, An Open Dataset of Human-Labeled Sound Events, IEEE/ACM TASLP, 2022 (CC0 and CC BY 3.0 clips only).

Reference: Snyder et al., MUSAN, a Music, Speech, and Noise Corpus, 2015 (public-domain and CC BY 3.0 noise only), https://arxiv.org/abs/1510.08484.

Reference: Warden, Speech Commands, A Dataset for Limited-Vocabulary Speech Recognition, 2018 (CC BY 4.0), https://arxiv.org/abs/1804.03209.

Reference: Szoke et al., Building and Evaluation of a Real Room Impulse Response Dataset (BUT ReverbDB), IEEE JSTSP, 2019 (CC BY 4.0).

Every program, size and measurement: `artifacts.yaml` and `performance.yaml`.
