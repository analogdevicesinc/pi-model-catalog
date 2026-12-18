<!-- Generated from metadata.yaml, artifacts.yaml and performance.yaml. Do not edit. -->

# YAMNet

**AudioSet sound tagging over 521 classes, with a 1024-D audio embedding.** Google's YAMNet, a MobileNetV1 over log-mel patches, scores each patch against the AudioSet classes and returns an embedding.

**Intended use:** Tagging the sounds in audio and producing an audio embedding that other classifiers can build on.

**On the chip:** The whole MobileNetV1 runs on the Ethos-U85 from on-chip SRAM with 16-bit activations, one call per streaming hop.

## On the Alif Ensemble E8

| | |
|---|---|
| Runs on | Ethos-U85-256 at 400 MHz, whole graph on the NPU. The Cortex-M55 builds the log-mel patch from 10 ms frames, then applies the sigmoid and ranks the tags. |
| Board image | `arm/prebuilt/yamnet_alif-e8.elf` with `yamnet_ethosu85.pte` (a16w8); needs all 8 MiB of SRAM, SRAM1 powered |
| Latency | 5.391 ms per model call on silicon, 1.1% of the 480 ms hop; the Cortex-M55 work around the call is not included |
| NPU time | 3.749 ms on silicon |
| Memory | 4,547 KB of on-chip SRAM, weights included |
| Size | program 3.85 MiB, checkpoint 6.49 MiB, 3.72 M parameters, 69.4 M MACs per call |
| Accuracy, int8 checkpoint | mAP 0.4252 (FSD50K evaluation split, CC0 and CC BY clips, the 176 classes that are YAMNet outputs, clip score the mean of patch scores) |
| Accuracy, a16w8 graph on the host | mAP 0.4304 against 0.4313 in fp32; Top-1 same as fp32, per clip 0.9678 |

## Run it

From the repository root:

```bash
# On a DK-E8: the prebuilt image (SEGGER J-Link software, the kit's debug USB port)
python3 -m pip install pylink-square
python3 boards/alif-e8/run.py audio/yamnet

# On a laptop: the int8 model
python3 -m pip install -r catalog/audio/yamnet/python/requirements.txt
python3 catalog/audio/yamnet/python/demo.py

# Rebuild the image from source (the first build fetches the pinned toolchain)
python3 boards/alif-e8/build.py audio/yamnet
```

`boards/alif-e8/README.md` covers inputs; `arm/README.md` covers the C application.

## Limitations

- Accuracy is measured on FSD50K's CC0 and CC BY eval clips, not AudioSet; score the classes your product needs.
- Clip-mean scores bury short events; read the per-patch top tag for events under a second.
- Scores are uncalibrated multilabel confidences; set a threshold per class for your deployment.
- Classes are coarse for fine-grained tasks; train a head on the 1024-D embedding instead.
- No Ethos-U55 program ships; the network runs on the Ethos-U85 only.

## Source and licence

Licence: Apache-2.0, <https://www.apache.org/licenses/LICENSE-2.0>.

Upstream: <https://github.com/tensorflow/models/tree/master/research/audioset/yamnet>; paper: <https://arxiv.org/abs/1609.09430>.

Weights: Google's AudioSet YAMNet checkpoint, unmodified, via a tf2onnx conversion.

Reference: Hershey et al., CNN Architectures for Large-Scale Audio Classification, ICASSP 2017.

Reference: Gemmeke et al., Audio Set, ICASSP 2017.

Reference: Fonseca et al., FSD50K, IEEE/ACM TASLP 2022 (CC0 and CC BY clips; calibration and evaluation).

Reference: Panayotov et al., LibriSpeech, ICASSP 2015 (CC BY 4.0; the bundled speech clip and int8 ONNX calibration).

Reference: Howard et al., MobileNets, 2017.

Related: [audio/efficientat-mn04](../../audio/efficientat-mn04/).

Every program, size and measurement: `artifacts.yaml` and `performance.yaml`.
