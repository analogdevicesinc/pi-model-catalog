<!-- Generated from metadata.yaml, artifacts.yaml and performance.yaml. Do not edit. -->

# VQ-BeT

**Robot-arm behavior cloning with vector-quantized action tokens.** A GPT-style transformer predicts two residual VQ-VAE codebook indices per step, decoded to an 8-step, 7-D action sequence.

**Intended use:** Research and demonstration of behavior cloning for a robot arm with vector-quantized action tokens.

**On the chip:** The Ethos-U85 runs the transformer and codebook lookups in three partitions from on-chip SRAM; the Ethos-U55 leaves lookups to the Cortex-M55.

## On the Alif Ensemble E8

| | |
|---|---|
| Runs on | Ethos-U85-256 at 400 MHz, 3 NPU partitions; the Cortex-M55 runs `aten::arange`, `aten::argmax`, `aten::ge`, `aten::scalar_tensor`, `aten::sub`, `aten::unsqueeze_copy`, `aten::where`, `dim_order_ops::_to_dim_order_copy`, plus the quantize, dequantize and layout operators between the partitions. The Cortex-M55 hands the 8-step window over unscaled; the decoded actions need no further work. |
| Board image | `arm/prebuilt/vq-bet_alif-e8.elf` with `vq-bet_ethosu85.pte` (int8). Int8; fewer action components land within tolerance than in fp32. |
| Latency | 4.095 ms per model call on silicon, 40.9% of the 10 ms hop; the Cortex-M55 work around the call is not included |
| NPU time | 1.021 ms on silicon |
| Memory | 695 KB of on-chip SRAM, weights included |
| Size | program 671 KB, checkpoint 2.32 MiB, 603 K parameters, 4.62 M MACs per call |
| Accuracy, fp32 | Action components within 5% of range 0.7799 (1,536 held-out windows from the training generator, 86,016 action components); Action MSE 0.0000102 (1,536 held-out windows from the training generator) |
| Accuracy, int8 on the Corstone simulator | Action components within 5% of range 0.7190 against 0.7799 in fp32; Action MSE 0.0001758 against 0.0000102 in fp32 |

## Across the NPUs

| NPU | Format | Graph | On-chip SRAM | NPU time, silicon | Note |
|---|---|---|---|---|---|
| Ethos-U85-256 | int8 | 3 NPU partitions; the Cortex-M55 runs `aten::arange`, `aten::argmax`, `aten::ge`, `aten::scalar_tensor`, `aten::sub`, `aten::unsqueeze_copy`, `aten::where`, `dim_order_ops::_to_dim_order_copy`, plus the quantize, dequantize and layout operators between the partitions | 695 KB | 1.021 ms | Int8; fewer action components land within tolerance than in fp32. |
| Ethos-U55-256 on Cortex-M55-HP | int8 | 8 NPU partitions; the Cortex-M55 runs `aten::arange`, `aten::argmax`, `aten::ge`, `aten::index_select`, `aten::scalar_tensor`, `aten::sub`, `aten::unsqueeze_copy`, `aten::where`, `dim_order_ops::_to_dim_order_copy`, plus the quantize, dequantize and layout operators between the partitions | 89 KB | 6.499 ms* | Its silicon call is longer than the hop, so not real time; accuracy not measured. |

\* Timed by running the program alone on the NPU with the whole program staged in SRAM; a product image that reads the weights from MRAM is not measured.

## Run it

From the repository root:

```bash
# On a DK-E8: the prebuilt image (SEGGER J-Link software, the kit's debug USB port)
python3 -m pip install pylink-square
python3 boards/alif-e8/run.py robotics/vq-bet

# On a laptop: the fp32 model
python3 -m pip install -r catalog/robotics/vq-bet/python/requirements.txt
python3 catalog/robotics/vq-bet/python/demo.py

# Rebuild the image from source (the first build fetches the pinned toolchain)
python3 boards/alif-e8/build.py robotics/vq-bet
```

`boards/alif-e8/README.md` covers inputs; `arm/README.md` covers the C application.

## Limitations

- Synthetic-trained on scripted demonstrations, no robot or simulator in the loop; retrain on task data.
- Scored on held-out windows from the training generator, not recorded data; read accuracy as an upper bound.
- The Ethos-U85 int8 program is less accurate than fp32; the laptop demo runs fp32.
- 128-entry codebooks and a fixed 8-step horizon limit the action vocabulary and sequence length.
- No vision encoder; camera observations need a separate image backbone.

## Source and licence

This model was developed by Analog Devices, Inc. and is licensed under the MIT License.

Licence: MIT, <https://opensource.org/licenses/MIT>.

Trained for this entry; paper: <https://arxiv.org/abs/2403.03181>.

Weights: Trained here on scripted pick, push, stack and free-motion demonstrations.

Reference: Lee et al., Behavior Generation with Latent Actions, ICML 2024.

Related: [robotics/diffusion-policy](../../robotics/diffusion-policy/).

Every program, size and measurement: `artifacts.yaml` and `performance.yaml`.
