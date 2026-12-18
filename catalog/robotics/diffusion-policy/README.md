<!-- Generated from metadata.yaml, artifacts.yaml and performance.yaml. Do not edit. -->

# Diffusion-Policy

**Joint-space robot arm policy that denoises 16-step action chunks.** A 1D temporal UNet runs 20 DDPM denoising steps to turn an 8-sample joint-position history into the next 16 joint commands for one 7-joint arm.

**Intended use:** Research and demonstration of a diffusion policy that plans short joint-command sequences for a robot arm.

**On the chip:** The Ethos-U85 runs each denoising step from on-chip SRAM with 16-bit activations, 20 calls per action chunk.

## On the Alif Ensemble E8

| | |
|---|---|
| Runs on | Ethos-U85-256 at 400 MHz, 1 NPU partition; the Cortex-M55 runs `dim_order_ops::_to_dim_order_copy`. The Cortex-M55 encodes the joint history, applies the DDPM update between calls and decodes joint commands. |
| Board image | `arm/prebuilt/diffusion-policy_alif-e8.elf` with `diffusion-policy_ethosu85.pte` (a16w8); needs all 8 MiB of SRAM, SRAM1 powered |
| Latency | 0.961 ms per model call on silicon, 1,041 calls per second; the Cortex-M55 work around the call is not included |
| NPU time | 0.837 ms on silicon |
| Memory | 2,350 KB of on-chip SRAM, weights included |
| Size | program 2.28 MiB, checkpoint 4.27 MiB, 1.11 M parameters, 4.64 M MACs per call |
| Accuracy, fp32 | Commands within 2 degrees 0.8954 (3,225 held-out ALOHA episode windows, coffee left and right arm, screwdriver left arm); Action-chunk MSE 0.00081 rad^2 (held-out ALOHA coffee episodes, left arm, one seeded draw) |
| Accuracy, a16w8 graph on the host | Action-chunk MSE 0.00112 rad^2 against 0.00109 rad^2 in fp32 on the same 600 held-out ALOHA windows over three sets, whole 20-step sampler |

## Across the NPUs

| NPU | Format | Graph | On-chip SRAM | NPU time, silicon | Note |
|---|---|---|---|---|---|
| Ethos-U85-256 | a16w8 | 1 NPU partition; the Cortex-M55 runs `dim_order_ops::_to_dim_order_copy` | 2,350 KB | 0.837 ms |   |
| Ethos-U55-256 on Cortex-M55-HP | int8 | 3 NPU partitions; the Cortex-M55 runs `aten::convolution`, `dim_order_ops::_to_dim_order_copy`, plus the quantize, dequantize and layout operators between the partitions | 25 KB | 1.721 ms* | Int8; about 1.5 times the fp32 chunk error, and misses the fp32 plan on the bundled input. |

\* Timed by running the program alone on the NPU with the whole program staged in SRAM; a product image that reads the weights from MRAM is not measured.

## Run it

From the repository root:

```bash
# On a DK-E8: the prebuilt image (SEGGER J-Link software, the kit's debug USB port)
python3 -m pip install pylink-square
python3 boards/alif-e8/run.py robotics/diffusion-policy

# On a laptop: the fp32 model
python3 -m pip install -r catalog/robotics/diffusion-policy/python/requirements.txt
python3 catalog/robotics/diffusion-policy/python/demo.py

# Rebuild the image from source (the first build fetches the pinned toolchain)
python3 boards/alif-e8/build.py robotics/diffusion-policy
```

`boards/alif-e8/README.md` covers inputs; `arm/README.md` covers the C application.

## Limitations

- Trained on ALOHA 7-joint arms at 50 Hz; out-of-range joint histories are refused; another arm needs a retrain.
- Scored on held-out episodes of the training corpus, not on a robot in closed loop; not a task-success figure.
- No vision input; it continues the motion the joint history implies and cannot see an object move.
- A chunk is 20 denoising calls, so it costs more per chunk than a single-shot policy.
- The int8 Ethos-U55-256 program has about 1.5 times the fp32 chunk error; the Ethos-U85 program matches fp32.

## Source and licence

This model was developed by Analog Devices, Inc. and is licensed under the MIT License.

Licence: MIT, <https://opensource.org/licenses/MIT>.

Trained for this entry; paper: <https://arxiv.org/abs/2303.04137>.

Weights: Trained on 15 LeRobot ALOHA static sets, later coffee and screwdriver episodes held out; the _synth.pth is synthetic.

Reference: Chi et al., Diffusion Policy: Visuomotor Policy Learning via Action Diffusion, RSS 2023.

Reference: https://arxiv.org/abs/2401.02117 (Fu, Zhao and Finn, Mobile ALOHA: Learning Bimanual Mobile Manipulation with Low-Cost Whole-Body Teleoperation, 2024); its static ALOHA co-training datasets, https://mobile-aloha.github.io, MIT, as republished by LeRobot at https://huggingface.co/lerobot (training, calibration, samples, evaluation).

Reference: https://arxiv.org/abs/2304.13705 (Zhao, Kumar, Levine and Finn, Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware, RSS 2023: the ALOHA rig).

Related: [robotics/vq-bet](../../robotics/vq-bet/).

Every program, size and measurement: `artifacts.yaml` and `performance.yaml`.
