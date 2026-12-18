<!-- Generated from metadata.yaml, artifacts.yaml and performance.yaml. Do not edit. -->

# Quadruped RL Policy

**Actor network of a PPO locomotion agent for the MuJoCo Ant.** The deterministic actor of a PPO agent, a 112-64-64-8 MLP, maps one observation to eight joint torques; the agent's observation normalizer is not included.

**Intended use:** Demonstrating a learned locomotion policy for a simulated four-legged robot on an embedded NPU.

**On the chip:** A control-loop policy runs whole on every NPU, the Ethos-U85 program from on-chip SRAM, far inside a 20 Hz step.

## On the Alif Ensemble E8

| | |
|---|---|
| Runs on | Ethos-U85-256 at 400 MHz, whole graph on the NPU. The Cortex-M55 assembles the observation vector, then clips the commands to the actuator limits. |
| Board image | `arm/prebuilt/quadruped-rl-policy_alif-e8.elf` with `quadruped-rl-policy_ethosu85.pte` (int8) |
| Latency | 0.070 ms per model call on silicon, 0.14% of the 50 ms hop; the Cortex-M55 work around the call is not included |
| NPU time | 0.006 ms on silicon |
| Memory | 17 KB of on-chip SRAM, weights included |
| Size | program 18 KB, checkpoint 16 KB, 11.9 K parameters, 11.8 K MACs per call |
| Accuracy, int8 checkpoint | Direction agreement with fp32 0.9980 (both bundled MuJoCo Ant rollouts, 128 steps of 8 joint commands) |
| Accuracy, int8 graph on the host | Mean abs action error vs fp32 0.0132; Max abs action error vs fp32 0.0834 |

## Across the NPUs

| NPU | Format | Graph | On-chip SRAM | NPU time, silicon |
|---|---|---|---|---|
| Ethos-U85-256 | int8 | whole graph on the NPU | 17 KB | 0.006 ms |
| Ethos-U55-256 on Cortex-M55-HP | int8 | whole graph on the NPU | 2 KB | 0.009 ms* |
| Ethos-U55-128 on Cortex-M55-HE | int8 | whole graph on the NPU | 2 KB | not measured |

\* Timed by running the program alone on the NPU with the whole program staged in SRAM; a product image that reads the weights from MRAM is not measured.

## Run it

From the repository root:

```bash
# On a DK-E8: the prebuilt image (SEGGER J-Link software, the kit's debug USB port)
python3 -m pip install pylink-square
python3 boards/alif-e8/run.py robotics/quadruped-rl-policy

# On a laptop: the int8 model
python3 -m pip install -r catalog/robotics/quadruped-rl-policy/python/requirements.txt
python3 catalog/robotics/quadruped-rl-policy/python/demo.py

# Rebuild the image from source (the first build fetches the pinned toolchain)
python3 boards/alif-e8/build.py robotics/quadruped-rl-policy
```

`boards/alif-e8/README.md` covers inputs; `arm/README.md` covers the C application.

## Limitations

- Simulator policy, not transferred to a real robot; retrain for your morphology and sensors before deployment.
- No locomotion reward is measured; accuracy is agreement with the fp32 actor's commands.
- Lacks the agent's observation normalizer, so it is not the upstream control law; bad inputs are not rejected.
- int8 error is largest on fast joint-velocity steps, in the int8 checkpoint and in the NPU programs.
- Bundled rollouts are this un-normalized actor's own closed-loop states, not the upstream agent's gait.

## Source and licence

Licence: MIT, <https://opensource.org/license/mit>. MIT as published in DLR-RM/rl-trained-agents (ppo/Ant-v3_1); the Hugging Face copy sb3/ppo-Ant-v3 has identical actor tensors and states no licence.

Upstream: <https://github.com/DLR-RM/rl-trained-agents>.

Weights: Actor of the RL-Zoo PPO Ant-v3 agent, extracted unmodified, without its VecNormalize observation scaling.

Every program, size and measurement: `artifacts.yaml` and `performance.yaml`.
