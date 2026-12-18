# Weights

`diffusion_policy.pth` is the checkpoint the laptop demo loads and both NPU programs in `arm/npu/` are built from. It carries the UNet weights and the scaling constants the front end and the decoder use.

`diffusion_policy_synth.pth` is a checkpoint fitted on synthetic linear trajectories. Nothing in the entry loads it.
