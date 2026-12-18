/* Copyright © 2026 Analog Devices, Inc. */
#ifndef DIFFUSION_POLICY_PRE_POST_H
#define DIFFUSION_POLICY_PRE_POST_H

#include <stdint.h>

/* Tensor shapes for the diffusion-policy UNet (see python/model.py). */
#define DP_OBS_HORIZON 8    /* joint-state samples the policy conditions on */
#define DP_STATE_DIM   14   /* raw bimanual joint-position vector, radians  */
#define DP_OBS_DIM     20   /* conditioning channels per sample             */
#define DP_ACT_HORIZON 16
#define DP_ACT_DIM     7

#define DP_STATE_LEN (DP_OBS_HORIZON * DP_STATE_DIM)  /* 112 */
#define DP_OBS_LEN   (DP_OBS_HORIZON * DP_OBS_DIM)    /* 160 */
#define DP_ACT_LEN   (DP_ACT_HORIZON * DP_ACT_DIM)    /* 112 */

/* Number of DDPM reverse-diffusion steps run on-device per trajectory. */
#define DP_NUM_DENOISE_STEPS 20

/* The bundled scenario's joint-position history (DP_STATE_LEN floats): 8
 * samples of the 14-dim bimanual joint state, commanded arm in dims 0:7,
 * second arm in dims 7:14, radians, oldest first. */
const float *bundled_history(void);

/* NULL if `hist` is a joint-position history this policy can act on, else the
 * reason it is not. A policy that accepts any array will drive a real arm from
 * a mis-wired sensor. */
const char *check_history(const float *hist);

/* Front end: joint-position history (DP_STATE_LEN) -> conditioning
 * (DP_OBS_LEN). Per sample: [0:7] arm joint positions, [7:14] arm joint rates
 * sample to sample, [14:20] the second arm's six arm joints, each offset and
 * scaled by the constants the checkpoint carries. */
void encode_observation(const float *hist, float *obs);

/* Initialize the chunk with Gaussian noise -- the starting point of the
 * reverse process (mirrors torch.randn in DDPMScheduler). */
void init_action_noise(float *action, int len);

/* Draw `len` standard-normal samples into `dst` (the per-step noise injected
 * for t_idx > 0). */
void sample_gaussian(float *dst, int len);

/* Output decoder: normalised displacement chunk (DP_ACT_LEN) plus the history
 * it was conditioned on -> DP_ACT_HORIZON x DP_ACT_DIM joint commands in
 * radians, held inside the joint range and the per-step rate limit. */
void decode_action(const float *chunk, const float *hist, float *traj);

/* Emit the joint-command trajectory. */
void postprocess_result(const float *traj, int len);

#endif
