/* Copyright © 2026 Analog Devices, Inc. */
/*
 * Diffusion Policy -- ARM Cortex-M application.
 * Loads the ExecuTorch .pte and runs the full DDPM reverse process.
 *
 * The exported .pte is a SINGLE denoising step (the UNet forward pass:
 * conditioning + noisy chunk + timestep -> predicted noise). The 20-step loop
 * is driven here in C, mirroring DDPMScheduler.denoise_loop in python/model.py:
 * start from Gaussian noise, then for t_idx = 19..0 call the UNet once and
 * apply the DDPM update. Total latency = 20 x single-step latency. The
 * conditioning is built once from the joint-position history, and the denoised
 * chunk is turned back into joint commands once, both in pre_post.c.
 */

#include <stdint.h>
#include <stdio.h>

#include "board_hal.h"
#include "executorch_runtime.h"
#include "pre_post.h"

#ifdef E8_SAMPLE_MODE
#include "e8fw_mailbox.h"
#include "e8fw_sample.h"
#endif

extern const uint8_t  model_pte[];
extern const uint32_t model_pte_len;

/*
 * DDPM noise schedule, the cosine schedule python/model.py builds:
 *   alphas_cumprod[19] = 6.060e-05, so the forward process ends at
 *   near-zero signal and the reverse process can start from N(0, I).
 * Per-step update coefficients (index = t_idx, 0..19):
 *   inv_sqrt_alpha[t] = 1 / sqrt(alpha_t)
 *   noise_coef[t]     = beta_t / sqrt(1 - alpha_bar_t)
 *   sigma[t]          = sqrt(beta_t)        (posterior std, added when t>0)
 * Update: x <- inv_sqrt_alpha * (x - noise_coef * pred_noise);
 *         if t_idx > 0: x <- x + sigma * z,  z ~ N(0, I).
 */
static const float inv_sqrt_alpha[DP_NUM_DENOISE_STEPS] = {
    1.00402057e+00f, 1.01019120e+00f, 1.01652789e+00f, 1.02311802e+00f,
    1.03006339e+00f, 1.03748584e+00f, 1.04553699e+00f, 1.05441284e+00f,
    1.06437421e+00f, 1.07578015e+00f, 1.08914435e+00f, 1.10523164e+00f,
    1.12523854e+00f, 1.15115392e+00f, 1.18655193e+00f, 1.23857379e+00f,
    1.32387519e+00f, 1.49241054e+00f, 1.99393213e+00f, 1.00000000e+01f
};
static const float noise_coef[DP_NUM_DENOISE_STEPS] = {
    8.94018933e-02f, 1.20170236e-01f, 1.32494256e-01f, 1.40387997e-01f,
    1.47059157e-01f, 1.53714821e-01f, 1.60991624e-01f, 1.69345990e-01f,
    1.79204762e-01f, 1.91050231e-01f, 2.05494910e-01f, 2.23374829e-01f,
    2.45893836e-01f, 2.74870485e-01f, 3.13197374e-01f, 3.65760952e-01f,
    4.41440940e-01f, 5.57783663e-01f, 7.50754178e-01f, 9.90030050e-01f
};
static const float sigma[DP_NUM_DENOISE_STEPS] = {
    8.94020200e-02f, 1.41686261e-01f, 1.79593578e-01f, 2.11378604e-01f,
    2.39833727e-01f, 2.66378015e-01f, 2.91908264e-01f, 3.17091018e-01f,
    3.42496157e-01f, 3.68676096e-01f, 3.96228582e-01f, 4.25862938e-01f,
    4.58488315e-01f, 4.95349914e-01f, 5.38261116e-01f, 5.90031564e-01f,
    6.55312121e-01f, 7.42309749e-01f, 8.65145147e-01f, 9.94987428e-01f
};

/* Static per-step buffers -- no malloc. */
static float    hist[DP_STATE_LEN];    /* 112: joint-position history        */
static float    obs[DP_OBS_LEN];       /* 160: conditioning (idx 0)          */
static float    action[DP_ACT_LEN];    /* 112: noisy chunk (idx 1)           */
static float    pred_noise[DP_ACT_LEN];/* 112: UNet output (predicted noise) */
static float    step_noise[DP_ACT_LEN];/* 112: posterior noise z for t>0      */
static float    traj[DP_ACT_LEN];      /* 112: joint commands, radians        */

int main(void) {
    board_init();
    board_uart_printf("diffusion_policy v1.0 app\r\n");

    et_program_t *program = et_program_load(model_pte, model_pte_len);
    if (program == NULL) { board_uart_printf("pte load failed\r\n"); return 1; }
    et_method_t *method = et_program_method(program, "forward");

    /* Joint-position history: the bundled scenario here, the arm's encoders on
     * a board. Refuse anything that is not a joint-position history. */
#ifdef E8_SAMPLE_MODE
    /* Sample mode: the host writes the scenario's joint-position history as
     * float32 rows of DP_STATE_DIM (an .npz `state`); the last DP_OBS_HORIZON
     * rows are the history, as the laptop demo takes them. */
    {
        uint32_t fmt = 0, w = 0, h = 0;
        const float *x = (const float *)e8fw_input(NULL, &fmt, &w, &h);
        if (fmt != E8FW_IN_F32 || w != (uint32_t)DP_STATE_DIM || h < (uint32_t)DP_OBS_HORIZON)
            e8fw_fail(E8FW_ERR_INPUT, w, "input is not float32 rows of 14 joint positions (8 or more rows)");
        const float *last = x + (size_t)(h - (uint32_t)DP_OBS_HORIZON) * DP_STATE_DIM;
        for (int i = 0; i < DP_STATE_LEN; ++i) hist[i] = last[i];
    }
#else
    for (int i = 0; i < DP_STATE_LEN; ++i) hist[i] = bundled_history()[i];
#endif
    const char *bad = check_history(hist);
    if (bad != NULL) {
#ifdef E8_SAMPLE_MODE
        e8fw_fail(E8FW_ERR_INPUT, 0, bad);
#endif
        board_uart_printf("rejected input: %s\r\n", bad);
        return 1;
    }

    /* Conditioning is fixed across the reverse process; build it once. */
    encode_observation(hist, obs);

    /* Initialize the chunk with Gaussian noise (x_T). */
    init_action_noise(action, DP_ACT_LEN);

    board_uart_printf("denoising: %d DDPM steps\r\n", DP_NUM_DENOISE_STEPS);

    /* Reverse diffusion: t_idx from (num_steps - 1) down to 0. */
    for (int t_idx = DP_NUM_DENOISE_STEPS - 1; t_idx >= 0; --t_idx) {
        int64_t timestep = (int64_t)t_idx;

        /* UNet inputs: conditioning (0), noisy chunk (1), timestep (2). */
        et_method_set_input_float(method, 0, obs, DP_OBS_LEN);
        et_method_set_input_float(method, 1, action, DP_ACT_LEN);
        et_method_set_input_int64(method, 2, &timestep, 1);

        if (et_method_execute(method) != ET_OK) {
            board_uart_printf("inference failed at step %d\r\n", t_idx);
            return 1;
        }

        /* Output: predicted noise, shape (16, 7) -> 112 floats. */
#ifdef E8_SAMPLE_MODE
        if (et_method_get_output_float(method, 0, pred_noise, DP_ACT_LEN) != ET_OK)
            e8fw_fail(E8FW_ERR_EXECUTE, (uint32_t)t_idx, "output read failed");
#else
        et_method_get_output_float(method, 0, pred_noise, DP_ACT_LEN);
#endif

        /* DDPM update: x <- inv_sqrt_alpha * (x - noise_coef * eps). */
        for (int i = 0; i < DP_ACT_LEN; ++i) {
            action[i] = inv_sqrt_alpha[t_idx] *
                        (action[i] - noise_coef[t_idx] * pred_noise[i]);
        }

        /* Add posterior noise for every step except the last (t_idx == 0). */
        if (t_idx > 0) {
            sample_gaussian(step_noise, DP_ACT_LEN);
            for (int i = 0; i < DP_ACT_LEN; ++i) {
                action[i] += sigma[t_idx] * step_noise[i];
            }
        }
    }

    /* Normalised displacement -> joint commands in radians, rate limited. */
    decode_action(action, hist, traj);
#ifdef E8_SAMPLE_MODE
    /* Output buffer: the denoised normalised chunk (DP_ACT_LEN), the network's
     * answer before the joint-command decode. */
    (void)e8fw_output_append(action, sizeof action, E8FW_OUT_F32);
    e8fw_result_printf("\"answer\":\"16 waypoints\",\"first_waypoint_rad\":[%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f]",
                       (double)traj[0], (double)traj[1], (double)traj[2], (double)traj[3],
                       (double)traj[4], (double)traj[5], (double)traj[6]);
    e8fw_finish();
#endif
    board_uart_printf("joint commands (radians), 16 waypoints:\r\n");
    postprocess_result(traj, DP_ACT_LEN);

    return 0;
}
