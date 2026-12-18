/*
 * Quadruped RL policy firmware.
 *
 * Runs the deterministic actor of an RL-trained (PPO) MuJoCo Ant locomotion
 * policy: assemble a 112-dim proprioceptive observation, run the MLP to 8 joint
 * torque commands, clip to the actuator limits, and stream them over UART. One
 * control step per loop iteration; the RL-Zoo Ant runs at ~20 Hz. Shaped for
 * closed-loop quadruped control on the Alif Ensemble E4/E6/E8.
 */

#include <stdint.h>
#include <stdio.h>
#include "board_hal.h"
#include "executorch_runtime.h"
#include "pre_post.h"

#ifdef E8_SAMPLE_MODE
#include "e8fw_mailbox.h"
#include "e8fw_sample.h"

/* Sample mode: the host writes a rollout of float32 observation rows
 * (N x 112, the laptop demo's input/observations.npy). Every row runs through
 * the actor and the clipped command goes to the output buffer (N x 8 floats);
 * the result line carries the first command, the mean and peak command norm
 * and the saturated fraction, as python/demo.py summarises them. */
static void run_rollout(et_method_t *method) {
    uint32_t fmt = 0, w = 0, h = 0;
    const float *x = (const float *)e8fw_input(NULL, &fmt, &w, &h);
    if (fmt != E8FW_IN_F32 || w != (uint32_t)QUAD_OBS_DIM || h == 0u)
        e8fw_fail(E8FW_ERR_INPUT, w, "input is not float32 rows of 112 observation values");
    static float raw_action[QUAD_ACT_DIM];
    quad_action_t action, first = {{0}};
    double norm_sum = 0.0;
    float norm_max = 0.0f;
    uint32_t saturated = 0;
    for (uint32_t r = 0; r < h; r++) {
        if (et_method_set_input_float(method, 0, x + r * w, QUAD_OBS_DIM) != ET_OK ||
            et_method_execute(method) != ET_OK ||
            et_method_get_output_float(method, 0, raw_action, QUAD_ACT_DIM) != ET_OK)
            e8fw_fail(E8FW_ERR_EXECUTE, r, "inference failed");
        quad_postprocess(raw_action, &action);
        if (r == 0u) first = action;
        float n = quad_action_norm(&action);
        norm_sum += (double)n;
        if (n > norm_max) norm_max = n;
        for (int j = 0; j < QUAD_ACT_DIM; j++)
            if (action.v[j] >= 0.99f || action.v[j] <= -0.99f) saturated++;
        (void)e8fw_output_append(action.v, sizeof action.v, E8FW_OUT_F32);
    }
    e8fw_result_printf("\"answer\":\"%lu steps\",\"action\":[%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f],"
                       "\"action_norm_mean\":%.4f,\"action_norm_max\":%.4f,\"saturation_fraction\":%.4f",
                       (unsigned long)h,
                       (double)first.v[0], (double)first.v[1], (double)first.v[2], (double)first.v[3],
                       (double)first.v[4], (double)first.v[5], (double)first.v[6], (double)first.v[7],
                       norm_sum / (double)h, (double)norm_max,
                       (double)saturated / (double)(h * QUAD_ACT_DIM));
    e8fw_finish();
}
#endif

extern const uint8_t  model_pte[];
extern const uint32_t model_pte_len;

int main(void) {
    board_init();
    board_uart_printf("quadruped-rl-policy v1.0 Ant locomotion\r\n");
    board_imu_init(200);

    et_program_t *program = et_program_load(model_pte, model_pte_len);
    if (!program) {
        board_uart_printf("pte load failed\r\n");
        return 1;
    }
    et_method_t *method = et_program_method(program, "forward");
    if (!method) {
        board_uart_printf("method 'forward' missing\r\n");
        return 1;
    }

    board_uart_printf("ready (obs=%d, act=%d)\r\n", QUAD_OBS_DIM, QUAD_ACT_DIM);
#ifdef E8_SAMPLE_MODE
    run_rollout(method);
#endif

    static quad_obs_t obs;
    static float      raw_action[QUAD_ACT_DIM];
    quad_action_t     action;
    uint32_t          step = 0;

    while (1) {
        /* Time-remaining feature over the 1000-step episode horizon. */
        float time_feature = 1.0f - ((float)(step % 1000) / 1000.0f);
        quad_assemble_obs(&obs, time_feature);

        et_method_set_input_float(method, 0, obs.v, QUAD_OBS_DIM);
        if (et_method_execute(method) != ET_OK) {
            board_uart_printf("infer fail step=%u\r\n", (unsigned)step);
            continue;
        }
        et_method_get_output_float(method, 0, raw_action, QUAD_ACT_DIM);
        quad_postprocess(raw_action, &action);

        board_uart_printf(
            "step=%u a=[%.3f %.3f %.3f %.3f %.3f %.3f %.3f %.3f] |a|=%.3f\r\n",
            (unsigned)step,
            (double)action.v[0], (double)action.v[1], (double)action.v[2],
            (double)action.v[3], (double)action.v[4], (double)action.v[5],
            (double)action.v[6], (double)action.v[7],
            (double)quad_action_norm(&action));
        step++;
    }
    return 0;
}
