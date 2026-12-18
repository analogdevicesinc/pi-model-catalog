/*
 * Quadruped RL policy pre/post. The observation is a raw 112-dim proprioceptive
 * vector the policy ingests without normalization; pre-processing only assembles
 * it from the sensor buses. Post-processing clips the raw actor outputs to the
 * [-1, 1] actuator limits before they reach the motor controllers.
 */

#include "pre_post.h"
#include "board_hal.h"
#include <math.h>

void quad_assemble_obs(quad_obs_t *obs, float time_feature) {
    for (int i = 0; i < QUAD_OBS_DIM; i++) obs->v[i] = 0.0f;

    /* Torso linear + angular rates from the 6-axis IMU fill the leading
     * qvel channels (indices 13..18). Joint angles/velocities and foot
     * contact forces stream from the joint-encoder / force bus into the
     * qpos, remaining qvel, and cfrc_ext slots in a full integration. */
    float ax, ay, az, gx, gy, gz;
    if (board_imu_read(&ax, &ay, &az, &gx, &gy, &gz) == 0) {
        obs->v[13] = ax; obs->v[14] = ay; obs->v[15] = az;
        obs->v[16] = gx; obs->v[17] = gy; obs->v[18] = gz;
    }

    /* Time-remaining feature (TimeFeatureWrapper), last channel. */
    obs->v[QUAD_OBS_DIM - 1] = time_feature;
}

void quad_postprocess(const float *raw, quad_action_t *out) {
    for (int i = 0; i < QUAD_ACT_DIM; i++) {
        float a = raw[i];
        if (a > QUAD_ACT_LIMIT) a = QUAD_ACT_LIMIT;
        else if (a < -QUAD_ACT_LIMIT) a = -QUAD_ACT_LIMIT;
        out->v[i] = a;
    }
}

float quad_action_norm(const quad_action_t *a) {
    float s = 0.0f;
    for (int i = 0; i < QUAD_ACT_DIM; i++) s += a->v[i] * a->v[i];
    return sqrtf(s);
}
