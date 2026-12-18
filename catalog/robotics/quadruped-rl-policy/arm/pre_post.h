#ifndef QUADRUPED_PRE_POST_H
#define QUADRUPED_PRE_POST_H

#include <stdint.h>

#define QUAD_OBS_DIM   112
#define QUAD_ACT_DIM   8
#define QUAD_ACT_LIMIT 1.0f

/* Proprioceptive Ant observation the policy ingests, in order:
 *   qpos[2:]  (13)  torso z + orientation quat + 8 joint angles
 *   qvel      (14)  torso linear/angular velocity + 8 joint velocities
 *   cfrc_ext  (84)  clipped external contact forces (14 bodies x 6)
 *   time      (1)   time-remaining feature in [0, 1]
 * = 112 floats. The shipped network reads this raw vector. The upstream PPO
 * agent was trained behind a VecNormalize observation scaling
 * ((obs - mean) / sqrt(var + 1e-8), clipped to +-10) that this actor does not
 * include, so on the raw vector its commands are not the upstream agent's. */
typedef struct { float v[QUAD_OBS_DIM]; } quad_obs_t;

/* Eight joint torque commands (hip + ankle per leg), in [-1, 1]. */
typedef struct { float v[QUAD_ACT_DIM]; } quad_action_t;

/* Assemble the 112-dim observation from the robot proprioception. Fills the
 * torso-rate channels from the 6-axis IMU and stamps the time feature; a full
 * integration streams joint angles/velocities and foot contact forces from the
 * joint-encoder / force bus into the remaining slots. */
void quad_assemble_obs(quad_obs_t *obs, float time_feature);

/* Clip raw actor outputs to the [-1, 1] actuator limits. */
void quad_postprocess(const float *raw, quad_action_t *out);

/* L2 norm of an action vector (command-aggressiveness readout for UART). */
float quad_action_norm(const quad_action_t *a);

#endif
