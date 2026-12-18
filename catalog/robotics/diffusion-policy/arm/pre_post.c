/* Copyright © 2026 Analog Devices, Inc. */
#include "pre_post.h"

#include <math.h>
#include <stdio.h>
#include <string.h>

/* ---- Units -------------------------------------------------------------
 * The policy speaks radians on both sides, and the scaling constants below are
 * the ones inside weights/diffusion_policy.pth: the same numbers
 * python/model.py's JointNormalizer applies, so the C path and the Python path
 * produce the same conditioning and the same joint commands.
 */
static const float pose_mean[7] = {
    -4.02909033e-02f, -2.21236765e-01f, 8.23433042e-01f, 6.83554113e-02f,
    -1.46954194e-01f, -5.10946363e-02f, 2.43163288e-01f
};
static const float pose_std[7] = {
    2.08389759e-01f, 3.96990895e-01f, 3.03425670e-01f, 4.75810260e-01f,
    6.14980042e-01f, 5.64699471e-01f, 3.31430584e-01f
};
static const float rate_scale[7] = {
    8.07952415e-03f, 9.71493032e-03f, 1.14184134e-02f, 8.93037580e-03f,
    1.07566882e-02f, 1.08339656e-02f, 1.00707840e-02f
};
static const float partner_mean[6] = {
    -4.04841714e-02f, -2.18477577e-01f, 8.22529852e-01f, 6.77063465e-02f,
    -1.44433513e-01f, -4.94546294e-02f
};
static const float partner_std[6] = {
    2.10811839e-01f, 3.97537291e-01f, 3.05107504e-01f, 4.79947299e-01f,
    6.17923200e-01f, 5.71409583e-01f
};
static const float delta_mean[7] = {
    -5.80510066e-04f, 2.72065494e-03f, -2.17393916e-02f, -6.89930923e-04f,
    -9.52234864e-03f, 5.43792266e-04f, -2.47450043e-02f
};
static const float delta_std[7] = {
    3.71620283e-02f, 8.71005431e-02f, 5.99438921e-02f, 5.82711883e-02f,
    1.08825505e-01f, 8.43953490e-02f, 1.11466534e-01f
};
static const float cmd_min[7] = {
    -1.09277689e+00f, -1.39957309e+00f, -5.22135973e-01f, -2.44574809e+00f,
    -1.89965081e+00f, -2.18650508e+00f, -4.70430315e-01f
};
static const float cmd_max[7] = {
    1.10044682e+00f, 8.36602032e-01f, 1.73398089e+00f, 2.24479651e+00f,
    2.25706840e+00f, 2.69425297e+00f, 1.29276478e+00f
};
static const float max_step[7] = {
    4.35650587e-01f, 5.24621487e-01f, 5.55301130e-01f, 1.03390312e+00f,
    1.07992256e+00f, 8.25281739e-01f, 1.66167080e+00f
};
static const float state_min[7] = {
    -3.44159269e+00f, -3.44159269e+00f, -3.44159269e+00f, -3.44159269e+00f,
    -3.44159269e+00f, -3.44159269e+00f, -4.96002525e-01f
};
static const float state_max[7] = {
    1.19891286e+00f, 9.56543803e-01f, 1.84625268e+00f, 2.34019446e+00f,
    2.33099055e+00f, 2.79118490e+00f, 1.29999995e+00f
};

static const float max_state_step = 1.29912844e+01f;

/* ---- Bundled scenario --------------------------------------------------
 * input/coffee_left.npz: 8 joint-position samples of real bimanual teleoperation at 50 Hz,
 * commanded arm in dims 0:7, second arm in dims 7:14, radians, oldest first.
 * A board reads this from its own encoders instead.
 */
static const float bundled_state[112] = {
    -1.65669933e-01f, 1.04310699e-01f, 7.07165182e-01f, 1.53398083e-03f, -2.30097119e-02f, 1.53398085e-02f, 5.61549485e-01f,
    1.41126230e-01f, -9.20388475e-03f, 7.68524408e-01f, -1.53398083e-03f, -2.59242773e-01f, 1.99417502e-01f, 3.87510397e-02f,
    -1.65669933e-01f, 9.81747732e-02f, 7.11767077e-01f, 0.00000000e+00f, -2.30097119e-02f, 1.38058271e-02f, 5.61549485e-01f,
    1.34990320e-01f, -1.53398085e-02f, 7.74660349e-01f, 3.06796166e-03f, -2.80718505e-01f, 1.99417502e-01f, 3.87510397e-02f,
    -1.64135948e-01f, 8.89708847e-02f, 7.14835048e-01f, 0.00000000e+00f, -2.30097119e-02f, 1.07378662e-02f, 5.61549485e-01f,
    1.27320409e-01f, -2.45436933e-02f, 7.82330215e-01f, 6.13592332e-03f, -3.00660253e-01f, 1.99417502e-01f, 3.87510397e-02f,
    -1.65669933e-01f, 8.28349665e-02f, 7.17903018e-01f, 0.00000000e+00f, -2.45436933e-02f, 6.13592332e-03f, 5.62559247e-01f,
    1.19650505e-01f, -3.06796171e-02f, 7.88466156e-01f, 1.07378662e-02f, -3.22135985e-01f, 1.99417502e-01f, 3.87510397e-02f,
    -1.65669933e-01f, 7.51650631e-02f, 7.20970988e-01f, 0.00000000e+00f, -2.30097119e-02f, 3.06796166e-03f, 5.61549485e-01f,
    1.10446617e-01f, -3.68155390e-02f, 7.94602096e-01f, 1.53398085e-02f, -3.42077732e-01f, 1.99417502e-01f, 3.87510397e-02f,
    -1.65669933e-01f, 6.90291375e-02f, 7.24038959e-01f, 0.00000000e+00f, -2.45436933e-02f, 0.00000000e+00f, 5.61549485e-01f,
    1.01242736e-01f, -4.44854423e-02f, 8.00737977e-01f, 1.99417509e-02f, -3.62019479e-01f, 1.99417502e-01f, 3.87510397e-02f,
    -1.65669933e-01f, 6.13592342e-02f, 7.27106929e-01f, 0.00000000e+00f, -2.30097119e-02f, -4.60194238e-03f, 5.62559247e-01f,
    9.05048698e-02f, -5.06213680e-02f, 8.06873918e-01f, 2.60776747e-02f, -3.86563182e-01f, 1.99417502e-01f, 3.87510397e-02f,
    -1.65669933e-01f, 5.36893308e-02f, 7.28640914e-01f, 0.00000000e+00f, -2.45436933e-02f, -7.66990427e-03f, 5.61549485e-01f,
    7.82330260e-02f, -5.67572899e-02f, 8.13009858e-01f, 3.06796171e-02f, -4.08038914e-01f, 1.99417502e-01f, 3.87510397e-02f
};

/* ---- Tiny deterministic PRNG (xorshift32) + Box-Muller -----------------
 * The reverse process starts from a Gaussian draw and injects one per step.
 * board_hal.h has no RNG service, so the samples come from a fixed seed:
 * self-contained and reproducible, a different draw from the Python demo's
 * torch.randn, and one valid sample either way. Swap in a hardware RNG
 * (board_rng_*) for production sampling.
 */
static uint32_t s_rng_state = 0x9e3779b9u;

static uint32_t xorshift32(void) {
    uint32_t x = s_rng_state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    s_rng_state = x;
    return x;
}

static float uniform01(void) {
    /* 24 mantissa bits -> (0, 1). */
    return ((float)(xorshift32() >> 8) + 1.0f) / 16777217.0f;
}

static float standard_normal(void) {
    float u1 = uniform01();
    float u2 = uniform01();
    return sqrtf(-2.0f * logf(u1)) * cosf(6.2831853071795864769f * u2);
}

const float *bundled_history(void) { return bundled_state; }

const char *check_history(const float *hist) {
    for (int i = 0; i < DP_STATE_LEN; ++i) {
        if (!isfinite(hist[i])) return "history contains NaN or Inf";
    }
    /* Joint angles inside the range the demonstrations span. Dim 13 is the
     * second arm's gripper, the one channel the conditioning drops. */
    for (int t = 0; t < DP_OBS_HORIZON; ++t) {
        for (int j = 0; j < DP_STATE_DIM - 1; ++j) {
            int k = (j < DP_ACT_DIM) ? j : j - DP_ACT_DIM;
            float v = hist[t * DP_STATE_DIM + j];
            if (v < state_min[k] || v > state_max[k]) {
                return "joint angle outside the range the demonstrations span";
            }
        }
    }
    /* A joint cannot move further than this between two samples. */
    for (int t = 1; t < DP_OBS_HORIZON; ++t) {
        for (int j = 0; j < DP_STATE_DIM; ++j) {
            float d = fabsf(hist[t * DP_STATE_DIM + j] - hist[(t - 1) * DP_STATE_DIM + j]);
            if (d > max_state_step) {
                return "sample-to-sample joint change exceeds the arm's rate";
            }
        }
    }
    return NULL;
}

void encode_observation(const float *hist, float *obs) {
    for (int t = 0; t < DP_OBS_HORIZON; ++t) {
        const float *row = hist + (size_t)t * DP_STATE_DIM;
        float *o = obs + (size_t)t * DP_OBS_DIM;
        for (int j = 0; j < DP_ACT_DIM; ++j) {
            o[j] = (row[j] - pose_mean[j]) / pose_std[j];
            o[DP_ACT_DIM + j] = (t == 0) ? 0.0f
                : (row[j] - hist[(size_t)(t - 1) * DP_STATE_DIM + j]) / rate_scale[j];
        }
        for (int j = 0; j < 6; ++j) {
            o[2 * DP_ACT_DIM + j] = (row[DP_ACT_DIM + j] - partner_mean[j]) / partner_std[j];
        }
    }
}

void init_action_noise(float *action, int len) {
    for (int i = 0; i < len; ++i) action[i] = standard_normal();
}

void sample_gaussian(float *dst, int len) {
    for (int i = 0; i < len; ++i) dst[i] = standard_normal();
}

void decode_action(const float *chunk, const float *hist, float *traj) {
    const float *ref = hist + (size_t)(DP_OBS_HORIZON - 1) * DP_STATE_DIM;
    float prev[DP_ACT_DIM];
    for (int j = 0; j < DP_ACT_DIM; ++j) prev[j] = ref[j];
    for (int i = 0; i < DP_ACT_HORIZON; ++i) {
        for (int j = 0; j < DP_ACT_DIM; ++j) {
            float target = ref[j] + chunk[i * DP_ACT_DIM + j] * delta_std[j] + delta_mean[j];
            float step = target - prev[j];
            if (step > max_step[j]) step = max_step[j];
            if (step < -max_step[j]) step = -max_step[j];
            float v = prev[j] + step;
            if (v < cmd_min[j]) v = cmd_min[j];
            if (v > cmd_max[j]) v = cmd_max[j];
            traj[i * DP_ACT_DIM + j] = v;
            prev[j] = v;
        }
    }
}

void postprocess_result(const float *traj, int len) {
    for (int i = 0; i < len; i += DP_ACT_DIM) {
        printf("t=%2d:", i / DP_ACT_DIM);
        for (int j = 0; j < DP_ACT_DIM && i + j < len; ++j) {
            printf(" %+.4f", (double)traj[i + j]);
        }
        printf("\n");
    }
}
