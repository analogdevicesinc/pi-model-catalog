/* Copyright © 2026 Analog Devices, Inc. */
/* Copy of llm_forward (runtime/llm.h) with a different attention loop. Everything outside the
 * attention block matches the upstream code line for line so the profile buckets and the numerics
 * of the other blocks are unchanged. */
#include "forward_e8.h"
#include "kernels/kern.h"

#if SLM_FORWARD_E8

#define FWD_MAX_HEADS 16

static float *s_rope;     /* [S][Dh]: cos in [0, Dh/2), sin in [Dh/2, Dh) */
static float *s_scores;   /* [H][S] */
static int s_ready;

/* Strict FP so the table holds the values llm_forward computes per token: under -ffast-math the
 * compiler hoists the division out of the loop and the exponent differs by one ulp at i = 5, 7, 10. */
#pragma GCC push_options
#pragma GCC optimize("O2", "no-fast-math")
void slm_forward_init(Model *m, void *(*alloc_dtcm)(size_t))
{
    int D = m->c.dim, H = m->c.n_heads, Dh = D / H, S = m->c.seq_len, half = Dh / 2;

    s_ready = 0;
    if (H > FWD_MAX_HEADS)
        return;
    s_rope = alloc_dtcm((size_t)S * Dh * sizeof(float));
    s_scores = alloc_dtcm((size_t)H * S * sizeof(float));
    if (!s_rope || !s_scores)
        return;
    for (int pos = 0; pos < S; pos++) {
        float *rc = s_rope + (size_t)pos * Dh;
        for (int i = 0; i < half; i++) {
            float freq = powf(m->c.rope_theta, -2.f * i / Dh);
            rc[i] = cosf(pos * freq);
            rc[half + i] = sinf(pos * freq);
        }
    }
    s_ready = 1;
}
#pragma GCC pop_options

/* Row-major: one K and one V row read per position serves every head. It measured faster on the
 * board than a head-major scan with the accumulator in vector registers. */
static void attention(const Model *m, int pos, Scratch *s, const float *q, const float *kc,
                      const float *vc)
{
    int D = m->c.dim, H = m->c.n_heads, Dh = D / H, S = m->c.seq_len, n = pos + 1;
    float scale = 1.f / sqrtf((float)Dh);
    float row[FWD_MAX_HEADS], denom[FWD_MAX_HEADS];

    for (int t = 0; t < n; t++) {
        e8_mve_qk_row(q, kc + (size_t)t * D, row, H, Dh);
        for (int h = 0; h < H; h++)
            s_scores[(size_t)h * S + t] = row[h] * scale;
    }

    for (int h = 0; h < H; h++) {
        float *sh = s_scores + (size_t)h * S;
        float maxs = -1e30f;
        for (int t = 0; t < n; t++)
            if (sh[t] > maxs) maxs = sh[t];
        for (int t = 0; t < n; t++)
            sh[t] -= maxs;
#if SLM_FAST_MATH
        slm_expf_vec(sh, sh, n);
#else
        for (int t = 0; t < n; t++)
            sh[t] = expf(sh[t]);
#endif
        float sum = 0.f;
        for (int t = 0; t < n; t++)
            sum += sh[t];
        denom[h] = sum;
    }

    for (int i = 0; i < D; i++)
        s->att[i] = 0.f;
    for (int t = 0; t < n; t++) {
        for (int h = 0; h < H; h++)
            row[h] = s_scores[(size_t)h * S + t];
        e8_mve_av_row(row, vc + (size_t)t * D, s->att, H, Dh);
    }
    for (int h = 0; h < H; h++) {
        float *ao = s->att + h * Dh;
        float inv = 1.f / denom[h];
        for (int i = 0; i < Dh; i++)
            ao[i] *= inv;
    }
}

void slm_forward(Model *m, int token, int pos, Scratch *s)
{
    if (!s_ready) {
        llm_forward(m, token, pos, s);
        return;
    }
    int D = m->c.dim, L = m->c.n_layers, P = m->c.ple_dim, F = m->c.ffn;
    int H = m->c.n_heads, Dh = D / H, S = m->c.seq_len;
#ifdef LLM_PROFILE
    uint64_t profile_t0 = (uint64_t)LLM_PROFILE_NOW();
#endif

    deq_row(&m->tok_emb, token, s->x);

    LLM_LMV(m, &m->ple_model_proj, s->x, s->tmpP);
    float dscale = 1.f / sqrtf((float)D);
    for (int i = 0; i < L * P; i++) s->tmpP[i] *= dscale;
    for (int l = 0; l < L; l++)
        rmsnorm(s->tmpP + l * P, m->ple_proj_norm, P, s->tmpP + l * P);
    deq_row(&m->ple_table, token, s->trow);
    float sp = sqrtf((float)P), inv2 = 0.70710678f;
    for (int i = 0; i < L * P; i++)
        s->ple[i] = (s->tmpP[i] + s->trow[i] * sp) * inv2;

    const float *rope_c = s_rope + (size_t)pos * Dh, *rope_s = rope_c + Dh / 2;
#ifdef LLM_PROFILE
    uint64_t profile_t1 = (uint64_t)LLM_PROFILE_NOW();
    s->profile.input_us += profile_t1 - profile_t0;
#endif

    for (int l = 0; l < L; l++) {
        rmsnorm(s->x, m->attn_norm[l], D, s->h);
        LLM_LMV(m, &m->qkv[l], s->h, s->qkv);
        float *q = s->qkv, *k = s->qkv + D, *v = s->qkv + 2 * D;
        for (int hh = 0; hh < H; hh++) {
            float *qh = q + hh * Dh, *kh = k + hh * Dh;
            for (int i = 0; i < Dh / 2; i++) {
                float c = rope_c[i], sn = rope_s[i];
                float q1 = qh[i], q2 = qh[i + Dh / 2];
                qh[i] = q1 * c - q2 * sn; qh[i + Dh / 2] = q2 * c + q1 * sn;
                float k1 = kh[i], k2 = kh[i + Dh / 2];
                kh[i] = k1 * c - k2 * sn; kh[i + Dh / 2] = k2 * c + k1 * sn;
            }
        }
        float *kc = s->kcache + (size_t)l * S * D, *vc = s->vcache + (size_t)l * S * D;
        memcpy(kc + (size_t)pos * D, k, D * sizeof(float));
        memcpy(vc + (size_t)pos * D, v, D * sizeof(float));
        attention(m, pos, s, q, kc, vc);
        LLM_LMV(m, &m->attn_proj[l], s->att, s->h);
        for (int i = 0; i < D; i++) s->x[i] += s->h[i];
#ifdef LLM_PROFILE
        uint64_t profile_t2 = (uint64_t)LLM_PROFILE_NOW();
        s->profile.attn_us += profile_t2 - profile_t1;
#endif

        rmsnorm(s->x, m->ffn_norm[l], D, s->h);
        LLM_LMV(m, &m->gate[l], s->h, s->g1);
        LLM_LMV(m, &m->up[l], s->h, s->g2);
        for (int i = 0; i < F; i++) s->g1[i] = silu(s->g1[i]) * s->g2[i];
        LLM_LMV(m, &m->down[l], s->g1, s->h);
        for (int i = 0; i < D; i++) s->x[i] += s->h[i];
#ifdef LLM_PROFILE
        uint64_t profile_t3 = (uint64_t)LLM_PROFILE_NOW();
        s->profile.ffn_us += profile_t3 - profile_t2;
#endif

        LLM_LMV(m, &m->ple_gate[l], s->x, s->g2);
        for (int i = 0; i < P; i++) s->g2[i] = gelu(s->g2[i]) * s->ple[l * P + i];
        LLM_LMV(m, &m->ple_proj[l], s->g2, s->h);
        rmsnorm(s->h, m->ple_norm[l], D, s->h);
        for (int i = 0; i < D; i++) s->x[i] += s->h[i];
#ifdef LLM_PROFILE
        profile_t1 = (uint64_t)LLM_PROFILE_NOW();
        s->profile.ple_us += profile_t1 - profile_t3;
#endif
    }

    rmsnorm(s->x, m->out_norm, D, s->x);
    if (m->head_matvec) m->head_matvec(&m->out_head, s->x, s->logits);
    else MATVEC(&m->out_head, s->x, s->logits);
#ifdef LLM_PROFILE
    s->profile.head_us += (uint64_t)LLM_PROFILE_NOW() - profile_t1;
    s->profile.calls++;
#endif
}

#else

void slm_forward_init(Model *m, void *(*alloc_dtcm)(size_t))
{
    (void)m;
    (void)alloc_dtcm;
}

void slm_forward(Model *m, int token, int pos, Scratch *s)
{
    llm_forward(m, token, pos, s);
}

#endif
