/* Copyright © 2026 Analog Devices, Inc. */
/* Candidate lists and the sampler. Shared by the firmware and the host reference; both compile it
 * with strict FP so a seeded run draws the same ids on either side. */
#include "sample.h"
#include "fastmath.h"

static float s_prob[SLM_NCAND];

void slm_rng_seed(slm_rng *r, uint32_t seed)
{
    r->state = seed ? seed : 0x9E3779B9u;
}

uint32_t slm_rng_u32(slm_rng *r)
{
    uint32_t x = r->state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    r->state = x;
    return x;
}

float slm_rng_unit(slm_rng *r)
{
    return (float)(slm_rng_u32(r) >> 8) * (1.0f / 16777216.0f);
}

/* a ranks strictly before b */
static int cand_before(float la, int32_t ia, float lb, int32_t ib)
{
    return la > lb || (la == lb && ia < ib);
}

void slm_cand_sort(slm_cand *c, int n)
{
    for (int i = 1; i < n; i++) {
        slm_cand v = c[i];
        int j = i;
        while (j > 0 && cand_before(v.logit, v.id, c[j - 1].logit, c[j - 1].id)) {
            c[j] = c[j - 1];
            j--;
        }
        c[j] = v;
    }
}

void slm_cand_insert(slm_cand *c, int *n, int cap, int32_t id, float logit)
{
    int k = *n;
    if (cap <= 0)
        return;
    if (k == cap) {
        if (!cand_before(logit, id, c[k - 1].logit, c[k - 1].id))
            return;
        k--;
    } else {
        (*n)++;
    }
    while (k > 0 && cand_before(logit, id, c[k - 1].logit, c[k - 1].id)) {
        c[k] = c[k - 1];
        k--;
    }
    c[k].id = id;
    c[k].logit = logit;
}

/* Min-heap on rank: the root is the worst kept candidate. */
static void heap_sift_down(slm_cand *h, int n, int i)
{
    for (;;) {
        int l = 2 * i + 1, r = l + 1, w = i;
        if (l < n && cand_before(h[w].logit, h[w].id, h[l].logit, h[l].id))
            w = l;
        if (r < n && cand_before(h[w].logit, h[w].id, h[r].logit, h[r].id))
            w = r;
        if (w == i)
            return;
        slm_cand t = h[i];
        h[i] = h[w];
        h[w] = t;
        i = w;
    }
}

int slm_topn_dense(const float *logits, int n, int cap, slm_cand *out)
{
    int k = n < cap ? n : cap;
    if (k <= 0)
        return 0;
    for (int i = 0; i < k; i++) {
        out[i].id = i;
        out[i].logit = logits[i];
    }
    for (int i = k / 2 - 1; i >= 0; i--)
        heap_sift_down(out, k, i);
    for (int i = k; i < n; i++) {
        if (logits[i] > out[0].logit) {
            out[0].id = i;
            out[0].logit = logits[i];
            heap_sift_down(out, k, 0);
        }
    }
    slm_cand_sort(out, k);
    return k;
}

int32_t slm_sample(slm_cand *c, int n, const slm_sample_params *p, slm_rng *rng, float *top1,
                   float *gap)
{
    if (n <= 0) {
        *top1 = 0.f;
        *gap = 0.f;
        return 0;
    }
    slm_cand_sort(c, n);
    *top1 = c[0].logit;
    *gap = n > 1 ? c[0].logit - c[1].logit : 0.f;
    if (!(p->temperature > 0.f))
        return c[0].id;

    if (n > SLM_NCAND)
        n = SLM_NCAND;
    if (p->top_k > 0 && p->top_k < n)
        n = p->top_k;

    float temp = p->temperature;
    float z0 = c[0].logit / temp;
    float sum = 0.f;
    for (int i = 0; i < n; i++) {
        s_prob[i] = slm_expf(c[i].logit / temp - z0);
        sum += s_prob[i];
    }
    for (int i = 0; i < n; i++)
        s_prob[i] /= sum;

    int k = n;
    if (p->top_p < 1.f) {
        float cum = 0.f;
        for (k = 0; k < n;) {
            cum += s_prob[k];
            k++;
            if (cum >= p->top_p)
                break;
        }
        sum = 0.f;
        for (int i = 0; i < k; i++)
            sum += s_prob[i];
        for (int i = 0; i < k; i++)
            s_prob[i] /= sum;
    }

    float u = slm_rng_unit(rng);
    float run = 0.f;
    for (int i = 0; i < k; i++) {
        run += s_prob[i];
        if (run > u)
            return c[i].id;
    }
    return c[k - 1].id;
}
