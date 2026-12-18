/* Copyright © 2026 Analog Devices, Inc. */
/* Host reference: the vendored llm.h with the device's int8 activations, sampler and fast math.
 *
 * usage: slm_ref MODEL --max-new N --temperature T --top-k K --top-p P --seed S [--no-stop] -- ids
 * stdout, one line each, flushed:
 *   MODE int8=<0|1> fast=<0|1>
 *   T <id> <pos> <us> <top1> <gap>              per generated token; token 0 includes the prefill
 *   B <input> <attn> <ffn> <ple> <head> <sampling> cumulative us over the generated tokens
 *   DONE <eos|max_tokens|context>
 */
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "../../../arm/llm_cfg.h"
#include "../../../arm/sample.h"
#include "../../../arm/sample.c"
#include "../../../arm/fastmath.c"

#define REF_EOS_ID 0

uint64_t slm_now(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000u + (uint64_t)ts.tv_nsec;
}

static void head_skip(const QT *t, const float *x, float *y)
{
    (void)t, (void)x, (void)y;
}

static void *xmalloc(size_t n)
{
    void *p = malloc(n);
    if (!p) {
        fprintf(stderr, "slm_ref: out of memory\n");
        exit(1);
    }
    return p;
}

static uint8_t *read_file(const char *path)
{
    FILE *f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "slm_ref: cannot open %s\n", path);
        exit(1);
    }
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    uint8_t *buf = xmalloc((size_t)n);
    if (fread(buf, 1, (size_t)n, f) != (size_t)n) {
        fprintf(stderr, "slm_ref: short read on %s\n", path);
        exit(1);
    }
    fclose(f);
    return buf;
}

static void usage(void)
{
    fprintf(stderr, "usage: slm_ref MODEL --max-new N --temperature T --top-k K --top-p P "
                    "--seed S [--no-stop] -- id...\n");
    exit(2);
}

int main(int argc, char **argv)
{
    if (argc < 3)
        usage();
    const char *model_path = argv[1];
    int max_new = 64, stop_eos = 1;
    unsigned long seed = 42;
    slm_sample_params sp = {0.0f, 0, 1.0f};
    int i = 2;
    for (; i < argc && strcmp(argv[i], "--") != 0; i++) {
        if (!strcmp(argv[i], "--no-stop")) {
            stop_eos = 0;
            continue;
        }
        if (i + 1 >= argc)
            usage();
        const char *v = argv[++i];
        if (!strcmp(argv[i - 1], "--max-new")) max_new = atoi(v);
        else if (!strcmp(argv[i - 1], "--temperature")) sp.temperature = strtof(v, NULL);
        else if (!strcmp(argv[i - 1], "--top-k")) sp.top_k = atoi(v);
        else if (!strcmp(argv[i - 1], "--top-p")) sp.top_p = strtof(v, NULL);
        else if (!strcmp(argv[i - 1], "--seed")) seed = strtoul(v, NULL, 0);
        else usage();
    }
    int n_prompt = argc - i - 1;
    if (i >= argc || n_prompt < 1)
        usage();

    Model m;
    int rc = llm_load(read_file(model_path), &m);
    if (rc) {
        fprintf(stderr, "slm_ref: llm_load rejected %s (%d)\n", model_path, rc);
        return 1;
    }
    int D = m.c.dim, L = m.c.n_layers, P = m.c.ple_dim, F = m.c.ffn, S = m.c.seq_len;
    int V = m.out_vocab;
    if (n_prompt >= S || max_new < 1) {
        fprintf(stderr, "slm_ref: prompt must be 1..%d tokens and --max-new at least 1\n", S - 1);
        return 2;
    }
    int *prompt = xmalloc((size_t)n_prompt * sizeof(int));
    for (int k = 0; k < n_prompt; k++) {
        prompt[k] = atoi(argv[i + 1 + k]);
        if (prompt[k] < 0 || prompt[k] >= V) {
            fprintf(stderr, "slm_ref: token id %d is outside 0..%d\n", prompt[k], V - 1);
            return 2;
        }
    }
    int clamped = 0;
    if (n_prompt + max_new > S) {
        max_new = S - n_prompt;
        clamped = 1;
    }
    if (llm_stage_core_int8_alloc(&m, malloc) != llm_core_stage_count(&m)) {
        fprintf(stderr, "slm_ref: int8 staging failed\n");
        return 1;
    }

    Scratch s;
    s.x = xmalloc((size_t)D * 4);
    s.h = xmalloc((size_t)(F > D ? F : D) * 4);
    s.qkv = xmalloc((size_t)3 * D * 4);
    s.att = xmalloc((size_t)D * 4);
    s.g1 = xmalloc((size_t)F * 4);
    s.g2 = xmalloc((size_t)(P > F ? P : F) * 4);
    s.ple = xmalloc((size_t)L * P * 4);
    s.tmpP = xmalloc((size_t)L * P * 4);
    s.trow = xmalloc((size_t)L * P * 4);
    s.logits = xmalloc((size_t)V * 4);
    s.scores = xmalloc((size_t)S * 4);
    s.kcache = xmalloc((size_t)L * S * D * 4);
    s.vcache = xmalloc((size_t)L * S * D * 4);

#ifdef LLM_INT8_ACT
    int int8 = 1;
#else
    int int8 = 0;
#endif
    printf("MODE int8=%d fast=%d\n", int8, SLM_FAST_MATH ? 1 : 0);
    fflush(stdout);

    slm_rng rng;
    slm_rng_seed(&rng, (uint32_t)seed);
    static slm_cand cand[SLM_NCAND];
    uint64_t t_step = slm_now(), sample_ns = 0;
    for (int k = 0; k < n_prompt; k++) {
        m.head_matvec = k == n_prompt - 1 ? NULL : head_skip;
        llm_forward(&m, prompt[k], k, &s);
    }
#ifdef LLM_PROFILE
    llm_profile_reset(&s);
#endif
    const char *reason = clamped ? "context" : "max_tokens";
    for (int k = 0; k < max_new; k++) {
        uint64_t ts = slm_now();
        float top1, gap;
        int n = slm_topn_dense(s.logits, V, SLM_NCAND, cand);
        int tok = slm_sample(cand, n, &sp, &rng, &top1, &gap);
        uint64_t now = slm_now();
        sample_ns += now - ts;
        printf("T %d %d %llu %.9g %.9g\n", tok, n_prompt + k,
               (unsigned long long)((now - t_step) / 1000u), top1, gap);
#ifdef LLM_PROFILE
        printf("B %llu %llu %llu %llu %llu %llu\n",
               (unsigned long long)(s.profile.input_us / 1000u),
               (unsigned long long)(s.profile.attn_us / 1000u),
               (unsigned long long)(s.profile.ffn_us / 1000u),
               (unsigned long long)(s.profile.ple_us / 1000u),
               (unsigned long long)(s.profile.head_us / 1000u),
               (unsigned long long)(sample_ns / 1000u));
#endif
        fflush(stdout);
        if (stop_eos && tok == REF_EOS_ID) {
            reason = "eos";
            break;
        }
        if (k + 1 == max_new)
            break;
        t_step = slm_now();
        llm_forward(&m, tok, n_prompt + k, &s);
    }
    printf("DONE %s\n", reason);
    fflush(stdout);
    return 0;
}
