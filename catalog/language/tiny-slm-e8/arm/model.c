/* Copyright © 2026 Analog Devices, Inc. */
/* Model binding, guard walk, promotion and on-chip allocation. See model.h. */
#include <string.h>

#include "model.h"
#include "status.h"
#include "kernels/kern.h"
#include "platform/e8_mem.h"

#define SLM_MAX_QT   (3 + 7 * LLM_MAX_LAYERS)
#define SLM_MAX_F32  (2 + 3 * LLM_MAX_LAYERS)

typedef struct {
    QT *qt[SLM_MAX_QT];
    int nqt;
    const float **f32[SLM_MAX_F32];
    int f32n[SLM_MAX_F32];
    int nf32;
} tensor_list;

#define ADD_QT(q)     (t->qt[t->nqt++] = (q))
#define ADD_F32(p, n) (t->f32[t->nf32] = (p), t->f32n[t->nf32++] = (n))

static void list_tensors(Model *m, tensor_list *t)
{
    int L = m->c.n_layers, D = m->c.dim;
    t->nqt = 0;
    t->nf32 = 0;
    ADD_QT(&m->tok_emb);
    ADD_QT(&m->ple_model_proj);
    ADD_F32(&m->ple_proj_norm, m->c.ple_dim);
    ADD_QT(&m->ple_table);
    for (int l = 0; l < L; l++) {
        ADD_F32(&m->attn_norm[l], D);
        ADD_QT(&m->qkv[l]);
        ADD_QT(&m->attn_proj[l]);
        ADD_F32(&m->ffn_norm[l], D);
        ADD_QT(&m->gate[l]);
        ADD_QT(&m->up[l]);
        ADD_QT(&m->down[l]);
        ADD_QT(&m->ple_gate[l]);
        ADD_QT(&m->ple_proj[l]);
        ADD_F32(&m->ple_norm[l], D);
    }
    ADD_F32(&m->out_norm, D);
}

static uint64_t q_bytes(uint64_t rows, uint64_t cols, uint64_t group)
{
    return 4u + rows * ((cols + 1u) / 2u) + rows * ((cols + group - 1u) / group) * 2u;
}

static uint64_t closed_form_len(const Cfg *c, uint32_t header_bytes, int tied, int out_vocab)
{
    uint64_t V = (uint64_t)c->vocab, D = (uint64_t)c->dim, L = (uint64_t)c->n_layers;
    uint64_t F = (uint64_t)c->ffn, P = (uint64_t)c->ple_dim, G = (uint64_t)c->group;
    uint64_t n = header_bytes;
    n += q_bytes(V, D, G) + q_bytes(L * P, D, G) + P * 4u + q_bytes(V, L * P, G);
    n += L * (D * 4u + q_bytes(3u * D, D, G) + q_bytes(D, D, G) + D * 4u + q_bytes(F, D, G) +
              q_bytes(F, D, G) + q_bytes(D, F, G) + q_bytes(P, D, G) + q_bytes(D, P, G) + D * 4u);
    n += D * 4u;
    if (!tied) n += q_bytes((uint64_t)out_vocab, D, G);
    return n;
}

static int in_range(uintptr_t lo, uintptr_t hi, uintptr_t p, uint64_t bytes)
{
    return p >= lo && p <= hi && bytes <= (uint64_t)(hi - p);
}

static uint32_t guard(Model *m, const tensor_list *t, const uint8_t *model, uint32_t model_len)
{
    uint32_t flags = 0, header_bytes, file_flags;
    uintptr_t lo = (uintptr_t)model, hi = lo + model_len;

    memcpy(&header_bytes, model + 8, 4);
    memcpy(&file_flags, model + 12, 4);
    int tied = (file_flags & LLM_FLAG_TIED_HEAD) != 0;
    if (closed_form_len(&m->c, header_bytes, tied, m->out_vocab) != model_len)
        flags |= SLM_G_LENGTH;
    if (!tied || m->out_vocab != SLM_OUT_VOCAB || m->c.vocab < m->out_vocab)
        flags |= SLM_G_VOCAB;

    for (int i = 0; i < t->nqt; i++) {
        const QT *q = t->qt[i];
        uint64_t rows = (uint64_t)(uint32_t)q->rows;
        if (q != &m->ple_table) {
            if (q->n_groups != 1) flags |= SLM_G_GROUP;
            if (q->cols > E8_KERN_MAX_COLS) flags |= SLM_G_COLS;
        }
        if ((uintptr_t)q->scales & 1u) flags |= SLM_G_ALIGN;
        if (!in_range(lo, hi, (uintptr_t)q->codes, rows * (uint32_t)q->row_bytes) ||
            !in_range(lo, hi, (uintptr_t)q->scales, rows * (uint32_t)q->n_groups * 2u))
            flags |= SLM_G_BOUNDS;
    }
    for (int i = 0; i < t->nf32; i++) {
        uintptr_t p = (uintptr_t)*t->f32[i];
        uint64_t n = (uint64_t)t->f32n[i] * 4u;
        if (p & 3u) flags |= SLM_G_ALIGN;
        if (!in_range(lo, hi, p, n)) flags |= SLM_G_BOUNDS;
    }
    return flags;
}

static int promote_qt(QT *q, void *(*alloc)(size_t))
{
    uint32_t code_bytes = (uint32_t)q->rows * (uint32_t)q->row_bytes;
    uint32_t scale_bytes = (uint32_t)q->rows * (uint32_t)q->n_groups * 2u;
    uint32_t code_pad = (code_bytes + 3u) & ~3u;
    uint8_t *dst = (uint8_t *)alloc(code_pad + scale_bytes);
    if (!dst) return -1;
    memcpy(dst, q->codes, code_bytes);
    memcpy(dst + code_pad, q->scales, scale_bytes);
    q->codes = dst;
    q->scales = (const uint16_t *)(void *)(dst + code_pad);
    return 0;
}

static float *alloc_f32(void *(*alloc)(size_t), int n)
{
    return (float *)alloc((size_t)n * sizeof(float));
}

int slm_model_setup(slm_model *sm, const uint8_t *model, uint32_t model_len)
{
    Model *m = &sm->m;
    Scratch *s = &sm->s;
    static tensor_list t;

    memset(sm, 0, sizeof *sm);
    if (llm_load(model, m) != 0) return -SLM_ERR_LOAD;

    list_tensors(m, &t);
    sm->guard_flags = guard(m, &t, model, model_len);
    if (sm->guard_flags) return -SLM_ERR_GUARD;

    m->tok_emb.rows = m->out_vocab;
    m->out_head.rows = m->out_vocab;

    if (promote_qt(&m->tok_emb, e8_mem_alloc_sram)) return -SLM_ERR_MEM;
    m->out_head.codes = m->tok_emb.codes;
    m->out_head.scales = m->tok_emb.scales;
    if (promote_qt(&m->ple_model_proj, e8_mem_alloc_dtcm)) return -SLM_ERR_MEM;
    for (int i = 0; i < t.nf32; i++) {
        int n = t.f32n[i];
        float *dst = alloc_f32(e8_mem_alloc_dtcm, n);
        if (!dst) return -SLM_ERR_MEM;
        memcpy(dst, *t.f32[i], (size_t)n * sizeof(float));
        *t.f32[i] = dst;
    }

    if (llm_stage_core_int8_alloc(m, e8_mem_alloc_dtcm) != llm_core_stage_count(m))
        return -SLM_ERR_MEM;

    int D = m->c.dim, L = m->c.n_layers, P = m->c.ple_dim, F = m->c.ffn, S = m->c.seq_len;
    s->x = alloc_f32(e8_mem_alloc_dtcm, D);
    s->h = alloc_f32(e8_mem_alloc_dtcm, F > D ? F : D);
    s->qkv = alloc_f32(e8_mem_alloc_dtcm, 3 * D);
    s->att = alloc_f32(e8_mem_alloc_dtcm, D);
    s->g1 = alloc_f32(e8_mem_alloc_dtcm, F);
    s->g2 = alloc_f32(e8_mem_alloc_dtcm, P > F ? P : F);
    s->ple = alloc_f32(e8_mem_alloc_dtcm, L * P);
    s->tmpP = alloc_f32(e8_mem_alloc_dtcm, L * P);
    s->trow = alloc_f32(e8_mem_alloc_dtcm, L * P);
    s->scores = alloc_f32(e8_mem_alloc_dtcm, S);
    s->logits = alloc_f32(e8_mem_alloc_dtcm, m->out_vocab);
    s->kcache = alloc_f32(e8_mem_alloc_sram, L * S * D);
    s->vcache = alloc_f32(e8_mem_alloc_sram, L * S * D);
    if (e8_mem_failed()) return -SLM_ERR_MEM;
    return 0;
}
