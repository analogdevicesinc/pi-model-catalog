/* wh_decoder_tiny.c -- whisper-tiny.en's own 4-layer decoder and tied head, greedy, one token per
 * step. Defines wh_stage_decoder() strongly (app/wh_stages.h).
 *
 * Per step t, consuming token `cur` (operation for operation the exporter's host reference of
 * this loop, which calibrated the programs):
 *   x = emb[cur] * emb_scale[cur] + pos[t]                     int8 rows and fp32 positions, PSRAM
 *   per layer l
 *     h = LN_sa(x); q, k, v = dec_qkv.l(h)                      q carries 1/sqrt(dh)
 *     k, v -> the int8 self cache at t (one scale per head)
 *     x += dec_o.l(attend(q, self cache [0, t]))
 *     h = LN_ca(x); q = dec_xq.l(h)
 *     x += dec_xo.l(attend(q, cross K/V of the window))         the encoder's hand-off, SRAM
 *     h = LN_ff(x); x += dec_mlp.l(h)
 *   h = LN(x); c = dec_head(R h)                                coarse int16 logits over the text ids
 *   next = argmax over the K largest c of emb[i] . h * emb_scale[i]
 * Every program input is LN or context output quantized onto the program's own int16 grid; every
 * output is read back through its own grid. The residual x is float and never leaves the M55.
 *
 * Weights. Each program's region 0 is wherever the image put it (pack_tiny.py): in MRAM or PSRAM,
 * read in place over the EXT port, or promoted into SRAM0 / SRAM1 when this stage binds, inside
 * the stage's memory mark, and released when the window is done.
 *
 * Stop rules (WH_ENG_C_STOP_RULES): end of text; a step cap of n_prompt + ceil(4.5 x speech
 * frames / 100) + 8; a repeat of the last k emitted ids for some k in 1..8 (dropped).
 */
#ifdef E8_SAMPLE_MODE
#include "e8fw_internal.h"
#endif
#include <math.h>
#include <string.h>

#include "wh_engine.h"
#include "wh_tk.h"
#include "../platform/wh_time.h"
#include "../platform/wh_cache.h"

#ifndef WH_TINY_TOP_K
#define WH_TINY_TOP_K 128u
#endif
#define N_KIND 5u                 /* qkv, o, xq, xo, mlp */
#define MAX_L  WH_ENC_XKV_MAX_LAYERS
#define MAX_D  512u

static const uint16_t k_gid[N_KIND] = { WH_G_DEC_QKV, WH_G_DEC_O, WH_G_DEC_XQ, WH_G_DEC_XO,
                                        WH_G_DEC_MLP };

typedef struct {
    const wh_enc_out *enc;
    uint32_t L, d, H, dh, S, cap, n_text, pos_rows, vocab;
    wh_eng_bind b[MAX_L][N_KIND];
    wh_eng_bind head;
    uint8_t *arena;
    uint32_t arena_bytes;

    const int8_t  *emb;          /* [vocab][d], PSRAM */
    const float   *emb_s;        /* [vocab]           */
    const float   *pos;          /* [pos_rows][d]     */
    const float   *ln[MAX_L];    /* [6][d]: sa g, sa b, ca g, ca b, ff g, ff b */
    const float   *ln_f;         /* [2][d] */
    const float   *rot;          /* [d][d] */

    int8_t  *sk, *sv;            /* [L][cap][d] */
    float   *sks, *svs;          /* [L][cap][H] */
    float   *x, *h, *q, *ctx, *hr, *scores;
    uint32_t cand[WH_TINY_TOP_K];

    uint32_t stop_reason, step_cap, head_steps;
    uint64_t t_attn, t_npu, t_head_m55;
} wdec;

static wdec D;

#define TRY(x) do { int rc_ = (x); if (rc_ != WH_ENG_OK) return rc_; } while (0)

static const void *table(uint16_t role, uint16_t part, uint8_t dtype, uint32_t bytes, int on_chip)
{
    const wh_tensor_desc *t = wh_model_find(role, part);
    if (!t || t->dtype != dtype || (bytes && t->bytes != bytes)) return 0;
    if (!on_chip) return wh_model_blob(t);
    return wh_eng_resident(wh_eng_tensor_index(role, part));
}

static int plan(void)
{
    const wh_image_hdr *h = wh_model_header();
    if (!h || h->model_id != WH_MODEL_WHISPER_TINY_EN) return WH_ENG_E_GEOMETRY;
    D.L = h->n_dec_layers;
    D.d = h->d_model;
    D.H = h->n_heads;
    D.vocab = h->vocab;
    if (D.L == 0 || D.L > MAX_L || D.d > MAX_D || D.H == 0 || D.d % D.H) return WH_ENG_E_GEOMETRY;
    D.dh = D.d / D.H;
    if (D.enc->n_layers != D.L || D.enc->d_model != D.d || D.enc->heads != D.H) return WH_ENG_E_GEOMETRY;
    D.S = D.enc->S;

    const wh_graph_desc *hg = wh_model_graph(WH_G_DEC_HEAD, 0);
    if (!hg) return WH_ENG_E_MISSING;
    const wh_graph_io *ho = wh_eng_graph_io(hg, 1, 0);
    if (!ho || ho->dtype != WH_DT_INT16) return WH_ENG_E_CONTRACT;
    D.n_text = ho->bytes / 2u;
    if (D.n_text < WH_TINY_TOP_K || D.n_text > D.vocab) return WH_ENG_E_GEOMETRY;
    D.arena_bytes = hg->arena_bytes;
    for (uint32_t l = 0; l < D.L; l++)
        for (uint32_t k = 0; k < N_KIND; k++) {
            const wh_graph_desc *g = wh_model_graph(k_gid[k], (uint16_t)l);
            if (!g) return WH_ENG_E_MISSING;
            if (g->arena_bytes > D.arena_bytes) D.arena_bytes = g->arena_bytes;
        }

    D.emb = (const int8_t *)table(WH_T_TOKEN_EMBED, WH_T_EMBED_PART_TOKEN, WH_DT_INT8,
                                  D.vocab * D.d, 0);
    D.emb_s = (const float *)table(WH_T_TOKEN_EMBED, WH_T_EMBED_PART_SCALE, WH_DT_FP32,
                                   D.vocab * 4u, 0);
    const wh_tensor_desc *pt = wh_model_find(WH_T_TOKEN_EMBED, WH_T_EMBED_PART_POS);
    if (!D.emb || !D.emb_s || !pt || pt->dtype != WH_DT_FP32 || pt->bytes % (D.d * 4u))
        return WH_ENG_E_MISSING;
    D.pos = (const float *)(const void *)wh_model_blob(pt);
    D.pos_rows = pt->bytes / (D.d * 4u);
    D.cap = WH_DEC_KV_CAP < D.pos_rows ? WH_DEC_KV_CAP : D.pos_rows;
    return WH_ENG_OK;
}

static int allocate(void)
{
    for (uint32_t l = 0; l < D.L; l++) {
        D.ln[l] = (const float *)table(WH_T_DEC_LN_W, (uint16_t)l, WH_DT_FP32, 6u * D.d * 4u, 1);
        if (!D.ln[l]) return WH_ENG_E_MEM;
    }
    D.ln_f = (const float *)table(WH_T_DEC_LN_W, WH_DEC_LN_PART_HEAD, WH_DT_FP32, 2u * D.d * 4u, 1);
    D.rot = (const float *)table(WH_T_HEAD_ROT, 0, WH_DT_FP32, D.d * D.d * 4u, 1);
    if (!D.ln_f || !D.rot) return WH_ENG_E_MEM;

    D.arena = wh_eng_arena_alloc(WH_BANK_SRAM0, D.arena_bytes);
    if (!D.arena) return WH_ENG_E_MEM;
    uint32_t kv = D.L * D.cap * D.d, ks = D.L * D.cap * D.H * 4u;
    D.sk = (int8_t *)wh_eng_alloc(WH_BANK_SRAM1, kv, WH_MEM_ALIGN);
    D.sv = (int8_t *)wh_eng_alloc(WH_BANK_SRAM1, kv, WH_MEM_ALIGN);
    D.sks = (float *)wh_eng_alloc(WH_BANK_SRAM1, ks, WH_MEM_ALIGN);
    D.svs = (float *)wh_eng_alloc(WH_BANK_SRAM1, ks, WH_MEM_ALIGN);
    uint32_t nsc = D.enc->S8 > D.cap ? D.enc->S8 : D.cap;
    float *f = (float *)wh_eng_alloc(WH_BANK_SRAM1, (5u * D.d + nsc * D.H) * 4u + nsc * 2u, WH_MEM_ALIGN);
    if (!D.sk || !D.sv || !D.sks || !D.svs || !f) return WH_ENG_E_MEM;
    D.x = f; D.h = f + D.d; D.q = f + 2u * D.d; D.ctx = f + 3u * D.d; D.hr = f + 4u * D.d;
    D.scores = f + 5u * D.d;

    /* Bind every program now: SRAM-tier weights are promoted here, once per window. */
    for (uint32_t l = 0; l < D.L; l++)
        for (uint32_t k = 0; k < N_KIND; k++)
            TRY(wh_eng_bind_graph(&D.b[l][k], k_gid[k], (uint16_t)l, D.arena, D.arena_bytes));
    TRY(wh_eng_bind_graph(&D.head, WH_G_DEC_HEAD, 0, D.arena, D.arena_bytes));
    return WH_ENG_OK;
}

/* in0 <- quantize(v), run, then out j -> float. */
static int put_in(wh_eng_bind *b, const float *v, uint32_t n)
{
    wh_eng_io io;
    TRY(wh_eng_io_in(b, 0, &io));
    if (io.dtype != WH_DT_INT16 || io.zp != 0 || io.bytes != n * 2u) return WH_ENG_E_CONTRACT;
    wh_tk_q16(v, io.scale, (int16_t *)(void *)io.ptr, n);
    return WH_ENG_OK;
}

static int run(wh_eng_bind *b, uint32_t tag)
{
    uint64_t t0 = wh_time_now();
    int rc = wh_eng_run(b, WH_NPU_U85, tag);
    D.t_npu += wh_time_now() - t0;
    return rc;
}

static int out_i16(wh_eng_bind *b, uint32_t j, uint32_t n, const int16_t **p, float *s)
{
    wh_eng_io io;
    TRY(wh_eng_io_get(b, 1, j, &io));
    if (io.dtype != WH_DT_INT16 || io.zp != 0 || io.bytes != n * 2u) return WH_ENG_E_CONTRACT;
    *p = (const int16_t *)(const void *)io.ptr;
    *s = io.scale;
    return WH_ENG_OK;
}

/* x += program(v) */
static int residual(wh_eng_bind *b, const float *v, uint32_t tag)
{
    const int16_t *o; float s;
    TRY(put_in(b, v, D.d));
    TRY(run(b, tag));
    TRY(out_i16(b, 0, D.d, &o, &s));
    wh_tk_acc16(D.x, o, s, D.d);
    return WH_ENG_OK;
}

static int layer(uint32_t l, uint32_t t)
{
    const float *g = D.ln[l];
    const uint32_t d = D.d, H = D.H;
    const int16_t *o; float s;

    /* self-attention */
    wh_tk_ln(D.x, g, g + d, D.h, d);
    wh_eng_bind *b = &D.b[l][0];
    TRY(put_in(b, D.h, d));
    TRY(run(b, t));
    TRY(out_i16(b, 0, d, &o, &s));
    wh_tk_deq16(o, s, D.q, d);
    int8_t *sk = D.sk + ((size_t)l * D.cap + t) * d, *sv = D.sv + ((size_t)l * D.cap + t) * d;
    float *sks = D.sks + ((size_t)l * D.cap + t) * H, *svs = D.svs + ((size_t)l * D.cap + t) * H;
    TRY(out_i16(b, 1, d, &o, &s));
    wh_tk_store8(o, s, 1u, d, D.dh, sk, sks);
    TRY(out_i16(b, 2, d, &o, &s));
    wh_tk_store8(o, s, 1u, d, D.dh, sv, svs);
    uint64_t ta = wh_time_now();
    wh_tk_attend(D.q, D.sk + (size_t)l * D.cap * d, D.sks + (size_t)l * D.cap * H,
                 D.sv + (size_t)l * D.cap * d, D.svs + (size_t)l * D.cap * H, t + 1u, H, D.dh,
                 D.scores, D.ctx);
    D.t_attn += wh_time_now() - ta;
    TRY(residual(&D.b[l][1], D.ctx, t));

    /* cross-attention */
    wh_tk_ln(D.x, g + 2u * d, g + 3u * d, D.h, d);
    b = &D.b[l][2];
    TRY(put_in(b, D.h, d));
    TRY(run(b, t));
    TRY(out_i16(b, 0, d, &o, &s));
    wh_tk_deq16(o, s, D.q, d);
    ta = wh_time_now();
    wh_tk_attend_vt(D.q, wh_xk(D.enc, l), wh_xks(D.enc, l), wh_xvt(D.enc, l), wh_xvs(D.enc, l),
                    D.S, D.enc->S8, H, D.dh, D.scores, D.ctx);
    D.t_attn += wh_time_now() - ta;
    TRY(residual(&D.b[l][3], D.ctx, t));

    /* MLP */
    wh_tk_ln(D.x, g + 4u * d, g + 5u * d, D.h, d);
    return residual(&D.b[l][4], D.h, t);
}

static int head(uint32_t t, uint32_t *out)
{
    uint64_t t0 = wh_time_now();
    wh_tk_ln(D.x, D.ln_f, D.ln_f + D.d, D.h, D.d);
    wh_tk_matvec(D.rot, D.h, D.hr, D.d);
    TRY(put_in(&D.head, D.hr, D.d));
    uint64_t t1 = wh_time_now();
    TRY(run(&D.head, t));
    uint64_t t2 = wh_time_now();
    const int16_t *c; float s;
    TRY(out_i16(&D.head, 0, D.n_text, &c, &s));
    if (wh_engine_wants(WH_VS_DEC_LOGITS, t)) {
        wh_engine_publish(WH_VS_DEC_LOGITS, t, c, D.n_text * 2u);
        return WH_ENG_OK;
    }
    wh_tk_top_k(c, D.n_text, WH_TINY_TOP_K, D.cand);
    uint32_t best = D.cand[0];
    float bv = -INFINITY;
    for (uint32_t i = 0; i < WH_TINY_TOP_K; i++) {
        uint32_t id = D.cand[i];
        float v = wh_tk_dot8(D.emb + (size_t)id * D.d, D.emb_s[id], D.h, D.d);
        if (v > bv || (v == bv && id < best)) { bv = v; best = id; }
    }
    *out = best;
    D.head_steps++;
    D.t_head_m55 += (t1 - t0) + (wh_time_now() - t2);
    return WH_ENG_OK;
}

static uint32_t repeat_period(const uint32_t *e, uint32_t n)
{
    for (uint32_t k = 1u; k <= WH_DEC_REPEAT_MAX_K; k++) {
        if (n < 2u * k) break;
        uint32_t i = 0;
        while (i < k && e[n - k + i] == e[n - 2u * k + i]) i++;
        if (i == k) return k;
    }
    return 0u;
}

static int decode(wh_stage_ctx *ctx)
{
    /* whisper-tiny.en's forced prefix. The ids belong to the tokenizer, so they are compile-time
     * with a -D override, and the ones in force are published. */
    const uint32_t prompt[2] = { WH_TOK_SOT, WH_TOK_NOTS };
    const uint32_t n_prompt  = 2u;

    uint32_t steps = ctx->max_tokens ? ctx->max_tokens : 1u;
    if (steps > D.cap) steps = D.cap;
    if (steps > ctx->token_cap) steps = ctx->token_cap;

    int stop_rules = (wh_engine_ctrl() & WH_ENG_C_STOP_RULES) ? 1 : 0;
    if (stop_rules && ctx->speech_frames) {
        uint32_t s = n_prompt + (9u * ctx->speech_frames + 199u) / 200u + 8u;
        if (s < steps) steps = s;
    }
    D.step_cap = steps;
    D.stop_reason = WH_DEC_STOP_CAP;

    uint32_t cur = prompt[0];
    for (uint32_t t = 0; t < steps; t++) {
#ifdef E8_SAMPLE_MODE
        const uint64_t t_step = wh_time_now();
#endif
        const int8_t *e = D.emb + (size_t)cur * D.d;
        const float es = D.emb_s[cur], *p = D.pos + (size_t)t * D.d;
        for (uint32_t i = 0; i < D.d; i++) D.x[i] = (float)e[i] * es + p[i];

        for (uint32_t l = 0; l < D.L; l++) {
            TRY(layer(l, t));
            if (wh_engine_wants(WH_VS_DEC_BLOCK, t * 16u + l)) {
                wh_engine_publish(WH_VS_DEC_BLOCK, t * 16u + l, D.x, D.d * 4u);
                return WH_ENG_OK;
            }
        }
        if (t + 1u < n_prompt) { cur = prompt[t + 1u]; continue; }

        uint32_t next = 0;
        uint64_t th = wh_time_now();
        int rc = head(t, &next);
        ctx->head_cycles += wh_time_now() - th;
        if (rc != WH_ENG_OK || wh_engine_stopped()) return rc;
#ifdef E8_SAMPLE_MODE
        /* One decoded token: the layers and the head of a step that chose a token. */
        e8fw_exec_record((uint32_t)(wh_time_now() - t_step));
#endif

        if (next == WH_TOK_EOT) { D.stop_reason = WH_DEC_STOP_EOT; break; }
        if (ctx->tokens < ctx->token_cap) ctx->token_ids[ctx->tokens++] = next;
        if (stop_rules) {
            uint32_t k = repeat_period(ctx->token_ids, ctx->tokens);
            if (k) {
                ctx->tokens -= k;
                D.stop_reason = WH_DEC_STOP_REPEAT;
                break;
            }
        }
        cur = next;
    }
    if (wh_engine_wants(WH_VS_TOKENS, 0))
        wh_engine_publish(WH_VS_TOKENS, 0, ctx->token_ids, ctx->tokens * 4u);
    return WH_ENG_OK;
}

static int decoder_run(wh_stage_ctx *ctx)
{
    memset(&D, 0, sizeof D);
    D.stop_reason = WH_DEC_STOP_UNSET;
    D.enc = wh_encoder_output();
    if (!D.enc || !D.enc->valid) return WH_ENG_E_MISSING;
    TRY(plan());
    TRY(allocate());
    wh_engine_put(E_DEC_KVCAP, D.cap);
    wh_engine_put(E_DEC_VOCAB, D.n_text);
    wh_engine_put(E_DEC_EOT,   WH_TOK_EOT);
    wh_engine_put(E_DEC_SOT,   WH_TOK_SOT);
    return decode(ctx);
}

int wh_stage_decoder(wh_stage_ctx *ctx)
{
    if (!ctx) return WH_ENG_E_ARG;
    int rc = wh_engine_init(ctx);
    D.stop_reason = WH_DEC_STOP_UNSET;
    D.step_cap = 0u;

    uint64_t t0 = wh_time_now();
    uint64_t h0 = ctx->head_cycles;
    if (rc == WH_ENG_OK && !wh_engine_stopped()) {
        wh_eng_mark_t mk;
        wh_eng_mark(&mk);
        rc = decoder_run(ctx);
        if (!wh_engine_stopped()) wh_eng_release(&mk);
    }
    ctx->dec_cycles += (wh_time_now() - t0) - (ctx->head_cycles - h0);

    wh_engine_put(E_DEC_TOKENS,      ctx->tokens);
    wh_engine_put(E_DEC_HEAD_STEPS,  D.head_steps);
    wh_engine_put(E_DEC_TAIL_MAX,    WH_TINY_TOP_K);
    wh_engine_put(E_DEC_STOP_REASON, D.stop_reason);
    wh_engine_put(E_DEC_STEP_CAP,    D.step_cap);
    wh_engine_put(E_DEC_T_ATTN,      (uint32_t)D.t_attn);
    wh_engine_put(E_DEC_T_NPU,       (uint32_t)D.t_npu);
    wh_engine_put(E_DEC_T_HEAD_M55,  (uint32_t)D.t_head_m55);
    wh_engine_publish_block(rc);
    return rc;
}
