/* wh_encoder.c -- the whisper-tiny.en encoder on the Ethos-U85, in the ExecuTorch arena model, plus
 * the decoder's once-per-window cross-attention K/V.
 *
 * Defines wh_stage_encoder() strongly, which displaces the weak stub in app/wh_stages.c at link
 * time (app/wh_stages.h has the mechanism).
 *
 * No number in this file is a measurement except where a comment quotes one with its source.
 *
 * 1. The schedule (15 s window: F = 1500 mel frames, S = 750 positions; every size below is read
 *    from the image's GRAPH_IO rows; the numbers in brackets are whisper-base's 10 s image, where
 *    the graph set came from)
 *   mel      [F][80] int8 @ 1/127 from the mel ring (or WH_T_GOLDEN_MEL), re-gridded to
 *            enc_stem.0's input grid only if that grid differs (in the shipped image it does
 *            not: the export pins that input).
 *   stem A   enc_stem.0, F/RA tiles [2 x 500]: in0 = im2col3(mel) rows, padded with in0's zp;
 *            out0 -> H8 [F][d] on enc_stem.1's in0 grid (a memcpy when the export pinned them).
 *   stem B   enc_stem.1, S/RB tiles [2 x 250]: in0 = im2col3s2(H8) rows, padded with in0's zp
 *            [-118]; in1 = WH_T_ENC_POS rows, copied from PSRAM; out0 -> X [S][d] int16.
 *   layer l  (a) enc_qkvo.l, S/RQ tiles [1 x 500]: in0 = LayerNorm(X) onto in0's grid
 *                [int8, zp up to 49]; out0/1/2 -> Q [S][d] / KT [d][S] / V [H][S][dh], each
 *                re-gridded onto enc_attn.l's in0/1/2 grid as it is copied (strided for KT).
 *            (b) enc_attn.l, S/BQ blocks [10 x 50]: in0 = Q rows, in1 = KT, in2 = V (all of them,
 *                every block -- Vela does not keep inputs alive), in3 = X rows re-gridded;
 *                out0 -> X rows.
 *            (c) enc_mlp.l, S/RM tiles [4 x 125]: in0 = X rows re-gridded, in1 = LayerNorm(X
 *                rows) onto in1's grid [int16]; out0 -> X rows.
 *   cross    dec_xkv.l for every decoder layer, S/RX tiles [1 x 750]: in0 = whisper's ln_post(X
 *            rows), computed here (the NPU boundary is the post-LN int16 tensor, because an
 *            in-graph LN on a residual with crest ~193 cannot represent (x-mean)^2 in int16),
 *            gamma/beta from WH_T_DEC_LN_W part WH_DEC_LN_PART_POST, onto in0's grid; out0 / out1
 *            (K / V rows, int16) re-stored as int8 rows with one scale per (position, head) into
 *            cross[l] (wh_engine.h, the hand-off).
 *
 * Every graph is bound, its one weight blob claimed from a one-slot ring, run over its tiles, and
 * released before the next graph binds. All inputs are copied in, every invocation.
 *
 * 2. X has no single grid
 * MEASURED (read from the 10 s image's GRAPH_IO rows): the residual stream is int16 zp 0
 * everywhere, but its scale is whatever its last producer emitted -- 2^-12 out of the stem and through the first
 * layers, then 0.000437558 (mlp.2), 0.000426129 (attn.3), 0.013466253 (mlp.3), ... 0.014381002
 * (mlp.5, the encoder output). Re-gridding X to one fixed scale would clip it by ~30x from layer 3
 * on. So X carries its producer's grid (E.xg), updated after the last tile of every graph that
 * writes it, and every consumer reads X through wh_requant(E.xg -> its own input grid). The export
 * pins those seams equal, so in practice every one of those calls is a memcpy -- but the equality
 * is checked per call, never assumed. Within attn(l) and mlp(l) each tile reads rows that have not
 * been overwritten yet, so they are still on the previous producer's grid; the grid switches only
 * once the whole layer has written X. (A verify published mid-layer therefore holds two grids.)
 *
 * 3. Memory -- [PROJ] from the 10 s scratch sizes, not measured on the board
 *   before the mark   cross: n_dec x (K + V + scales) = 4 x 612,000 B   SRAM0, survives the stage
 *   after the mark    arena = max scratch [2,176,000]                    SRAM0 only
 *                     one ring slot = largest streamed blob [2,203,904]  SRAM0 only
 *                     command streams, LN tables (+ ln_post), GRAPH_IO   SRAM0 only (promotions)
 *                     X = S*d*2 int16 [512,000]                          SRAM1
 *                     scratch = max(H8 [512,000], Q+KT+V [768,000])      SRAM1 (H8 is dead by then)
 * Everything after the mark is released before the decoder allocates, via wh_eng_release(), which
 * also drops the residency entries promoted in between (a released command stream must not be
 * found again by address). The bank split: every PSRAM copy and DMA destination (arena,
 * ring slot, promotions) is SRAM0 or a named failure, and only CPU-computed buffers (X, the M55
 * scratch; cross if SRAM0 is short) may sit in SRAM1. A CPU buffer whose bank visibly lacks the
 * room is swapped for the other (wh_eng_alloc) rather than failed-and-retried, so R_MEM_FAIL stays
 * a real 0.
 */
#include <string.h>

#include "wh_engine.h"
#include "wh_audio.h"
#include "wh_tk.h"
#include "../platform/wh_time.h"
#include "../platform/wh_cache.h"

#ifndef WH_ENC_MAX_LAYERS
#define WH_ENC_MAX_LAYERS 16u      /* Whisper base has 6 */
#endif

/* State. One window at a time; nothing here is re-entrant and nothing needs to be. */
static wh_enc_out s_out;
const wh_enc_out *wh_encoder_output(void) { return &s_out; }

typedef struct {
    const wh_image_hdr *h;
    wh_npu_id_t dev;

    /* geometry, all derived from GRAPH_IO */
    uint32_t F, S, D, L, H, DH;
    uint32_t RA, nA;          /* stem A rows per tile, tiles          */
    uint32_t RB, nB;          /* stem B                                */
    uint32_t RQ, nQ;          /* enc_qkvo                              */
    uint32_t BQ, nblk;        /* enc_attn query blocks                 */
    uint32_t RM, nM;          /* enc_mlp                               */
    uint32_t Lx, RX, nX;      /* dec_xkv: layers, rows per tile, tiles */
    uint32_t arena_need;
    uint32_t q_max, kt_max, v_max;   /* staging slot sizes, max over layers */
    uint32_t mel_scratch;            /* 0 unless the mel needs re-gridding  */
    int      mel_regrid;
    wh_qgrid h8g;                    /* H8's grid == enc_stem.1 in0         */

    const uint8_t *pos;              /* WH_T_ENC_POS blob (PSRAM)           */

    /* buffers */
    uint8_t *arena;
    int16_t *X;
    wh_qgrid xg;                     /* X's CURRENT grid -- see banner 2    */
    uint8_t *scratch;
    uint32_t scratch_bytes;
    const int8_t *mel;
    const float  *ln[WH_ENC_MAX_LAYERS];
    const float  *ln_post;           /* [2][d] gamma, beta; NULL when Lx == 0 */

    wh_wring ring;
    uint32_t used0[2];               /* wh_mem_used at stage entry          */
    uint32_t peak[2];                /* highest wh_mem_used seen in-stage   */
} wenc;

static wenc E;

/* The one bind in use. File scope, not a local: a bind carries 16 resolved IOs and the HP stack is
 * 8 KiB (APP_HP_STACK_SIZE). */
static wh_eng_bind B;

static const float k_mel_scale = 1.0f / (float)WH_MEL_SCALE_NUM;

/* E_ENC_T_REGRID / _XOUT / _IM2COL, in DWT cycles, per stage. */
static uint32_t s_t_regrid, s_t_xout, s_t_im2col;

static void note_peak(void)
{
    uint32_t u0 = wh_mem_used(WH_BANK_SRAM0), u1 = wh_mem_used(WH_BANK_SRAM1);
    if (u0 > E.peak[0]) E.peak[0] = u0;
    if (u1 > E.peak[1]) E.peak[1] = u1;
}

static wh_qgrid grid_of(uint8_t dt, float s, int32_t zp)
{
    wh_qgrid q;
    memset(&q, 0, sizeof q);
    q.dtype = dt; q.scale = s; q.zp = zp;
    return q;
}

/* X is int16 zp 0 by construction of the recipe; LayerNorm's source contract depends on it and the
 * packer hard-fails otherwise. Checked at every producer anyway, because a graph that broke it
 * would otherwise be read as int16-zp-0 bytes that are not. */
static int x_grid_ok(uint8_t dt, int32_t zp, float s)
{
    return dt == WH_DT_INT16 && zp == 0 && s > 0.0f;
}

/* Planning: every size from GRAPH_IO, nothing allocated. */
static int need_io(const wh_graph_desc *g, int out, uint32_t sig, const wh_graph_io **io)
{
    *io = wh_eng_graph_io(g, out, sig);
    if (!*io) return WH_ENG_E_CONTRACT;
    if (wh_q_esz((*io)->dtype) == 0 || (*io)->bytes == 0 || !((*io)->scale > 0.0f))
        return WH_ENG_E_CONTRACT;
    return WH_ENG_OK;
}

#define TRY(x) do { int rc_ = (x); if (rc_ != WH_ENG_OK) return rc_; } while (0)

static void need_arena(const wh_graph_desc *g)
{
    if (g->arena_bytes > E.arena_need) E.arena_need = g->arena_bytes;
}

/* rows = bytes / (width * esz), exactly, or 0. */
static uint32_t rows_of(const wh_graph_io *io, uint32_t width)
{
    uint32_t e = wh_q_esz(io->dtype);
    uint64_t w = (uint64_t)width * e;
    if (w == 0 || io->bytes % w) return 0;
    return (uint32_t)(io->bytes / w);
}

static int plan_stem(void)
{
    const wh_graph_io *a0, *ao, *b0, *b1, *bo;
    const wh_graph_desc *sa = wh_model_graph(WH_G_ENC_STEM, 0);
    const wh_graph_desc *sb = wh_model_graph(WH_G_ENC_STEM, 1);
    if (!sa || !sb) return WH_ENG_E_MISSING;
    need_arena(sa); need_arena(sb);

    TRY(need_io(sa, 0, 0, &a0));
    TRY(need_io(sa, 1, 0, &ao));
    if (a0->dtype != WH_DT_INT8) return WH_ENG_E_CONTRACT;   /* im2col moves bytes */
    E.RA = rows_of(a0, 3u * WH_N_MELS);
    if (E.RA == 0 || E.F % E.RA) return WH_ENG_E_GEOMETRY;
    E.nA = E.F / E.RA;
    if (ao->bytes != E.RA * E.D * wh_q_esz(ao->dtype)) return WH_ENG_E_GEOMETRY;
    E.mel_regrid = !(a0->zero_point == WH_MEL_ZERO_POINT && a0->scale == k_mel_scale);
    E.mel_scratch = E.mel_regrid ? E.F * WH_N_MELS : 0u;

    TRY(need_io(sb, 0, 0, &b0));
    TRY(need_io(sb, 0, 1, &b1));
    TRY(need_io(sb, 1, 0, &bo));
    if (b0->dtype != WH_DT_INT8 || !wh_q_dst_ok(b0->dtype, b0->zero_point)) return WH_ENG_E_CONTRACT;
    E.h8g = grid_of(b0->dtype, b0->scale, b0->zero_point);
    E.RB = rows_of(b0, 3u * E.D);
    if (E.RB == 0 || E.S % E.RB) return WH_ENG_E_GEOMETRY;
    E.nB = E.S / E.RB;
    if (b1->dtype != WH_DT_INT16 || b1->bytes != E.RB * E.D * 2u) return WH_ENG_E_CONTRACT;
    if (!x_grid_ok(bo->dtype, bo->zero_point, bo->scale)) return WH_ENG_E_CONTRACT;
    if (bo->bytes != E.RB * E.D * 2u) return WH_ENG_E_GEOMETRY;

    /* The positional table rides in the image on enc_stem.1 in1's grid (the packer asserts it; the
     * tensor descriptor has no field to carry a scale, so it cannot be re-checked here). */
    const wh_tensor_desc *pt = wh_model_find(WH_T_ENC_POS, 0);
    if (!pt) return WH_ENG_E_MISSING;
    if (pt->dtype != WH_DT_INT16 || pt->bytes < E.S * E.D * 2u) return WH_ENG_E_GEOMETRY;
    E.pos = wh_model_blob(pt);
    return E.pos ? WH_ENG_OK : WH_ENG_E_MISSING;
}

static int plan_layers(void)
{
    for (uint32_t l = 0; l < E.L; l++) {
        const wh_graph_desc *q = wh_model_graph(WH_G_ENC_QKVO, (uint16_t)l);
        const wh_graph_desc *a = wh_model_graph(WH_G_ENC_ATTN, (uint16_t)l);
        const wh_graph_desc *m = wh_model_graph(WH_G_ENC_MLP,  (uint16_t)l);
        if (!q || !a || !m) return WH_ENG_E_MISSING;
        need_arena(q); need_arena(a); need_arena(m);
        const wh_graph_io *qi, *qo0, *qo1, *qo2, *ai0, *ai1, *ai2, *ai3, *ao, *mi0, *mi1, *mo;

        /* enc_qkvo.l */
        TRY(need_io(q, 0, 0, &qi));
        TRY(need_io(q, 1, 0, &qo0)); TRY(need_io(q, 1, 1, &qo1)); TRY(need_io(q, 1, 2, &qo2));
        if (!wh_q_dst_ok(qi->dtype, qi->zero_point)) return WH_ENG_E_CONTRACT;
        uint32_t rq = rows_of(qi, E.D);
        if (rq == 0 || E.S % rq || (l && rq != E.RQ)) return WH_ENG_E_GEOMETRY;
        E.RQ = rq;
        if (qo0->bytes != rq * E.D * wh_q_esz(qo0->dtype)) return WH_ENG_E_GEOMETRY;
        if (qo1->bytes != E.D * rq * wh_q_esz(qo1->dtype)) return WH_ENG_E_GEOMETRY;   /* [H][dh][R] */
        if (qo2->bytes != E.H * rq * E.DH * wh_q_esz(qo2->dtype)) return WH_ENG_E_GEOMETRY;

        /* enc_attn.l */
        TRY(need_io(a, 0, 0, &ai0)); TRY(need_io(a, 0, 1, &ai1));
        TRY(need_io(a, 0, 2, &ai2)); TRY(need_io(a, 0, 3, &ai3));
        TRY(need_io(a, 1, 0, &ao));
        if (!wh_q_dst_ok(ai0->dtype, ai0->zero_point) || !wh_q_dst_ok(ai1->dtype, ai1->zero_point) ||
            !wh_q_dst_ok(ai2->dtype, ai2->zero_point) || !wh_q_dst_ok(ai3->dtype, ai3->zero_point))
            return WH_ENG_E_CONTRACT;
        uint32_t bq = rows_of(ai0, E.D);
        if (bq == 0 || E.S % bq || (l && bq != E.BQ)) return WH_ENG_E_GEOMETRY;
        E.BQ = bq;
        if (ai1->bytes != E.D * E.S * wh_q_esz(ai1->dtype)) return WH_ENG_E_GEOMETRY;
        if (ai2->bytes != E.H * E.S * E.DH * wh_q_esz(ai2->dtype)) return WH_ENG_E_GEOMETRY;
        if (ai3->bytes != bq * E.D * wh_q_esz(ai3->dtype)) return WH_ENG_E_GEOMETRY;
        if (!x_grid_ok(ao->dtype, ao->zero_point, ao->scale)) return WH_ENG_E_CONTRACT;
        if (ao->bytes != bq * E.D * 2u) return WH_ENG_E_GEOMETRY;
        uint32_t qs = E.S * E.D * wh_q_esz(ai0->dtype);
        if (qs > E.q_max) E.q_max = qs;
        if (ai1->bytes > E.kt_max) E.kt_max = ai1->bytes;
        if (ai2->bytes > E.v_max)  E.v_max  = ai2->bytes;

        /* enc_mlp.l */
        TRY(need_io(m, 0, 0, &mi0)); TRY(need_io(m, 0, 1, &mi1)); TRY(need_io(m, 1, 0, &mo));
        if (!wh_q_dst_ok(mi0->dtype, mi0->zero_point) || !wh_q_dst_ok(mi1->dtype, mi1->zero_point))
            return WH_ENG_E_CONTRACT;
        uint32_t rm = rows_of(mi0, E.D);
        if (rm == 0 || E.S % rm || (l && rm != E.RM)) return WH_ENG_E_GEOMETRY;
        E.RM = rm;
        if (mi1->bytes != rm * E.D * wh_q_esz(mi1->dtype)) return WH_ENG_E_GEOMETRY;
        if (!x_grid_ok(mo->dtype, mo->zero_point, mo->scale)) return WH_ENG_E_CONTRACT;
        if (mo->bytes != rm * E.D * 2u) return WH_ENG_E_GEOMETRY;

        /* LayerNorm parameters: [4][d] fp32 = qkvo gamma, qkvo beta, mlp gamma, mlp beta. */
        const wh_tensor_desc *ln = wh_model_find(WH_T_ENC_LN_W, (uint16_t)l);
        if (!ln) return WH_ENG_E_MISSING;
        if (ln->dtype != WH_DT_FP32 || ln->bytes != 4u * E.D * 4u) return WH_ENG_E_GEOMETRY;
    }
    E.nQ = E.S / E.RQ;
    E.nblk = E.S / E.BQ;
    E.nM = E.S / E.RM;
    return WH_ENG_OK;
}

/* Cross K/V. Absent graphs are not an error here: an encoder-only image still has a bisectable
 * encoder, and the decoder refuses on n_layers == 0. Present-but-inconsistent graphs are.
 * dec_xkv.l: in0 = ln_post(X rows) [RX][d] int16, out0 = K rows, out1 = V rows, [RX][d] int16. */
static int plan_xattn(void)
{
    E.Lx = 0;
    if (E.h->n_dec_layers == 0 || !wh_model_graph(WH_G_DEC_XATTN_KV, 0)) return WH_ENG_OK;
    if (E.h->n_dec_layers > WH_ENC_XKV_MAX_LAYERS) return WH_ENG_E_GEOMETRY;

    for (uint32_t l = 0; l < E.h->n_dec_layers; l++) {
        const wh_graph_desc *x = wh_model_graph(WH_G_DEC_XATTN_KV, (uint16_t)l);
        if (!x) return WH_ENG_E_MISSING;
        need_arena(x);
        const wh_graph_io *xi, *xo0, *xo1;
        TRY(need_io(x, 0, 0, &xi)); TRY(need_io(x, 1, 0, &xo0)); TRY(need_io(x, 1, 1, &xo1));
        if (!wh_q_dst_ok(xi->dtype, xi->zero_point)) return WH_ENG_E_CONTRACT;
        if (xo0->dtype != WH_DT_INT16 || xo1->dtype != WH_DT_INT16 || xo0->zero_point || xo1->zero_point)
            return WH_ENG_E_CONTRACT;
        uint32_t rx = rows_of(xi, E.D);
        if (rx == 0 || E.S % rx || (l && rx != E.RX)) return WH_ENG_E_GEOMETRY;
        if (rows_of(xo0, E.D) != rx || rows_of(xo1, E.D) != rx) return WH_ENG_E_GEOMETRY;
        E.RX = rx;
    }
    E.Lx = E.h->n_dec_layers;
    E.nX = E.S / E.RX;

    /* whisper's ln_post, which the dec_xkv programs do not contain. */
    const wh_tensor_desc *lp = wh_model_find(WH_T_DEC_LN_W, (uint16_t)WH_DEC_LN_PART_POST);
    if (!lp) return WH_ENG_E_MISSING;
    if (lp->dtype != WH_DT_FP32 || lp->bytes != 2u * E.D * 4u) return WH_ENG_E_GEOMETRY;
    return WH_ENG_OK;
}

static int plan(wh_stage_ctx *ctx)
{
    memset(&E, 0, sizeof E);
    E.h = wh_model_header();
    if (!E.h) return WH_ENG_E_MISSING;
    E.dev = (wh_npu_id_t)ctx->npu;
    E.D = E.h->d_model;
    E.L = E.h->n_enc_layers;
    E.H = E.h->n_heads;
    if (E.D == 0 || E.L == 0 || E.L > WH_ENC_MAX_LAYERS) return WH_ENG_E_GEOMETRY;
    if (E.H == 0 || E.D % E.H) return WH_ENG_E_GEOMETRY;
    E.DH = E.D / E.H;

    /* The graphs were compiled for a specific window. Running them against a different one is not
     * a slow path, it is wrong output, so it is refused rather than adapted. */
    E.F = ctx->window_frames;
    if (E.F == 0 || (E.F & 1u)) return WH_ENG_E_GEOMETRY;
    if (E.h->enc_window_frames && E.h->enc_window_frames != E.F) return WH_ENG_E_GEOMETRY;
    E.S = E.F / 2u;
    if (E.h->audio_ctx && E.h->audio_ctx != E.S) return WH_ENG_E_GEOMETRY;

    TRY(plan_stem());
    TRY(plan_layers());
    TRY(plan_xattn());

    /* The M55 scratch: H8 (after any mel re-grid copy) during the stem, then Q|KT|V. */
    uint32_t stem = E.mel_scratch + E.F * E.D * wh_q_esz(E.h8g.dtype);
    uint32_t qkv  = E.q_max + E.kt_max + E.v_max;
    E.scratch_bytes = (stem > qkv) ? stem : qkv;
    if (E.arena_need == 0) return WH_ENG_E_CONTRACT;
    return WH_ENG_OK;
}

/* Allocation */
static uint32_t s8(void) { return (E.S + 7u) & ~7u; }

static uint32_t cross_bytes(void)
{
    return (E.S + s8()) * E.D + 2u * E.S * E.H * (uint32_t)sizeof(float);
}

static int alloc_cross(void)
{
    uint32_t per = cross_bytes();
    if (E.Lx == 0) return WH_ENG_OK;
    /* Allocated once and kept: a second window must not leak another 2.4 MB under nobody's mark. */
    for (uint32_t l = 0; l < E.Lx; l++) {
        if (s_out.cross[l] && s_out.cross_bytes == per) continue;
        s_out.cross[l] = (uint8_t *)wh_eng_alloc(WH_BANK_SRAM0, per, WH_MEM_ALIGN);
        if (!s_out.cross[l]) return WH_ENG_E_MEM;
        memset(s_out.cross[l], 0, per);
    }
    s_out.cross_bytes = per;
    s_out.S = E.S;
    s_out.d_model = E.D;
    s_out.heads = E.H;
    s_out.dh = E.DH;
    s_out.S8 = s8();
    return WH_ENG_OK;
}

static int allocate(void)
{
    /* NPU-facing and large first, in SRAM0. */
    E.arena = wh_eng_arena_alloc(WH_BANK_SRAM0, E.arena_need);
    if (!E.arena) return WH_ENG_E_MEM;

    if (!(wh_engine_ctrl() & WH_ENG_C_NO_STREAM)) {
        /* The slot is a DMA destination: SRAM0 or a named failure, never SRAM1. */
        TRY(wh_wring_init(&E.ring, WH_BANK_SRAM0, 1u, 0u));
        wh_engine_put(E_RING_SLOTS, E.ring.nslots);
        wh_engine_put(E_RING_BYTES, E.ring.granule);
    }

    /* M55-side buffers in SRAM1. */
    E.X = (int16_t *)wh_eng_alloc(WH_BANK_SRAM1, E.S * E.D * 2u, WH_MEM_ALIGN);
    if (!E.X) return WH_ENG_E_MEM;
    E.scratch = (uint8_t *)wh_eng_alloc(WH_BANK_SRAM1, E.scratch_bytes, WH_MEM_ALIGN);
    if (!E.scratch) return WH_ENG_E_MEM;
    /* Zeroed once so a verify of a partly written buffer is a function of this run only. */
    memset(E.X, 0, (size_t)E.S * E.D * 2u);
    memset(E.scratch, 0, E.scratch_bytes);
    note_peak();
    return WH_ENG_OK;
}

static int8_t  *h8_buf(void) { return (int8_t *)(E.scratch + E.mel_scratch); }
static uint8_t *q_buf(void)  { return E.scratch; }
static uint8_t *kt_buf(void) { return E.scratch + E.q_max; }
static uint8_t *v_buf(void)  { return E.scratch + E.q_max + E.kt_max; }
static int16_t *x_row(uint32_t r) { return E.X + (size_t)r * E.D; }

/* The mel window the encoder consumes */
/* Which mel frame the window ends at (wh_stages.h, wh_stage_ctx.window_end).
 *
 * 0 means "the latest frames", which is what every replay run gets. Live mode pins the end index instead, because the
 * capture side keeps producing frames while the encoder runs and a window defined by when the
 * encoder happened to ask is a different tensor at every site that asks.
 *
 * Both sites that fetch a window go through here, mel_source() and the WH_VS_MEL verify publish
 * in encoder_run(). Computing wh_mel_frames_ready() separately at each would, on a live run, publish one
 * window and encode another under one frame range. */
static uint64_t mel_window_end(const wh_stage_ctx *ctx)
{
    return (ctx && ctx->window_end) ? ctx->window_end : wh_mel_frames_ready();
}

static int mel_source(wh_stage_ctx *ctx)
{
    uint32_t need = E.F * WH_N_MELS;
    if (wh_engine_ctrl() & WH_ENG_C_GOLDEN_MEL) {
        /* The host's own log-mel, packed into the image on the mel ring's grid. This is what makes
         * the encoder bisectable against the exporter without the front end. */
        uint32_t ti = wh_eng_tensor_index(WH_T_GOLDEN_MEL, 0);
        if (ti == WH_TENSOR_NONE) return WH_ENG_E_AUDIO;
        const wh_tensor_desc *t = wh_model_tensor(ti);
        if (!t || t->dtype != WH_DT_INT8) return WH_ENG_E_CONTRACT;   /* not the ring's format */
        if (t->bytes < need) return WH_ENG_E_GEOMETRY;
        E.mel = (const int8_t *)wh_eng_resident(ti);
        note_peak();
        return E.mel ? WH_ENG_OK : WH_ENG_E_MEM;
    }
    if (ctx && ctx->mel_override) {
        E.mel = ctx->mel_override;
        return WH_ENG_OK;
    }
    uint64_t end = mel_window_end(ctx);
    if (end < E.F) return WH_ENG_E_AUDIO;
    E.mel = wh_mel_window(end - E.F, E.F);
    return E.mel ? WH_ENG_OK : WH_ENG_E_AUDIO;   /* straddles the ring wrap, or overwritten */
}

/* Bind / run helpers over the one static bind. */
static int bind(uint16_t id, uint16_t part)
{
    TRY(wh_eng_bind_graph(&B, id, part, E.arena, E.arena_need));
    note_peak();
    return wh_eng_bind_ring(&B, &E.ring);
}

static int out_io(uint32_t sig, wh_eng_io *io) { return wh_eng_io_get(&B, 1, sig, io); }

/* Re-grid `n` X elements starting at row r into input `sig`'s slice at element offset 0. */
static int x_into(uint32_t sig, uint32_t r, uint32_t rows)
{
    wh_eng_io in;
    TRY(wh_eng_io_in(&B, sig, &in));
    if (in.bytes != rows * E.D * wh_q_esz(in.dtype)) return WH_ENG_E_GEOMETRY;
    uint64_t t0 = wh_time_now();
    int qrc = wh_requant(x_row(r), WH_DT_INT16, E.xg.scale, 0, in.ptr, in.dtype, in.scale, in.zp,
                         rows * E.D);
    s_t_regrid += (uint32_t)(wh_time_now() - t0);
    if (qrc != WH_Q_OK) return WH_ENG_E_CONTRACT;
    return WH_ENG_OK;
}

/* LayerNorm X rows [r, r+rows) into input `sig`. */
static int ln_into(uint32_t sig, uint32_t r, uint32_t rows, const float *gamma, const float *beta)
{
    wh_eng_io in;
    TRY(wh_eng_io_in(&B, sig, &in));
    if (in.bytes != rows * E.D * wh_q_esz(in.dtype)) return WH_ENG_E_GEOMETRY;
    /* Timed, every call: this is a Helium kernel and the only sound way to rank it is the cycle
     * counter on silicon. */
    uint64_t t0 = wh_time_now();
    int qrc = wh_layernorm_rows(x_row(r), E.xg.scale, gamma, beta, rows, E.D,
                                in.ptr, in.dtype, in.scale, in.zp);
    wh_eng_ln_account(wh_time_now() - t0, rows * E.D);
    if (qrc != WH_Q_OK) return WH_ENG_E_CONTRACT;
    return WH_ENG_OK;
}

/* Output 0 back into X rows [r, r+rows), raw; returns its grid in *g. */
static int x_from_out0(uint32_t r, uint32_t rows, wh_qgrid *g)
{
    wh_eng_io o;
    TRY(out_io(0, &o));
    if (!x_grid_ok(o.dtype, o.zp, o.scale)) return WH_ENG_E_CONTRACT;
    if (o.bytes != rows * E.D * 2u) return WH_ENG_E_GEOMETRY;
    uint64_t t0 = wh_time_now();
    memcpy(x_row(r), o.ptr, o.bytes);
    s_t_xout += (uint32_t)(wh_time_now() - t0);
    *g = grid_of(o.dtype, o.scale, o.zp);
    return WH_ENG_OK;
}

/* Stem */
static int run_stem(void)
{
    /* stem A: mel -> H8 */
    TRY(bind(WH_G_ENC_STEM, 0));
    const int8_t *src = E.mel;
    if (E.mel_regrid) {
        wh_eng_io in;
        TRY(wh_eng_io_get(&B, 0, 0, &in));
        int8_t *m = (int8_t *)E.scratch;
        if (wh_requant(E.mel, WH_DT_INT8, k_mel_scale, WH_MEL_ZERO_POINT,
                       m, in.dtype, in.scale, in.zp, E.F * WH_N_MELS) != WH_Q_OK)
            return WH_ENG_E_CONTRACT;
        src = m;
    }
    for (uint32_t t = 0; t < E.nA; t++) {
        wh_eng_io in, o;
        TRY(wh_eng_io_in(&B, 0, &in));
        uint64_t t0 = wh_time_now();
        int qrc = wh_im2col3_rows(src, E.F, WH_N_MELS, t * E.RA, E.RA, (int8_t)in.zp,
                                  (int8_t *)in.ptr);
        s_t_im2col += (uint32_t)(wh_time_now() - t0);
        if (qrc != WH_Q_OK) return WH_ENG_E_GEOMETRY;
        TRY(wh_eng_run(&B, E.dev, t));
        TRY(out_io(0, &o));
        t0 = wh_time_now();
        qrc = wh_requant(o.ptr, o.dtype, o.scale, o.zp,
                         h8_buf() + (size_t)t * E.RA * E.D, E.h8g.dtype, E.h8g.scale, E.h8g.zp,
                         E.RA * E.D);
        s_t_regrid += (uint32_t)(wh_time_now() - t0);
        if (qrc != WH_Q_OK) return WH_ENG_E_CONTRACT;
    }
    wh_eng_release_ring(&B);

    /* stem B: H8 + pos -> X */
    TRY(bind(WH_G_ENC_STEM, 1));
    wh_qgrid g = E.xg;
    for (uint32_t t = 0; t < E.nB; t++) {
        wh_eng_io in0, in1;
        TRY(wh_eng_io_in(&B, 0, &in0));
        if (in0.dtype != E.h8g.dtype || in0.zp != E.h8g.zp || in0.scale != E.h8g.scale)
            return WH_ENG_E_CONTRACT;      /* both come from the same row; a difference is a bug */
        uint64_t t0 = wh_time_now();
        int qrc = wh_im2col3s2_rows(h8_buf(), E.F, E.D, t * E.RB, E.RB, (int8_t)in0.zp,
                                    (int8_t *)in0.ptr);
        s_t_im2col += (uint32_t)(wh_time_now() - t0);
        if (qrc != WH_Q_OK) return WH_ENG_E_GEOMETRY;
        TRY(wh_eng_io_in(&B, 1, &in1));
        if (in1.bytes != E.RB * E.D * 2u) return WH_ENG_E_GEOMETRY;
        TRY(wh_eng_psram_read(in1.ptr, E.pos + (size_t)t * E.RB * E.D * 2u, in1.bytes));
        TRY(wh_eng_run(&B, E.dev, t));
        TRY(x_from_out0(t * E.RB, E.RB, &g));
    }
    wh_eng_release_ring(&B);
    E.xg = g;
    return WH_ENG_OK;
}

/* One encoder layer */

/* Copy `rows` cells-per-row of `src` (sdt grid) into `dst` rows at column col0, re-gridding. The
 * strided K scatter when tiled; one call when not. */
static int regrid_cols_(const uint8_t *src, const wh_eng_io *s, uint32_t rows, uint32_t scols,
                        uint8_t *dst, const wh_qgrid *d, uint32_t dcols, uint32_t col0,
                        uint32_t cell);

static int regrid_cols(const uint8_t *src, const wh_eng_io *s, uint32_t rows, uint32_t scols,
                       uint8_t *dst, const wh_qgrid *d, uint32_t dcols, uint32_t col0, uint32_t cell)
{
    uint64_t t0 = wh_time_now();
    int rc = regrid_cols_(src, s, rows, scols, dst, d, dcols, col0, cell);
    s_t_regrid += (uint32_t)(wh_time_now() - t0);
    return rc;
}

static int regrid_cols_(const uint8_t *src, const wh_eng_io *s, uint32_t rows, uint32_t scols,
                        uint8_t *dst, const wh_qgrid *d, uint32_t dcols, uint32_t col0,
                        uint32_t cell)
{
    uint32_t se = wh_q_esz(s->dtype), de = wh_q_esz(d->dtype);
    if (col0 == 0 && scols == dcols) {
        return wh_requant(src, s->dtype, s->scale, s->zp, dst, d->dtype, d->scale, d->zp,
                          rows * scols * cell) == WH_Q_OK ? WH_ENG_OK : WH_ENG_E_CONTRACT;
    }
    for (uint32_t i = 0; i < rows; i++) {
        if (wh_requant(src + (size_t)i * scols * cell * se, s->dtype, s->scale, s->zp,
                       dst + ((size_t)i * dcols + col0) * cell * de, d->dtype, d->scale, d->zp,
                       scols * cell) != WH_Q_OK) return WH_ENG_E_CONTRACT;
    }
    return WH_ENG_OK;
}

static int layer_qkvo(uint32_t l, const wh_eng_io *ag)
{
    const float *gq = E.ln[l], *bq = E.ln[l] + E.D;
    TRY(bind(WH_G_ENC_QKVO, (uint16_t)l));
    for (uint32_t t = 0; t < E.nQ; t++) {
        wh_eng_io o0, o1, o2;
        TRY(ln_into(0, t * E.RQ, E.RQ, gq, bq));
        TRY(wh_eng_run(&B, E.dev, t));
        TRY(out_io(0, &o0)); TRY(out_io(1, &o1)); TRY(out_io(2, &o2));
        wh_qgrid g0 = grid_of(ag[0].dtype, ag[0].scale, ag[0].zp);
        wh_qgrid g1 = grid_of(ag[1].dtype, ag[1].scale, ag[1].zp);
        wh_qgrid g2 = grid_of(ag[2].dtype, ag[2].scale, ag[2].zp);
        /* q  [R][d]      -> Q rows [tR, +R)          : one row of R*d cells            */
        TRY(regrid_cols(o0.ptr, &o0, 1, E.RQ, q_buf(), &g0, E.S, t * E.RQ, E.D));
        /* kT [H*dh][R]   -> KT columns [tR, +R)      : d rows, strided                 */
        TRY(regrid_cols(o1.ptr, &o1, E.D, E.RQ, kt_buf(), &g1, E.S, t * E.RQ, 1));
        /* v  [H][R][dh]  -> V rows [tR, +R) per head : H rows of dh-wide cells         */
        TRY(regrid_cols(o2.ptr, &o2, E.H, E.RQ, v_buf(), &g2, E.S, t * E.RQ, E.DH));
    }
    wh_eng_release_ring(&B);
    return WH_ENG_OK;
}

static int layer_attn(uint32_t l)
{
    TRY(bind(WH_G_ENC_ATTN, (uint16_t)l));
    wh_eng_io a0, a1, a2;
    TRY(wh_eng_io_get(&B, 0, 0, &a0));
    TRY(wh_eng_io_get(&B, 0, 1, &a1));
    TRY(wh_eng_io_get(&B, 0, 2, &a2));
    uint32_t qrow = E.BQ * E.D * wh_q_esz(a0.dtype);
    wh_qgrid g = E.xg;
    for (uint32_t b = 0; b < E.nblk; b++) {
        TRY(wh_eng_copy_in(&B, 0, q_buf() + (size_t)b * qrow, qrow));
        TRY(wh_eng_copy_in(&B, 1, kt_buf(), a1.bytes));
        TRY(wh_eng_copy_in(&B, 2, v_buf(), a2.bytes));
        TRY(x_into(3, b * E.BQ, E.BQ));
        TRY(wh_eng_run(&B, E.dev, l * 256u + b));
        TRY(x_from_out0(b * E.BQ, E.BQ, &g));
        if (wh_engine_wants(WH_VS_ENC_ATTN, l * 256u + b)) {
            /* Rows < (b+1)*BQ are on attn.l's output grid, the rest still on the previous one. */
            wh_engine_publish(WH_VS_ENC_ATTN, l * 256u + b, E.X, E.S * E.D * 2u);
            return WH_ENG_OK;
        }
    }
    wh_eng_release_ring(&B);
    E.xg = g;
    return WH_ENG_OK;
}

static int layer_mlp(uint32_t l)
{
    const float *gm = E.ln[l] + 2u * E.D, *bm = E.ln[l] + 3u * E.D;
    TRY(bind(WH_G_ENC_MLP, (uint16_t)l));
    wh_qgrid g = E.xg;
    for (uint32_t t = 0; t < E.nM; t++) {
        TRY(x_into(0, t * E.RM, E.RM));
        TRY(ln_into(1, t * E.RM, E.RM, gm, bm));
        TRY(wh_eng_run(&B, E.dev, t));
        TRY(x_from_out0(t * E.RM, E.RM, &g));
    }
    wh_eng_release_ring(&B);
    E.xg = g;
    return WH_ENG_OK;
}

static int run_layer(wh_stage_ctx *ctx, uint32_t l)
{
    uint64_t t0 = wh_time_now();
    int rc;

    /* The staging grids are enc_attn.l's input grids, so Q/KT/V are re-gridded once per layer on
     * the way out of enc_qkvo and copied raw into every attention block. */
    const wh_graph_desc *ad = wh_model_graph(WH_G_ENC_ATTN, (uint16_t)l);
    wh_eng_io ag[3];
    for (uint32_t s = 0; s < 3; s++) {
        const wh_graph_io *r = ad ? wh_eng_graph_io(ad, 0, s) : 0;
        if (!r) return WH_ENG_E_CONTRACT;
        memset(&ag[s], 0, sizeof ag[s]);
        ag[s].dtype = r->dtype; ag[s].scale = r->scale; ag[s].zp = r->zero_point;
        ag[s].bytes = r->bytes;
    }

    rc = layer_qkvo(l, ag);
    if (rc == WH_ENG_OK && wh_engine_wants(WH_VS_ENC_QKVO, l)) {
        wh_engine_publish(WH_VS_ENC_QKVO, l, E.scratch, E.q_max + E.kt_max + E.v_max);
    }
    if (rc == WH_ENG_OK && !wh_engine_stopped()) rc = layer_attn(l);
    if (rc == WH_ENG_OK && !wh_engine_stopped()) rc = layer_mlp(l);
    ctx->enc_cycles += wh_time_now() - t0;
    if (rc != WH_ENG_OK || wh_engine_stopped()) return rc;

    if (wh_engine_wants(WH_VS_ENC_MLP, l))
        wh_engine_publish(WH_VS_ENC_MLP, l, E.X, E.S * E.D * 2u);
    return WH_ENG_OK;
}

/* Cross-attention K/V, once per window (the M55 applies ln_post, the program starts at its int16
 * output), re-stored as int8 rows with one scale per (position, head). */
static int run_xattn(wh_stage_ctx *ctx)
{
    uint64_t t0 = wh_time_now();
    for (uint32_t l = 0; l < E.Lx; l++) {
        int rc = bind(WH_G_DEC_XATTN_KV, (uint16_t)l);
        if (rc != WH_ENG_OK) { ctx->dec_cycles += wh_time_now() - t0; return rc; }
        const uint32_t S8 = s8();
        int8_t *k8 = (int8_t *)s_out.cross[l], *vt = k8 + E.S * E.D;
        float *ks = (float *)(void *)(vt + S8 * E.D), *vs = ks + E.S * E.H;
        int8_t *rows8 = (int8_t *)E.scratch;      /* one tile of V rows, then transposed into vt */
        if (E.scratch_bytes < E.RX * E.D) { rc = WH_ENG_E_MEM; }
        for (uint32_t t = 0; t < E.nX && rc == WH_ENG_OK; t++) {
            wh_eng_io o0, o1;
            rc = ln_into(0, t * E.RX, E.RX, E.ln_post, E.ln_post + E.D);
            if (rc == WH_ENG_OK) rc = wh_eng_run(&B, E.dev, t);
            if (rc == WH_ENG_OK) rc = out_io(0, &o0);
            if (rc == WH_ENG_OK) rc = out_io(1, &o1);
            if (rc != WH_ENG_OK) break;
            const size_t r0 = (size_t)t * E.RX;
            wh_tk_store8((const int16_t *)(const void *)o0.ptr, o0.scale, E.RX, E.D, E.DH,
                         k8 + r0 * E.D, ks + r0 * E.H);
            wh_tk_store8((const int16_t *)(const void *)o1.ptr, o1.scale, E.RX, E.D, E.DH,
                         rows8, vs + r0 * E.H);
            for (uint32_t r = 0; r < E.RX; r++)
                for (uint32_t c = 0; c < E.D; c++)
                    vt[(size_t)c * S8 + r0 + r] = rows8[(size_t)r * E.D + c];
        }
        if (rc != WH_ENG_OK) { ctx->dec_cycles += wh_time_now() - t0; return rc; }
        wh_eng_release_ring(&B);
        if (wh_engine_wants(WH_VS_DEC_XATTN, l)) {
            ctx->dec_cycles += wh_time_now() - t0;
            wh_engine_publish(WH_VS_DEC_XATTN, l, s_out.cross[l], s_out.cross_bytes);
            return WH_ENG_OK;
        }
    }
    /* Cross K/V is decoder work (dec_xkv is a decoder program), so it lands in R_DEC_CYC -- the
     * buckets are exhaustive and non-overlapping, and R_ENC_CYC is the encoder layers. */
    ctx->dec_cycles += wh_time_now() - t0;
    return WH_ENG_OK;
}

/* The stage */
static int encoder_run(wh_stage_ctx *ctx)
{
    s_out.valid = 0;
    s_out.x = 0;

    /* The MEL verify is served before plan(), and that ordering is the point: the mel window needs
     * nothing from the plan, and a bring-up image with no encoder graphs must still answer
     * a stage-verify request for the mel window. Only the GOLDEN_MEL case is left for later,
     * because there the "device mel" is the host's own mel and verifying it would be a tautology. */
    if (wh_engine_wants(WH_VS_MEL, 0) && !(wh_engine_ctrl() & WH_ENG_C_GOLDEN_MEL)) {
        uint64_t end    = mel_window_end(ctx);
        uint32_t frames = ctx->window_frames;
        if (end < frames) return WH_ENG_E_AUDIO;
        const int8_t *w = ctx->mel_override ? ctx->mel_override : wh_mel_window(end - frames, frames);
        if (!w) return WH_ENG_E_AUDIO;
        wh_engine_publish(WH_VS_MEL, 0, w, frames * WH_N_MELS);
        return WH_ENG_OK;
    }

    int rc = plan(ctx);
    if (rc != WH_ENG_OK) return rc;
    E.used0[0] = E.peak[0] = wh_mem_used(WH_BANK_SRAM0);
    E.used0[1] = E.peak[1] = wh_mem_used(WH_BANK_SRAM1);
    wh_engine_put(E_ENC_MEM_SRAM0_ENTRY, E.used0[0]);
    wh_engine_put(E_ENC_MEM_SRAM1_ENTRY, E.used0[1]);

    wh_engine_put(E_DEV, (uint32_t)E.dev);
    if (wh_engine_ctrl() & WH_ENG_C_U55_OFFLOAD) {
        /* app.c only brings up the device it was told to use. Expect this to fail in the images
         * this kit ships: the cproject builds the Ethos-U driver for the U85 alone, so
         * ethosu_dev_init() rejects the U55's CONFIG.product (wh_engine.h, WH_ENG_U55_PART). The
         * refused CONFIG goes into E_CODEV so the host sees "wrong product", not "dead NPU". */
        wh_npu_id_t codev = (E.dev == WH_NPU_U85) ? WH_NPU_U55 : WH_NPU_U85;
        if (wh_npu_init(codev) != WH_NPU_OK) {
            wh_engine_put(E_CODEV, wh_npu_wrong_product_config());
            return WH_ENG_E_NPU;
        }
        /* It initialised -- which this build cannot do -- and the arena-model schedule has no
         * co-dispatch. Say so rather than run everything on one device under an offload flag. */
        wh_engine_put(E_CODEV, (uint32_t)codev);
        return WH_ENG_E_CONTRACT;
    }
    wh_engine_put(E_CODEV,      0xFFFFFFFFu);
    wh_engine_put(E_ENC_S,      E.S);
    wh_engine_put(E_ENC_LAYERS, E.L);
    wh_engine_put(E_ENC_BLOCKS, E.nblk);
    wh_engine_put(E_ENC_TILES,  E.nM);
    wh_engine_put(E_RING_SLOTS, 0);

    /* Survives the stage: allocated before the mark. */
    rc = alloc_cross();
    if (rc != WH_ENG_OK) return rc;
    note_peak();

    wh_eng_mark_t mk;
    wh_eng_mark(&mk);

    rc = allocate();
    if (rc != WH_ENG_OK) return rc;

    rc = mel_source(ctx);
    if (rc != WH_ENG_OK) return rc;
    if (wh_engine_wants(WH_VS_MEL, 0)) {
        wh_engine_publish(WH_VS_MEL, 0, E.mel, E.F * WH_N_MELS);
        return WH_ENG_OK;
    }

    for (uint32_t l = 0; l < E.L; l++) {
        uint32_t ti = wh_eng_tensor_index(WH_T_ENC_LN_W, (uint16_t)l);
        E.ln[l] = (ti == WH_TENSOR_NONE) ? 0 : (const float *)wh_eng_resident(ti);
        if (!E.ln[l]) return (ti == WH_TENSOR_NONE) ? WH_ENG_E_MISSING : WH_ENG_E_MEM;
    }
    if (E.Lx) {
        uint32_t ti = wh_eng_tensor_index(WH_T_DEC_LN_W, (uint16_t)WH_DEC_LN_PART_POST);
        E.ln_post = (ti == WH_TENSOR_NONE) ? 0 : (const float *)wh_eng_resident(ti);
        if (!E.ln_post) return (ti == WH_TENSOR_NONE) ? WH_ENG_E_MISSING : WH_ENG_E_MEM;
    }
    note_peak();

    uint64_t t0 = wh_time_now();
    rc = run_stem();
    ctx->stem_cycles += wh_time_now() - t0;
    if (rc != WH_ENG_OK) return rc;
    if (wh_engine_wants(WH_VS_STEM, 0)) {
        wh_engine_publish(WH_VS_STEM, 0, E.X, E.S * E.D * 2u);
        return WH_ENG_OK;
    }

    for (uint32_t l = 0; l < E.L; l++) {
        rc = run_layer(ctx, l);
        if (rc != WH_ENG_OK) return rc;
        if (wh_engine_stopped()) return WH_ENG_OK;
    }
    ctx->enc_windows++;

    if (wh_engine_wants(WH_VS_ENC_OUT, 0)) {
        wh_engine_publish(WH_VS_ENC_OUT, 0, E.X, E.S * E.D * 2u);
        return WH_ENG_OK;
    }

    rc = run_xattn(ctx);
    if (rc != WH_ENG_OK || wh_engine_stopped()) return rc;

    s_out.n_layers = E.Lx;
    if (E.Lx) {
        wh_engine_put(E_DEC_XFRAMES,   E.S);
        wh_engine_put(E_DEC_XKV_BYTES, s_out.cross_bytes);
    } else {
        wh_engine_put(E_DEC_XFRAMES,   WH_DEC_XFRAMES_UNKNOWN);
    }

    /* Publish first (above), then release: everything after the mark goes back before the decoder
     * allocates, and the residency entries promoted since the mark go with it. */
    note_peak();
    wh_eng_release(&mk);
    s_out.x = 0;
    s_out.valid = 1;
    return WH_ENG_OK;
}

int wh_stage_encoder(wh_stage_ctx *ctx)
{
    if (!ctx) return WH_ENG_E_ARG;
    uint64_t t0 = wh_time_now();
    s_t_regrid = s_t_xout = s_t_im2col = 0u;
    wh_eng_times(0, 1);
    int rc = wh_engine_init(ctx);
    if (rc == WH_ENG_OK && !wh_engine_stopped()) rc = encoder_run(ctx);
    wh_wring_drain(&E.ring);   /* the decoder, and the next window, need the streamer idle */

    uint32_t t[WH_ENG_T_N];
    wh_eng_times(t, 0);
    wh_engine_put(E_ENC_T_COPY,   t[WH_ENG_T_COPY]);
    wh_engine_put(E_ENC_T_CLEAN,  t[WH_ENG_T_CLEAN]);
    wh_engine_put(E_ENC_T_INVAL,  t[WH_ENG_T_INVAL]);
    wh_engine_put(E_ENC_T_NPU,    t[WH_ENG_T_NPU]);
    wh_engine_put(E_ENC_T_IDLE,   t[WH_ENG_T_IDLE]);
    wh_engine_put(E_ENC_T_REGRID, s_t_regrid);
    wh_engine_put(E_ENC_T_XOUT,   s_t_xout);
    wh_engine_put(E_ENC_T_IM2COL, s_t_im2col);
    wh_engine_put(E_ENC_T_TOTAL,  (uint32_t)(wh_time_now() - t0));

    /* Published on every exit path, including the failing ones. On a failure nothing was released,
     * so the current level is the stage's peak and note_peak() captures it. */
    note_peak();
    wh_engine_put(E_ENC_MEM_SRAM0_HWM, E.peak[0]);
    wh_engine_put(E_ENC_MEM_SRAM1_HWM, E.peak[1]);
    wh_engine_put(E_ENC_DMA_LO,   (uint32_t)(E.ring.bytes_moved & 0xFFFFFFFFu));
    wh_engine_put(E_ENC_DMA_HI,   (uint32_t)(E.ring.bytes_moved >> 32));
    wh_engine_put(E_ENC_STALL_LO, (uint32_t)(E.ring.stall_cycles & 0xFFFFFFFFu));
    wh_engine_put(E_ENC_STALL_HI, (uint32_t)(E.ring.stall_cycles >> 32));
    wh_engine_publish_block(rc);
    return rc;
}
