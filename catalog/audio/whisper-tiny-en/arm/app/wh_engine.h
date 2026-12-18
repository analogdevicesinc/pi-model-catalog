/* wh_engine -- the inference engine: graph binding, NPU dispatch policy, profiling, stage verify.
 *
 * Implemented by arm/app/wh_engine.c and wh_encoder.c; wh_decoder.c consumes this API. It adds
 * nothing to the six frozen headers.
 *
 * What this file is. platform/wh_npu.h dispatches one command stream at one set of region base
 * addresses. It knows nothing about Whisper. app/wh_model.h describes the image but does not run
 * anything. wh_engine is the layer between them: it turns a wh_graph_desc plus a residency decision
 * into a wh_npu_run(), counts what that cost, and gives the host a way to stop the pipeline at any
 * stage and read that stage's output buffer.
 *
 * 1. The dispatch contract: the ExecuTorch arena model, copy-in and copy-out
 *
 * MEASURED from the Vela manifest of every graph in the image: Vela places every input and every output of a graph inside the
 * scratch region at an offset baked into the command stream, and emits exactly two regions --
 * region 0 the weights, region 1 the scratch. There is no region a caller could point at its own
 * activation buffer, so rebasing an IFM or OFM region per tile cannot drive these artifacts at
 * all: every one of them is refused with WH_ENG_E_CONTRACT.
 *
 * So the firmware does what the ExecuTorch runtime does:
 *
 *     for every input i:   write it at  arena + GRAPH_IO[in  i].offset     (wh_eng_io_in)
 *     run
 *     for every output j:  read it from arena + GRAPH_IO[out j].offset     (wh_eng_io_get)
 *
 * Every invocation copies every input, every time. Vela does not keep an input alive across the
 * run -- live_range.py extends only sg.output_tensors to the end of the graph, so an input's bytes
 * are scratch as soon as its last reader has run -- and several graphs place an output on top of
 * an input (enc_stem.0: in0 and out0 both at offset 256,000). Tiling is therefore just "which rows
 * the CPU copies in"; the graph knows nothing about it and the engine needs no support for it.
 *
 * The rules, all checked at bind time, every violation WH_ENG_E_CONTRACT:
 *   - n_regions == 2, arena_region == 1, region_tensor[0] is the weight blob, region_tensor[1] is
 *     WH_TENSOR_NONE. No other region exists; a region that is neither the arena nor a tensor
 *     ("bound") is refused.
 *   - the image carries a WH_T_GRAPH_IO table, and this graph's rows in it are exactly
 *     sig 0..n-1 for inputs and for outputs, each on region 1, each with offset + bytes inside
 *     g->arena_bytes, each a whole number of dtype elements. io_index is the signature index
 *     (the packer writes them that way); nothing here matches by shape or guesses an order.
 *   - no two input slices overlap. (Outputs may overlap inputs; that is normal.) Overlapping inputs
 *     would make one copy-in destroy another, silently.
 *
 * Cache maintenance is two rules and nothing else: wh_eng_run() cleans every input slice handed out
 * by wh_eng_io_in() since the previous run, and invalidates every output slice of the graph after
 * it. SRAM is mapped Normal write-through (wh_cache.h), so the clean is cheap and there is never a
 * dirty line to be evicted over NPU scratch.
 *
 * Weights. Region 0 is bound by wh_eng_bind_ring(): a WH_TIER_STREAM blob comes from the weight
 * ring (DMA from PSRAM into an SRAM slot), anything on-chip is promoted once. Both stages use a
 * one-slot ring, strictly request -> claim -> run -> release. wh_eng_run() re-checks that the slot
 * still holds this graph's blob and is still pinned, so running a bind after its weights were
 * released and replaced is WH_ENG_E_RESIDENCY, not a graph computing on another layer's weights.
 *
 * 2. Where the host reads from
 *
 * The 64-word result block (app/wh_result.h) is full and is frozen. The engine therefore publishes
 * its profile through a second block at a fixed address, in the 1,280 bytes between the end of the
 * token buffer (0x02001300 + 512*4 = 0x02001B00) and the SRAM0 arena origin (0x02002000). That gap
 * is unclaimed by wh_result.h and by the linker script, and nothing in wh_result.h moves.
 *
 * The engine block holds fixed-size scalars and a pointer to the profile area (aggregates plus a
 * per-invocation trace), which is allocated out of the SRAM0 arena because it is kilobytes.
 *
 * The host -> device direction reuses the free words of the boot-control block at 0x02001100.
 * wh_result.h defines B_RESERVED = 4 and the block is 16 words; words 4..15 are unused. The engine
 * takes three of them. The frozen layout is untouched, and R_BOOT_CTRL still publishes B_FLAGS so a
 * result is never ambiguous about which policy produced it.
 */
#ifndef WH_ENGINE_H
#define WH_ENGINE_H

#include <stdint.h>

#include "wh_model.h"
#include "wh_result.h"
#include "wh_stages.h"
#include "wh_quant.h"
#include "../platform/wh_npu.h"
#include "../platform/wh_mem.h"

/* Model shape constants that are not in the image header, with their evidence. */

/* The weight ring. Both stages run a one-slot ring: every graph binds exactly one
 * weight blob, the stages dispatch strictly in sequence, and the image's largest streamed blob
 * (stu_block, 2,203,872 B MEASURED from its manifest) already costs a third of SRAM0 per slot.
 * WH_ENC_WSLOT_MAX is 3 so the ring struct can describe an overlapped schedule;
 * nothing in this firmware asks for more than one. The granule auto-sizes from the image. */
#define WH_ENC_WSLOT_BYTES   (1024u * 1024u)   /* fallback granule if the image streams nothing */
#define WH_ENC_WSLOT_MAX     3u
#define WH_ENC_WSLOT_MIN     1u

/* Signature IOs per graph the bind can hold. stu_block has 6 inputs, enc_attn 4, enc_qkvo 3
 * outputs (MEASURED from the manifests). A graph with more is refused, not truncated. */
#define WH_ENG_MAX_IO        8u

/* Decoder self-attention KV cache depth, in tokens. 128 tokens is more than a 10 s window ever
 * emits. Fixed shape is the requirement: a torch.cat inside the graph is MEASURED at 459,342
 * cycles per token. */
#ifndef WH_DEC_KV_CAP
#define WH_DEC_KV_CAP        128u
#endif

/* Whisper's special token ids. These belong to the tokenizer, not to the image header, so they are
 * compile-time with a -D override and the values actually in force are published in the engine
 * block -- a transcript is never ambiguous about which prompt produced it. */
#ifndef WH_TOK_EOT
#define WH_TOK_EOT           50256u   /* <|endoftext|>, whisper-tiny.en  */
#endif
#ifndef WH_TOK_SOT
#define WH_TOK_SOT           50257u   /* <|startoftranscript|>           */
#endif
#ifndef WH_TOK_NOTS
#define WH_TOK_NOTS          50362u   /* <|notimestamps|>                */
#endif

/* Graph `part` encoding for the four decoder sub-graphs per layer: every student
 * LayerNorm runs on the M55, so each graph is cut at its LN and the layer is
 *     stu_kv.l = 4l+0   stu_sa.l = 4l+1   stu_ca.l = 4l+2   stu_ff.l = 4l+3
 * for WH_G_DEC_BLOCK, WH_T_DEC_BODY_W and WH_T_DEC_BLOCK_CMS alike. wh_model.h documents part as
 * "layer index, or a sub-index within a role", so this is inside the frozen contract. */
#define WH_DEC_PART_KV(l)    ((uint16_t)((uint32_t)(l) * 4u + 0u))
#define WH_DEC_PART_SA(l)    ((uint16_t)((uint32_t)(l) * 4u + 1u))
#define WH_DEC_PART_CA(l)    ((uint16_t)((uint32_t)(l) * 4u + 2u))
#define WH_DEC_PART_FF(l)    ((uint16_t)((uint32_t)(l) * 4u + 3u))
/* A two-graph-per-layer part number does not exist. Any use of this macro fails to compile
 * rather than bind part 2l+1, which under this numbering is some other graph of some other layer. */
#define WH_DEC_PART_BLOCK(l) WH_DEC_PART_BLOCK_was_split_into_SA_CA_FF_see_LUT_FIX_F5

/* WH_T_DEC_LN_W (role 36, wh_model.h) parts: the student's LayerNorm parameters, all fp32 [n][d]
 *     part l                  [6][d]  sa gamma, sa beta, ca gamma, ca beta, ff gamma, ff beta
 *     part WH_DEC_LN_PART_HEAD [2][d]  head_tier0's LN gamma, beta
 *     part WH_DEC_LN_PART_POST [2][d]  whisper's ln_post gamma, beta (the encoder stage uses it) */
#define WH_DEC_LN_PART_HEAD  100u
#define WH_DEC_LN_PART_POST  101u

/* The M55 LayerNorm's signature input, per graph kind.
 *
 * Every graph that starts with a LayerNorm takes that LayerNorm's output as one signature input,
 * and the graphs whose residual add is inside also take the raw x as another. Both are int16 [d],
 * and a WH_T_GRAPH_IO row carries no "this one went through the LayerNorm" bit, so the firmware
 * cannot tell them apart from the image. These values are that bit, in one place:
 *
 *   Must equal the input order of the graphs the image was packed from (the export's
 *   `ln_input_sig`).
 *
 * For the two-input graphs (enc_mlp, stu_sa, stu_ca, stu_ff) the raw x is the other one of {0, 1};
 * the remaining inputs (caches, mask, cross K/V) follow at 2, 3, ... The order is whatever the
 * exporter's io_boundaries() produces: a breadth-first search from each forward() argument, which
 * reaches the raw quantize in one hop and the LayerNorm's in three -- raw first, LayerNorm second.
 * That is MEASURED for enc_mlp (in0 raw @ 2^-12, in1 LN'd). The STU_SA/CA/FF values follow from
 * the same mechanism and are marked PROVISIONAL because they are not read from the export.
 * #ifndef so a build can select either order. */
#ifndef WH_LN_SIG_ENC_QKVO
#define WH_LN_SIG_ENC_QKVO      0u
#endif
#ifndef WH_LN_SIG_ENC_MLP
#define WH_LN_SIG_ENC_MLP       1u
#endif
#ifndef WH_LN_SIG_STU_XATTN_KV
#define WH_LN_SIG_STU_XATTN_KV  0u
#endif
#ifndef WH_LN_SIG_STU_KV
#define WH_LN_SIG_STU_KV        0u
#endif
#ifndef WH_LN_SIG_STU_SA
#define WH_LN_SIG_STU_SA        1u      /* PROVISIONAL */
#endif
#ifndef WH_LN_SIG_STU_CA
#define WH_LN_SIG_STU_CA        1u      /* PROVISIONAL */
#endif
#ifndef WH_LN_SIG_STU_FF
#define WH_LN_SIG_STU_FF        1u      /* PROVISIONAL */
#endif
#ifndef WH_LN_SIG_HEAD_TIER0
#define WH_LN_SIG_HEAD_TIER0    0u
#endif

/* The encoder attention blob's `part`. The packer gives enc_attn's blob the role
 * WH_T_ENC_QKVO_W, the same role as enc_qkvo's blob, so it offsets attention's part by 100
 * to keep (role, part) unique. The firmware never binds weights by (role, part) -- region 0 comes
 * from the descriptor's own tensor index -- so this is for readers of the image only. */
#define WH_ENC_ATTN_W_PART(l) ((uint16_t)(100u + (uint32_t)(l)))

/* The co-device (U55) graph lookup. A Vela command stream is compiled for one NPU: the U85 stream
 * (ID 0x20007001) and the U55 stream (ID 0x10104201) have different opcodes and different register
 * layouts, and there is no run-time translation. So "dispatch to the U55" is not a policy decision
 * the firmware can take on its own -- the image must carry a second command stream, as a second
 * wh_graph_desc with the same id and part | 0x8000.
 *
 * A second command STREAM is necessary and not sufficient. ARM::ethos-u-core-driver 1.26.2 picks
 * its device layer and its register-map header at compile time from one macro (ethosu_interface.h
 * builds the include name from ETHOSU_ARCH; the .pdsc maps "Generic U85" to ethosu_device_u85.c and
 * "Generic U55" to ethosu_device_u55_u65.c), and each device layer refuses the other product in
 * ethosu_dev_init():
 *     ethosu_device_u85.c:94   CONFIG.product != 2 -> return false
 *     ethosu_device_u55_u65.c:105  CONFIG.product != 0 -> return false
 * CONFIG.product is bits [31:28]. This board's MEASURED CONFIG registers are U85 0x20000118
 * (product 2) and U55 0x00003008 (product 0). The whisper-e8 cproject defines ETHOSU85 and
 * pulls "Generic U85".
 *
 * Therefore, in the image this kit ships, WH_ENG_C_U55_OFFLOAD cannot succeed. It fails at
 * wh_npu_init(WH_NPU_U55) with WH_NPU_E_INIT, which the encoder turns into WH_ENG_E_NPU and stops,
 * publishing the refused CONFIG in E_CODEV. That is a build limitation, not a runtime knob.
 * Making it work needs the vendor driver compiled twice into two namespaced objects, one per
 * product. The arena-model encoder also has no co-dispatch schedule (it would need a
 * second arena and a second weight slot); if the co-device ever does initialise, the encoder says
 * so with WH_ENG_E_CONTRACT rather than silently running everything on the U85.
 * A U55-targeted build of the same driver drives the U55 fine, so the silicon is
 * not in question; only this image's driver build is. */
#define WH_ENG_U55_PART(p)   ((uint16_t)((uint32_t)(p) | 0x8000u))

/* The CONFIG word of the last block that failed the product test in wh_npu_init(). Defined in
 * platform/wh_npu.c, declared here so no symbol is added to the frozen wh_npu.h. */
uint32_t wh_npu_wrong_product_config(void);

/* The decoder's tables under WH_T_TOKEN_EMBED. wh_model.h has one embedding role and
 * the decoder needs three blobs; `part` is "a sub-index within a role":
 *   part 0  token table, INT4: [vocab][d/2 bytes] nibbles, low nibble = even element
 *   part 1  decoder positional table, INT16 [text_ctx][d], already on the stu_kv.0 input grid
 *   part 2  token row scales, FP32 [vocab]
 * All three are read by index on the M55 (the gather trap) and none is resident. */
#define WH_T_EMBED_PART_TOKEN 0u
#define WH_T_EMBED_PART_POS   1u
#define WH_T_EMBED_PART_SCALE 2u

/* Int8 self-attention mask values. The distilled decoder does not use them: its mask input is INT16 on its own grid (stu_block sig in3, MEASURED from the
 * manifest); the blocked value must be computed from that grid, and -128 on an int16
 * grid is a mask that does not mask. Do not use these for the student. */
#define WH_DEC_MASK_VALID    ((int8_t)0)
#define WH_DEC_MASK_BLOCKED  ((int8_t)-128)

/* Return codes. Negative, distinct, and published verbatim in R_ERROR. */
#define WH_ENG_OK             0
#define WH_ENG_E_ARG        (-200)
#define WH_ENG_E_MISSING    (-201)   /* a required graph or tensor is not in the image           */
#define WH_ENG_E_CONTRACT   (-202)   /* the descriptor disagrees with the contract above          */
#define WH_ENG_E_MEM        (-203)   /* a buffer did not fit its bank. Never a silent fallback.  */
#define WH_ENG_E_NPU        (-204)   /* wh_npu_run() failed; the STATUS is in the engine block   */
#define WH_ENG_E_STREAM     (-205)   /* the weight-stream DMA aborted or timed out               */
#define WH_ENG_E_RESIDENCY  (-206)   /* a tensor's tier cannot be honoured                       */
#define WH_ENG_E_GEOMETRY   (-207)   /* the image geometry is not what this firmware can drive   */
#define WH_ENG_E_AUDIO      (-208)   /* no contiguous mel window / no golden mel                 */
#define WH_ENG_E_VERIFY     (-209)   /* a verify request names a stage this build cannot produce */
#define WH_ENG_E_TWIN       (-210)   /* an MVE kernel disagreed with its scalar twin              */

/* Host -> device: three free words of the boot-control block at WH_BOOT_CTRL_ADDR.
 * Only read when boot[B_MAGIC] == WH_BOOT_MAGIC, exactly as app.c reads B_FLAGS.
  */
#define WH_ENG_B_CTRL    (B_RESERVED + 0u)   /* word  4: WH_ENG_C_* flags | verify stage << 24  */
#define WH_ENG_B_INDEX   (B_RESERVED + 1u)   /* word  5: which layer / block / token to verify  */
#define WH_ENG_B_TRACE   (B_RESERVED + 2u)   /* word  6: per-invocation trace records; 0 = dflt */

#define WH_ENG_C_STAGE_MASK   0xFF000000u
#define WH_ENG_C_STAGE_SHIFT  24
#define WH_ENG_C_U55_OFFLOAD  (1u << 0)  /* ask for the U55 co-device; cannot succeed, see above   */
#define WH_ENG_C_NO_TRACE     (1u << 1)  /* aggregates only; no per-invocation records           */
#define WH_ENG_C_GOLDEN_MEL   (1u << 2)  /* encoder input is WH_T_GOLDEN_MEL, not the mel ring   */
#define WH_ENG_C_NO_STREAM    (1u << 3)  /* weights read in place from PSRAM (an A/B; needs EXT) */
#define WH_ENG_C_SCALAR_TWIN  (1u << 4)  /* run the scalar argmax twin on every token, not one   */
#define WH_ENG_C_STOP_RULES   (1u << 5)  /* decoder: the D3 stop rules. OFF BY DEFAULT. */

/* Verify stage ids. Requesting one runs the pipeline up to that point, publishes the buffer, and
 * Stops -- always. A verify that let the pipeline continue would publish an address whose contents
 * are overwritten by the time the host reads them, which is worse than not publishing at all. */
#define WH_VS_NONE        0u
#define WH_VS_MEL         1u   /* index: first frame. The mel window the encoder will consume.   */
#define WH_VS_STEM        2u   /* index: ignored.     X after the conv stem, [S][d] int16        */
#define WH_VS_ENC_QKVO    3u   /* index: layer.       Q|KT|V staging on enc_attn(l)'s in grids   */
#define WH_VS_ENC_ATTN    4u   /* index: layer*256 + block. X after that query block             */
#define WH_VS_ENC_MLP     5u   /* index: layer.       X after the MLP, [S][d] int16              */
#define WH_VS_ENC_OUT     6u   /* index: ignored.     the encoder residual X, before cross K/V   */
#define WH_VS_DEC_XATTN   7u   /* index: layer.       cross[layer]: K, V int8 rows, their scales */
#define WH_VS_DEC_BLOCK   8u   /* index: token*16 + layer. x after that decoder block            */
#define WH_VS_DEC_LOGITS  9u   /* index: token.       the head OFM for that token                */
#define WH_VS_TOKENS     10u   /* index: ignored.     the emitted ids, also at WH_TOKENS_ADDR    */
#define WH_VS_MAX        10u

/* Device -> host: the engine block, at a fixed address in the gap wh_result.h leaves. */
#define WH_ENG_BLOCK_OFF    0x1B00u
#define WH_ENG_BLOCK_ADDR   (WH_HOST_BASE + WH_ENG_BLOCK_OFF)
/* 128 words = 512 B of the 1,280 B gap between the token buffer and the SRAM0 arena origin. The
 * gap allows up to 320 words; the static asserts in wh_engine.c check both
 * ends, and python/whisper_base_e8/link.py's ENG_WORDS mirrors this. */
#define WH_ENG_BLOCK_WORDS  128u
#define WH_ENG_MAGIC        0x384E4745u      /* 'GE8N' little-endian                            */
#define WH_ENG_SCHEMA       1u

enum {
    E_MAGIC        = 0,   /* WH_ENG_MAGIC, written LAST, exactly as R_STATUS is                 */
    E_SCHEMA       = 1,
    E_CTRL         = 2,   /* the WH_ENG_C_* word actually in force (0 = compile defaults)       */
    E_DEV          = 3,   /* wh_npu_id_t the pipeline ran on                                    */
    E_CODEV        = 4,   /* co-device for the offload, or 0xFFFFFFFF if none                   */
    E_RC           = 5,   /* the last WH_ENG_E_* the engine produced                            */

    E_PROF_ADDR    = 6,   /* SRAM address of the profile area (aggregates then trace)           */
    E_PROF_AGGS    = 7,   /* number of wh_eng_agg entries                                       */
    E_PROF_TRACE   = 8,   /* byte offset of the trace records within the profile area           */
    E_PROF_CAP     = 9,   /* trace capacity in records                                          */
    E_PROF_USED    = 10,  /* records written; capped at capacity                                */
    E_PROF_SEEN    = 11,  /* invocations that HAPPENED. > used means the trace was truncated.   */

    /* Dispatch overhead: (M55 wall cycles across wh_npu_run) - (NPU PMU cycles). The MEASURED
     * hardware floor is 1,610 NPU cycles (U85) / 1,465 (U55) and is not included here -- this is
     * the software on top of it. The budget for the total is 150 us. */
    E_OVH_MIN      = 12,
    E_OVH_MAX      = 13,
    E_OVH_SUM_LO   = 14,
    E_OVH_SUM_HI   = 15,
    E_OVH_N        = 16,

    E_VS_STAGE     = 17,  /* echo of the requested stage                                        */
    E_VS_INDEX     = 18,  /* echo of the requested index                                        */
    E_VS_ADDR      = 19,  /* address of the published buffer                                    */
    E_VS_BYTES     = 20,
    E_VS_CRC       = 21,  /* wh_crc32 over it == zlib.crc32                                     */
    E_VS_RC        = 22,  /* 0 if the stage was reached and published                           */

    E_ENC_S        = 23,  /* encoder positions after the stride-2 stem                          */
    E_ENC_LAYERS   = 24,
    E_ENC_BLOCKS   = 25,  /* attention query blocks per layer                                   */
    E_ENC_TILES    = 26,  /* MLP row tiles per layer                                            */
    E_RING_SLOTS   = 27,  /* weight-ring slots (1 in the arena model)                           */
    E_RING_BYTES   = 28,
    E_ENC_DMA_LO   = 29,  /* bytes streamed for encoder weights                                 */
    E_ENC_DMA_HI   = 30,
    E_ENC_STALL_LO = 31,  /* cycles compute actually waited on the weight stream               */
    E_ENC_STALL_HI = 32,

    E_DEC_TOKENS   = 33,
    E_DEC_XFRAMES  = 34,  /* pooled cross-attention positions, DERIVED from GRAPH_IO            */
    E_DEC_KVCAP    = 35,
    E_DEC_VOCAB    = 36,  /* head OFM elements actually scanned by the argmax                   */
    E_DEC_EOT      = 37,  /* the WH_TOK_EOT in force                                            */
    E_DEC_SOT      = 38,
    E_ARGMAX_CASES = 39,  /* MVE-vs-scalar-twin comparisons run                                 */
    E_ARGMAX_BAD   = 40,  /* comparisons that disagreed; reads 0 on a clean run.                */

    E_NPU_FAULTS   = 41,
    E_NPU_STATUS   = 42,  /* the last non-clean STATUS seen, 0 if none                          */
    E_LAST_GID     = 43,  /* graph id and part of the last invocation -- names the failing one  */
    E_LAST_PART    = 44,
    E_LAST_TILE    = 45,  /* the caller's tag: tile / block / token index                       */

    /* The byte count is always exact; E_DEC_XFRAMES carries WH_DEC_XFRAMES_UNKNOWN
     * when the frame count is not derivable rather than a plausible wrong integer. */
    E_DEC_XKV_BYTES = 46,  /* cross K/V bytes per decoder layer (wh_enc_out.cross_bytes)        */

    /* The encoder stage's SRAM footprint, in bank-absolute bytes (what
     * wh_mem_used() returns, i.e. including everything allocated before the stage). HWM is the
     * peak the stage reached; it is not wh_mem_hwm(), which is boot-to-now and also counts the
     * transient 1 MiB staging landing buffer app.c releases before the pipeline starts. */
    E_ENC_MEM_SRAM0_HWM   = 47,
    E_ENC_MEM_SRAM1_HWM   = 48,

    /* The decoder's two-stage head with the M55 tail. */
    E_DEC_HEAD_STEPS      = 49,  /* head evaluations, prompt steps included                     */
    E_DEC_TAIL_READS      = 50,  /* cluster slabs the M55 tail read, total                      */
    E_DEC_EXIT0           = 51,  /* steps that exited with zero slab reads                      */
    E_DEC_TAIL_MAX        = 52,  /* most slabs read in one step                                 */

    /* wh_mem_used() per bank on entry to the encoder stage, i.e. what boot, the front end and the
     * engine profile had already taken. HWM - entry is the stage's own peak. */
    E_ENC_MEM_SRAM0_ENTRY = 53,
    E_ENC_MEM_SRAM1_ENTRY = 54,

    /* PSRAM traffic, both stages, since boot, written by the engine on
     * every wh_engine_publish_block() so no stage can forget them. The decoder's streaming cost is
     * E_WRING_* minus E_ENC_DMA / E_ENC_STALL. E_PSRAM_RD_* counts every other PSRAM read the engine
     * makes (promotions, the positional rows, the decoder's token rows and tail slabs through
     * wh_eng_psram_read), DMA or memcpy alike, 32-bit saturating. */
    E_WRING_BYTES_LO      = 55,  /* weight-ring bytes fetched                                    */
    E_WRING_BYTES_HI      = 56,
    E_WRING_STALL_LO      = 57,  /* cycles a ring claim waited, plus synchronous-copy fetches     */
    E_WRING_STALL_HI      = 58,
    E_WRING_FETCHES       = 59,  /* ring fetches issued                                           */
    E_PSRAM_RD_BYTES      = 60,
    E_PSRAM_RD_CYC        = 61,

    /* Why the decode loop stopped (the D3 rules), and the step bound it ran under, so a
     * short transcript is never ambiguous about whether the model ended it or a rule did. */
    E_DEC_STOP_REASON     = 62,  /* WH_DEC_STOP_*; WH_DEC_STOP_UNSET if the loop did not finish  */
    E_DEC_STEP_CAP        = 63,  /* the step bound actually in force, prompt steps included      */

    /* What the M55 LayerNorm costs on silicon. Cycles are wh_time_now() (DWT) around the kernel call.
     * cycles/element = (E_M55_LN_CYC / E_M55_LN_ELEMS); MEASURED-QEMU instruction counts for the
     * same kernel are 53.10 scalar and 15.25 Helium per element. */
    E_M55_LN_CYC_LO       = 64,
    E_M55_LN_CYC_HI       = 65,
    E_M55_LN_CALLS        = 66,
    E_M55_LN_ELEMS        = 67,

    /* Where one encoder stage's time goes, in DWT cycles, for the Cortex-M55 work no other
     * counter covers. Per stage, zeroed as the encoder starts and published as it ends, so a live
     * run reads them per window. */
    E_ENC_T_COPY          = 68,  /* copies into graph inputs (wh_eng_copy_in)                    */
    E_ENC_T_CLEAN         = 69,  /* D-cache clean of the inputs before each dispatch            */
    E_ENC_T_INVAL         = 70,  /* D-cache invalidate of the outputs after each dispatch       */
    E_ENC_T_NPU           = 71,  /* inside wh_npu_run(): the core waiting on the NPU            */
    E_ENC_T_IDLE          = 72,  /* the idle hook (live mode's mel pump)                        */
    E_ENC_T_REGRID        = 73,  /* wh_requant: Q/KT/V out of qkvo, X rows into a graph, stem   */
    E_ENC_T_XOUT          = 74,  /* x_from_out0: a graph's output back into X                   */
    E_ENC_T_IM2COL        = 75,  /* the stem's two im2col lowerings                             */
    E_ENC_T_TOTAL         = 76,  /* the whole stage on the same clock, cross K/V included       */

    /* Where the decoder's time goes, in DWT cycles, per window (wh_decoder_tiny.c). */
    E_DEC_T_ATTN          = 77,  /* both attentions on the M55                                  */
    E_DEC_T_NPU           = 78,  /* inside wh_eng_run() for every decoder program               */
    E_DEC_T_HEAD_M55      = 79,  /* LayerNorm, rotation, top K and the exact rescoring          */
    E_WORDS               = 80
};

/* E_DEC_STOP_REASON. The two rule values only occur with WH_ENG_C_STOP_RULES set. */
#define WH_DEC_STOP_EOT     0u          /* the model emitted WH_TOK_EOT                          */
#define WH_DEC_STOP_CAP     1u          /* the step bound ran out (E_DEC_STEP_CAP)               */

/* The longest repeating run the D3 rule looks for. python/whisper_base_e8/model.py's
 * REPEAT_MAX_K spells the same number; change both together. */
#define WH_DEC_REPEAT_MAX_K 8u
#define WH_DEC_STOP_REPEAT  2u          /* the repetition rule fired (period 1..8)               */
#define WH_DEC_STOP_UNSET   0xFFFFFFFFu /* the loop never finished (a verify stop, or a failure) */

/* Published in E_DEC_XFRAMES when the pooled position count is not derivable. */
#define WH_DEC_XFRAMES_UNKNOWN 0xFFFFFFFFu

/* One NPU invocation. 16 bytes so a 1,024-record trace is 16 KiB. */
typedef struct {
    uint16_t graph_id;     /* wh_graph_id_t                                                     */
    uint16_t part;
    uint16_t tile;         /* the caller's tag (tile / block / token), truncated to 16 bits     */
    uint8_t  dev;          /* wh_npu_id_t                                                       */
    uint8_t  status_lo;    /* low 8 STATUS bits: bit2 BUS, bit4 CMDPE, bit5 CMDEND              */
    uint32_t npu_cycles;   /* PMU CCNT, saturating                                              */
    uint32_t mac_active;   /* PMU event 1. MAC/cyc = mac_active / npu_cycles.                   */
} wh_eng_rec;

/* Per graph id. 32 bytes. */
typedef struct {
    uint32_t invocations;
    uint32_t npu_cyc_lo, npu_cyc_hi;
    uint32_t mac_lo, mac_hi;
    uint32_t wall_lo, wall_hi;
    uint32_t faults;
} wh_eng_agg;

#define WH_ENG_AGG_SLOTS      16u    /* indexed by graph id; WH_G_PROBE folds into slot 15       */
#define WH_ENG_TRACE_DEFAULT 1024u

/* The PSRAM weight ring -- shared machinery, one instance per stage.
 *
 * One transfer is in flight at a time (wh_stream.h), so the ring is a FIFO of queued fetches plus
 * a pin per slot. The arena-model stages use one slot; see WH_ENC_WSLOT_*.
  */
typedef struct {
    uint8_t       *slot[WH_ENC_WSLOT_MAX];
    const uint8_t *src[WH_ENC_WSLOT_MAX];
    uint32_t       hold[WH_ENC_WSLOT_MAX];   /* tensor index, or WH_TENSOR_NONE for an empty slot */
    uint32_t       bytes[WH_ENC_WSLOT_MAX];
    uint8_t        state[WH_ENC_WSLOT_MAX];  /* WH_WRING_*                                       */
    uint8_t        pinned[WH_ENC_WSLOT_MAX];
    uint8_t        fifo[WH_ENC_WSLOT_MAX];   /* queued slot ids, in issue order                   */
    uint8_t        n_fifo;
    int8_t         inflight;                 /* slot id whose DMA is running, or -1               */
    uint8_t        nslots;
    uint8_t        _pad;
    uint32_t       granule;
    uint64_t       stall_cycles;             /* cycles a claim actually waited                    */
    uint64_t       bytes_moved;
    uint32_t       fetches;
    int32_t        rc;                       /* the first failure, sticky                         */
} wh_wring;

#define WH_WRING_EMPTY   0u
#define WH_WRING_QUEUED  1u
#define WH_WRING_INFLIGHT 2u
#define WH_WRING_READY   3u

/* `granule` must be >= the largest tensor the ring will carry, rounded up to WH_DMA_ALIGN. Pass 0
 * to have the ring size itself from the largest WH_TIER_STREAM tensor in the image. Slots are
 * WH_DMA_ALIGN-aligned. `bank` must be WH_BANK_SRAM0 (slots are DMA destinations) or the call
 * is WH_ENG_E_RESIDENCY. With nslots == 1 a failed allocation is WH_ENG_E_MEM. */
int   wh_wring_init(wh_wring *r, wh_bank_t bank, uint32_t nslots, uint32_t granule);
/* Pin a slot for `tensor_index` and queue its fetch. 0 if queued or already resident,
 * WH_ENG_E_MEM if no slot is free, WH_ENG_E_* on a bad tensor. Never blocks. */
int   wh_wring_request(wh_wring *r, uint32_t tensor_index);
/* Start the next queued fetch if the bus is idle, and retire a finished one. Never blocks. */
void  wh_wring_pump(wh_wring *r);
/* Block until `tensor_index` is resident and return its address. NULL on failure. */
void *wh_wring_claim(wh_wring *r, uint32_t tensor_index);
/* Resident address, or NULL if it is not ready. Never blocks. */
void *wh_wring_addr(wh_wring *r, uint32_t tensor_index);
/* Unpin. The slot becomes reusable; its contents stay valid until something else claims it. */
void  wh_wring_release(wh_wring *r, uint32_t tensor_index);
/* Leave the streamer idle before the ring goes away: forget fetches still queued and wait out the
 * one in flight (bounded by wh_stream_wait's own deadline). A no-op on a ring never initialised.
 * Every stage that owns a ring calls it on every exit path; wh_engine.c says why. */
void  wh_wring_drain(wh_wring *r);

/* A bound graph. Built once per (graph, arena) and re-run per tile / block / token. */

/* One signature input or output of a bound graph, resolved from WH_T_GRAPH_IO at bind time.
 * `ptr` = arena + offset. `bytes` is the whole slice; elements = bytes / wh_q_esz(dtype). */
typedef struct {
    uint8_t *ptr;
    uint32_t offset, bytes;
    uint8_t  dtype;
    float    scale;
    int32_t  zp;
} wh_eng_io;

typedef struct {
    const wh_graph_desc *g;
    wh_npu_model_t       model;
    wh_npu_region_t      regions[WH_NPU_MAX_REGIONS];
    uint32_t             n_regions;

    uint8_t             *arena;
    uint32_t             arena_bytes;

    /* Region 0's weight blob, and the ring it was claimed from (NULL when it is resident). Kept so
     * wh_eng_run() can prove the slot still holds it. */
    uint32_t             w_tensor;
    wh_wring            *w_ring;

    wh_eng_io            in[WH_ENG_MAX_IO];
    wh_eng_io            out[WH_ENG_MAX_IO];
    uint8_t              n_in, n_out;
    uint16_t             _pad;

    /* Bit s set = input sig s was handed out by wh_eng_io_in() since the last run, so the next run
     * cleans it. Cleared by every run. */
    uint32_t             in_dirty;
} wh_eng_bind;

/* Bind a graph. `arena` may be NULL to have the engine allocate g->arena_bytes (64-aligned) from
 * whichever SRAM bank has more room; pass an already allocated arena of >= g->arena_bytes to share
 * one between graphs, which is what both stages do. Promotes the command stream (always on-chip)
 * and any non-streamed weight blob; leaves a WH_TIER_STREAM blob for wh_eng_bind_ring(). Resolves
 * every GRAPH_IO row of the graph. Enforces every rule in section 1. */
int  wh_eng_bind_graph(wh_eng_bind *b, uint16_t graph_id, uint16_t part,
                       uint8_t *arena, uint32_t arena_bytes);

/* Resolve signature IO (is_output, sig_index) of a bound graph: io->ptr = arena + offset.
 * WH_ENG_E_CONTRACT if the row does not exist. Never guesses. On failure *io is zeroed, so a
 * caller that ignores the code dereferences NULL instead of computing on the wrong bytes. */
int  wh_eng_io_get(wh_eng_bind *b, int is_output, uint32_t sig_index, wh_eng_io *io);
/* Same, for an input, and also marks the slice CPU-written so the next run cleans it. Use it for
 * every input, every invocation: Vela does not keep inputs alive across a run. */
int  wh_eng_io_in (wh_eng_bind *b, uint32_t sig_index, wh_eng_io *io);

/* Conveniences over the two above. `bytes` must equal the slice size exactly (a short copy would
 * leave last invocation's bytes in the tail). copy_in takes the DMA path when `src` is in PSRAM
 * and the transfer is legal for it (wh_mem.h 3), and memcpy otherwise. */
int  wh_eng_copy_in (wh_eng_bind *b, uint32_t sig_index, const void *src, uint32_t bytes);
int  wh_eng_copy_out(wh_eng_bind *b, uint32_t sig_index, void *dst, uint32_t bytes);

/* The quantisation grid of a signature IO, without binding the graph (no allocation, no promotion)
 * -- for sizing buffers before a stage's memory mark. NULL if the row does not exist or the image
 * has no GRAPH_IO table. The pointer is into the engine's on-chip copy of the table. */
const wh_graph_io *wh_eng_graph_io(const wh_graph_desc *g, int is_output, uint32_t sig_index);

/* Bind region 0's WH_TIER_STREAM weight blob to its ring slot, claiming it (blocking) if it is
 * not already there. Returns WH_ENG_OK, or WH_ENG_E_RESIDENCY naming the tensor that could not be
 * made resident. `r` may be NULL when the blob is not streamed (the SRAM-resident stu_kv /
 * head_tier0), which is a correct configuration; a NULL ring meeting a streamed blob is
 * WH_ENG_E_RESIDENCY. */
int   wh_eng_bind_ring(wh_eng_bind *b, wh_wring *r);
/* Release what wh_eng_bind_ring() claimed. After this the bind must not run until it is bound to
 * the ring again; wh_eng_run() enforces that. Safe to call on a bind with a resident blob. */
void  wh_eng_release_ring(wh_eng_bind *b);

/* Point CONST region `region_index` at tensor `tensor_index`, resolving residency by the tensor's
 * tier (STREAM from the ring, PSRAM in place on the EXT port if the graph opted in, anything
 * on-chip promoted and cached). For experiments; the stages bind region 0 through the
 * descriptor's own tensor index with wh_eng_bind_ring(). */
int   wh_eng_bind_tensor(wh_eng_bind *b, uint32_t region_index, uint32_t tensor_index, wh_wring *r);

/* Promote a tensor into SRAM and return its address, or NULL. Command streams, resident weights
 * and CPU-read tables (LN parameters, the golden log-mel) all come through here. Placement: a
 * WH_TIER_SRAM1 tensor goes to SRAM1 by CPU copy, WH_TIER_DTCM to DTCM, and everything else --
 * including plain WH_TIER_SRAM -- to SRAM0. The invariant is not the bank, it is that no DMA
 * ever lands in SRAM1; psram_copy() takes the DMA path only for an SRAM0 destination. */
void *wh_eng_resident(uint32_t tensor_index);

/* PSRAM (or any) -> on-chip copy. DMA when the streamer is up and the transfer is legal for it
 * (src 8-aligned, dst in SRAM0 and 64-aligned, bytes a multiple of 8 so nothing past `bytes` is
 * written), memcpy + clean otherwise -- so a destination in SRAM1 is always a CPU copy.
 * Counted into E_PSRAM_RD_*. Returns WH_ENG_OK or WH_ENG_E_STREAM. */
int   wh_eng_psram_read(void *dst, const void *src, uint32_t bytes);

/* An arena for wh_eng_bind_graph(): `bytes` from SRAM0 -- always, whatever `bank` says, because
 * input slices are PSRAM copy destinations -- WH_DMA_ALIGN-aligned, clean-invalidated once.
 * NULL on failure (counted). `bank` is accepted and ignored. */
uint8_t *wh_eng_arena_alloc(wh_bank_t bank, uint32_t bytes);

/* For CPU-computed buffers only -- anything the DMA or a PSRAM copy writes must come from SRAM0
 * (wh_eng_arena_alloc, the ring, promotions).
 * Aligned allocation from SRAM0/SRAM1 that prefers `bank` and moves to the other bank only when
 * `bank` visibly lacks the room -- decided from wh_mem_free(), not by letting an allocation fail
 * and retrying, because every failed attempt increments R_MEM_FAIL, which must read 0 on a run
 * that in fact fitted. `align` is a power of two >= WH_MEM_ALIGN. NULL (and a counted failure)
 * only when neither bank can take it. */
void *wh_eng_alloc(wh_bank_t bank, uint32_t bytes, uint32_t align);

/* Stage memory marks. wh_mem_release() alone is not enough: the engine's residency table
 * remembers every tensor it promoted, and an entry promoted under a mark would dangle after the
 * release and alias whatever is allocated there next. wh_eng_release() rewinds SRAM0, SRAM1 and
 * DTCM to the mark and drops the residency entries (and the cleaned-arena memo) taken since. */
typedef struct {
    uint32_t used[3];   /* wh_mem_mark() of SRAM0, SRAM1, DTCM */
    uint32_t res_n;
} wh_eng_mark_t;
void  wh_eng_mark(wh_eng_mark_t *m);
void  wh_eng_release(const wh_eng_mark_t *m);

/* Account one wh_layernorm_rows() call: `cycles` from wh_time_now() around it, `elems` = rows*d.
 * Published in E_M55_LN_*. Two DWT reads per call, ~45 calls per encoder window, so it is free at
 * the scale it measures. */
void  wh_eng_ln_account(uint64_t cycles, uint32_t elems);

/* The engine's share of E_ENC_T_*: cycles spent in wh_eng_copy_in, in the cache maintenance
 * around each dispatch, inside wh_npu_run() and in the idle hook, since the last call that passed
 * reset. Indexed by WH_ENG_T_*. */
enum { WH_ENG_T_COPY = 0, WH_ENG_T_CLEAN, WH_ENG_T_INVAL, WH_ENG_T_NPU, WH_ENG_T_IDLE, WH_ENG_T_N };
void  wh_eng_times(uint32_t out[WH_ENG_T_N], int reset);

/* Write one word of the engine block. The stages publish their own geometry (E_ENC_*, E_DEC_*)
 * and the engine owns the block's magic and layout. */
void  wh_engine_put(uint32_t index, uint32_t value);

/* Tensor index of (role, part), or WH_TENSOR_NONE. */
uint32_t wh_eng_tensor_index(uint16_t role, uint16_t part);

/* API */

/* Read the boot-control words, allocate the profile area, copy the GRAPH_IO table on-chip, zero
 * the engine block. Idempotent; both stages call it, whichever runs first wins. Call it before
 * taking a stage mark: everything it allocates is meant to outlive the stage. */
int  wh_engine_init(wh_stage_ctx *ctx);

/* The control word actually in force, and the verify request. */
uint32_t wh_engine_ctrl(void);
uint32_t wh_engine_verify_stage(void);
uint32_t wh_engine_verify_index(void);

/* Non-zero once a verify request has been served. Every stage checks it and returns immediately:
 * a verify always halts the pipeline, because the published address only means anything while the
 * buffer still holds what was published. */
int  wh_engine_stopped(void);

/* Publish `bytes` at `addr` as the output of (stage, index) and set the stop flag. Computes
 * wh_crc32 over the buffer so the host can check it in one word before dumping megabytes. */
int  wh_engine_publish(uint32_t stage, uint32_t index, const void *addr, uint32_t bytes);

/* True if (stage, index) is what the host asked for. Call it at the point the buffer is valid. */
int  wh_engine_wants(uint32_t stage, uint32_t index);

/* Run a bound graph on `dev`, blocking: check the regions (and that a streamed blob is still in
 * its pinned slot), clean the input slices handed out since the last run, dispatch, record the
 * invocation, invalidate every output slice. `tag` is only for the trace (tile / block / token).
 * Returns WH_ENG_OK, WH_ENG_E_NPU, or the region check's WH_ENG_E_*. */
int  wh_eng_run(wh_eng_bind *b, wh_npu_id_t dev, uint32_t tag);

/* Asynchronous pair. Same accounting; do not touch the bind between begin and join. */
int  wh_eng_begin(wh_eng_bind *b, wh_npu_id_t dev, uint32_t tag);
int  wh_eng_join(wh_eng_bind *b, wh_npu_id_t dev, uint32_t tag);

/* Copy the accumulated counters into the engine block and set E_MAGIC. Called by both stages on
 * every exit path, including the failing ones -- a profile is most useful exactly when the run
 * did not finish. */
void wh_engine_publish_block(int rc);

/* The M55 half. argmax over int8 or int16 logits, Helium where it exists, with a scalar twin
 * that is not optional. */
uint32_t wh_argmax_i8 (const int8_t  *p, uint32_t n);
uint32_t wh_argmax_i16(const int16_t *p, uint32_t n);
uint32_t wh_argmax_i8_scalar (const int8_t  *p, uint32_t n);
uint32_t wh_argmax_i16_scalar(const int16_t *p, uint32_t n);

/* argmax with the twin comparison folded in. `dtype` is the output's dtype -- read it. Runs the
 * scalar twin on the first call always and on every call when `always_twin`; a disagreement is
 * WH_ENG_E_TWIN. Counts land in E_ARGMAX_CASES / E_ARGMAX_BAD. */
int wh_eng_argmax_checked(const void *logits, uint32_t n, uint8_t dtype,
                          int always_twin, uint32_t *out);

/* The two hooks app.c calls. */

/* Classify a stage return code into the WH_FAIL_* status app.c publishes. WH_STAGE_UNIMPL
 * maps to WH_FAIL_UNIMPL. */
uint32_t wh_engine_stage_status(int rc);

/* Non-zero when this run feeds the encoder WH_T_GOLDEN_MEL and so does not need the front end. */
int wh_engine_frontend_bypassed(void);

/* Read one word back out of the engine block. The live loop needs E_DEC_STOP_REASON per window
 * (wh_live.h LR_STOP) and the decoder publishes it through wh_engine_put(); reading the block is
 * what keeps the two from being two copies of the same fact. Out-of-range reads 0. */
uint32_t wh_engine_get(uint32_t index);

/* LIVE mode (WH_BOOT_LIVE). The scheduler lives in app/wh_live.c; app/wh_stages.c carries weak
 * stubs for both entry points so an image built without wh_live.c still links, exactly as it does
 * for the three pipeline stages.
 *
 * The codes are their own range, and that is not decoration. WH_PDM_E_* (-1..-6) and WH_AUDIO_E_*
 * (-1..-6) already collide with each other, so a live failure that returned either verbatim would
 * publish an R_ERROR that names two unrelated findings. -220.. is clear of WH_AUDIO_E_* (-1..-6),
 * WH_STAGE_UNIMPL (-100), pre_post.c's -110/-111 and WH_ENG_E_* (-200..-210).
  */
#define WH_LIVE_E_UNIMPL   (-220)  /* the weak stub in wh_stages.c is still in force             */
#define WH_LIVE_E_PDM      (-221)  /* capture stopped producing samples mid-run. The PDM driver
                                    * has no code for this; it is the live loop's own watchdog.  */
#define WH_LIVE_E_MEM      (-222)  /* the record ring did not fit SRAM0                          */
#define WH_LIVE_E_DRIFT    (-223)  /* an arena did not return to its per-window baseline. A leak
                                    * that a run of hours would turn into WH_ENG_E_MEM hours
                                    * later, named at the window where it started instead.      */
#define WH_LIVE_E_OVERRUN  (-224)  /* the PCM ring dropped captured audio (L_PCM_OVER). Recorded
                                    * and published; not fatal, because a transcript with one
                                    * marked hole beats a run that stops at the first one.      */
#define WH_LIVE_E_GEOMETRY (-225)  /* the window does not fit the live mel ring's mirror         */
#define WH_LIVE_E_VERIFY   (-226)  /* a stage-verify request reached a live run.  A verify halts
                                    * the pipeline after one buffer, which is not a mode that
                                    * has a second window, so it is refused rather than served
                                    * once and then silently ignored forever.                   */

/* A wh_pdm.h return code, carried through to R_ERROR instead of collapsed into one number.
 * wh_pdm.h 1 is explicit that WH_PDM_E_NOCLOCK, WH_PDM_E_DEAD and WH_PDM_E_PINS have three
 * different causes, so each keeps its own code rather than one "PDM failed". WH_PDM_E_* is -1..-6, so this occupies -231..-236 and nothing else does.
 *   -231 E_ARG   -232 E_STATE  -233 E_PINS  -234 E_NOCLOCK  -235 E_DEAD  -236 E_MASKED           */
#define WH_LIVE_E_PDM_BASE (-230)
#define WH_LIVE_E_PDM_RC(rc) (WH_LIVE_E_PDM_BASE + (rc))

/* Bring up capture for a live run: the sliding mel ring geometry (wh_mel.h 4) and the PDM front
 * end, in place of the replay path's wh_audio_init(). Called by app.c in WH_PHASE_MEL.
 * Returns WH_AUDIO_OK, or a negative WH_LIVE_E_* / WH_AUDIO_E_*. */
int wh_live_capture_init(void);

/* The live scheduler: pump, window, gate, encode, decode, publish, repeat until the host sets
 * WH_LIVE_C_STOP. Returns WH_STAGE_OK when it stopped on request, or a negative code; either way
 * app.c goes on to publish the result block. */
int wh_live_run(wh_stage_ctx *ctx);

/* The idle hook.
 *
 * NULL for every one-shot run, and then the dispatch path does no extra work. Live mode sets it to the mel pump so that capture keeps draining the PCM ring while the
 * NPU is busy: a 10 s window is hundreds of invocations, and a front end that only ran between
 * stages would lose audio in the middle of every encoder.
 *
 * Called from the MAIN context only, never from an interrupt handler -- wh_mel_frame() calls
 * wh_time_now(), which wh_time.h documents as not reentrant. */
typedef void (*wh_eng_idle_fn)(void);
void wh_eng_set_idle(wh_eng_idle_fn fn);

/* The encoder -> decoder hand-off.
 * The encoder runs the decoder's cross-attention K/V programs (dec_xkv, WH_G_DEC_XATTN_KV) itself,
 * once per window, because that is the last thing that needs the encoder residual X -- and X, the
 * arena, the ring slot and every other encode-phase buffer are released before the decoder
 * allocates. What survives is exactly this struct and the buffers it points at, which the encoder
 * allocates before its stage mark.
 * cross[l] is cross_bytes long and holds, contiguous:
 *     K [S][d] int8, V transposed [heads][dh][S8] int8 (S8 = S rounded up to 8, zero padded),
 *     K scales [S][heads] fp32, V scales [S][heads] fp32
 * one scale per (position, head), max |x| / 127 of that head's dh values: the dec_xkv outputs,
 * int16 on their own grids, re-stored at a quarter of the bytes for the decoder's M55 attention.
 * V is transposed so that each context value is one contiguous dot product over the positions. */
#define WH_ENC_XKV_MAX_LAYERS 8u

typedef struct {
    const uint8_t *x;        /* NULL once the stage has released X (always, after a full run)    */
    uint32_t       S;        /* encoder positions (750 at 15 s)                                  */
    uint32_t       d_model;
    uint32_t       valid;    /* 0 until the encoder, including cross K/V, has run cleanly        */

    uint32_t       n_layers;                     /* decoder layers with cross K/V (0 = none)     */
    uint32_t       heads, dh;                    /* heads * dh == d_model                        */
    uint32_t       S8;                           /* S rounded up to a multiple of 8              */
    uint8_t       *cross[WH_ENC_XKV_MAX_LAYERS];
    uint32_t       cross_bytes;                  /* per layer                                    */
} wh_enc_out;

static inline const int8_t *wh_xk(const wh_enc_out *o, uint32_t l)
{ return (const int8_t *)o->cross[l]; }
static inline const int8_t *wh_xvt(const wh_enc_out *o, uint32_t l)
{ return (const int8_t *)o->cross[l] + o->S * o->d_model; }
static inline const float *wh_xks(const wh_enc_out *o, uint32_t l)
{ return (const float *)(void *)(o->cross[l] + (o->S + o->S8) * o->d_model); }
static inline const float *wh_xvs(const wh_enc_out *o, uint32_t l)
{ return wh_xks(o, l) + o->S * o->heads; }

const wh_enc_out *wh_encoder_output(void);

#endif /* WH_ENGINE_H */
