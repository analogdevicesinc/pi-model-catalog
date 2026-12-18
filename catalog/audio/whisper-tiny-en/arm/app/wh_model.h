/* The on-device model image format: the contract between the host packer and the firmware.
 *
 * FROZEN INTERFACE. This header specifies the format weights/whisper_10s_d2.image.bin carries.
 * A packer must agree with it byte for byte or a good image reads as corrupt -- or, far worse, the
 * reverse.
 *
 * Whisper's payload is a set of independently addressed artifacts, namely Vela command streams,
 * weight blobs, per-graph arenas, embedding and head tables read by index and staged audio, each
 * of which wants a different memory tier at a different phase. So the image carries a directory
 * rather than one opaque blob.
 *
 * Layout
 *   +0x00000000  wh_image_hdr, padded to WH_IMAGE_HDR_BYTES (4096)
 *   +hdr.tensor_off   wh_tensor_desc[hdr.tensor_count]     32 B each
 *   +hdr.graph_off    wh_graph_desc [hdr.graph_count]      96 B each
 *   +hdr.blob_off     the blobs, each aligned to its desc's `align`
 *
 * The header occupies a whole 4 KiB sector so it can be rewritten without touching tens of
 * megabytes of weights, and because 4096 is a multiple of 64 -- so a blob at a 64-byte-aligned
 * offset is 64-byte aligned in PSRAM too, which is what the weight streamer requires to hit the
 * MEASURED 130 MB/s knee (wh_mem.h section 3).
 *
 * Where the image lives, and why the firmware never XIPs a command stream
 * The image is staged into OSPI0 PSRAM at 0xA0000000 (platform/stage_rx.c). The firmware reads
 * the header and the directory in place -- a few kilobytes, uncached, cheap. It does not hand a
 * PSRAM address to the NPU by default: whether the U85's EXT AXI port decodes 0xA0000000 at all is
 * unproven on this silicon, and even if it does, DMA-into-SRAM-then-compute is a
 * strictly better schedule because it lets the stream for tile n+1 overlap the compute of tile n.
 * `tier` records what a tensor wants; platform/wh_mem.h and the residency table decide what it
 * gets; and a tensor that does not fit its tier is a hard failure (WH_FAIL_RESIDENCY), never a
 * silent fallback, so a published timing always describes the placement it names.
 *
 * The ARENA-size trap
 * Under Vela's Sram_Only memory mode the compiler prints "Changing const_mem_area from Sram to
 * OnChipFlash" and then reports constants under "On-chip Flash", not under "Total SRAM used".
 * wh_graph_desc.arena_bytes is defined as SRAM + On-chip Flash. The packer asserts it; do not
 * "fix" it to match Vela's SRAM line.
 *
 * The gather trap -- build-breaking, not a footnote
 * ExecuTorch delegates aten.embedding and Vela then places it on the CPU, producing a "successful"
 * .npz containing zero NPU operators. Every embedding/gather must be split out before lowering and
 * the exporter must fail hard on npu_ops == 0. A wh_graph_desc with nn_macs == 0 and n_regions < 2
 * is the on-device shape of that mistake; wh_model_open() rejects it.
 */
#ifndef WH_MODEL_H
#define WH_MODEL_H

#include <stdint.h>

#define WH_IMAGE_MAGIC      0x48573845u   /* 'E8WH' as a little-endian word */
#define WH_IMAGE_VERSION    1u
#define WH_IMAGE_HDR_BYTES  0x1000u       /* one 4 KiB sector */
#define WH_IMAGE_BLOB_ALIGN 64u           /* the MEASURED PSRAM DMA knee */

/* Tensor roles. Explicit values: the host packer writes them and renumbering silently relabels a
 * published image. Append only.
  */
typedef enum {
    WH_T_NONE            = 0,

    /* encoder */
    WH_T_ENC_STEM_W      = 1,   /* conv stem as im2col + Linear, never Conv1d: MEASURED 99.7% vs
                                 * 41.4% MAC fill, 10.1x.                                     */
    WH_T_ENC_STEM_CMS    = 2,
    WH_T_ENC_POS         = 3,   /* sinusoidal positional table; truncation to a shorter window is
                                 * exact (MEASURED 3e-4 deviation)                               */
    WH_T_ENC_QKVO_W      = 10,  /* part = layer index 0..5                                       */
    WH_T_ENC_MLP_W       = 11,
    WH_T_ENC_LN_W        = 12,
    WH_T_ENC_BLOCK_CMS   = 13,
    WH_T_ENC_ATTN_CMS    = 14,  /* the Bq=64 query-block attention stream                        */

    /* decoder */
    WH_T_DEC_BODY_W      = 20,  /* part = layer index                                            */
    WH_T_DEC_BLOCK_CMS   = 21,
    WH_T_DEC_XATTN_KV_W  = 22,  /* cross-attention Wk/Wv, applied once per window                */
    WH_T_DEC_BOTTLENECK  = 23,  /* 512 -> 256                                                    */

    /* head */
    WH_T_HEAD_TIER0_W    = 30,  /* SRAM-resident hot rows                                        */
    WH_T_HEAD_TIER0_CMS  = 31,
    WH_T_HEAD_TAIL_W     = 32,  /* PSRAM, read by index. NOT resident.                           */
    WH_T_HEAD_GATES_W    = 33,  /* cluster gates                                                 */

    /* tables read by index, never resident */
    WH_T_TOKEN_EMBED     = 40,  /* [vocab, d]; 512 B/token. The gather runs on the M55.          */

    /* front end and its checks */
    WH_T_MEL_FILTERBANK  = 50,  /* CSR: 391 nonzeros, MEASURED, not the 16,080 of a dense matrix */
    WH_T_FFT_TABLES      = 51,  /* Bluestein chirp + arm_cfft_f32(1024) twiddles                 */
    WH_T_AUDIO_PCM       = 60,  /* staged int16 mono @ 16 kHz, for bit-exactly reproducible runs */
    WH_T_GOLDEN_MEL      = 70,  /* host reference, for the on-device front-end gate              */
    WH_T_GOLDEN_LOGITS   = 71,
    WH_T_GOLDEN_TOKENS   = 72,

    /* Vela puts every input and output of a graph in the scratch/arena region at its own baked
     * offset -- MEASURED from Vela's output for this model: input_region and
     * output_region both come back as the scratch region index for every graph in this model. The
     * frozen wh_graph_desc carries exactly one ifm and one ofm, which is enough for enc_stem.0,
     * enc_mlp and head but not for enc_attn (4 in / 1 out), enc_qkvo (1 in / 3 out) or dec_block
     * (6 in / 1 out). This table carries the rest: an array of 32-byte wh_graph_io entries, sorted
     * by (graph_index, is_output, io_index), covering every IO of every graph including the ones
     * duplicated into wh_graph_desc.                                                           */
    WH_T_GRAPH_IO        = 80,

    /* The per-layer stu_xattn_kv command streams. Sharing WH_T_DEC_BLOCK_CMS with stu_kv/stu_block, whose parts are 2*layer
     * and 2*layer+1, collides xattn layer l's stream with (role 21, part l) of a per-token graph.
     * A separate role keeps (role, part) unambiguous. Part is the decoder layer.              */
    WH_T_DEC_XATTN_KV_CMS = 35,

    /* Every student LayerNorm runs on the M55: an int16 TOSA LN is a
     * 513-point rsqrt table plus an int16 (x-mean)^2 that cannot hold the residual's crest, and
     * MEASURED on the TOSA reference model the LN-first graphs were the worst in the decoder.
     * fp32. part l   = [6][d_model]: self-attn gamma, beta, cross-attn gamma, beta, ffn gamma, beta
     *       part 100 = [2][d_model]: the head LayerNorm
     *       part 101 = [2][d_model]: the encoder's ln_post, applied before stu_xattn_kv          */
    WH_T_DEC_LN_W        = 36,

    /* whisper-tiny.en's coarse head runs on R h, an orthogonal rotation of the decoder's final
     * state that leaves every logit unchanged and spreads the head's outlier columns, so the
     * ternary codes the NPU reads hold the full head's argmax among their top K. fp32 [d][d],
     * row-major: (R h)_i = sum_j R[i][j] h[j]. */
    WH_T_HEAD_ROT        = 37,

    WH_T_MAX             = 0xFFFF
} wh_tensor_role_t;

/* What kind of bytes the blob is. Determines how the firmware may use it, not where it lives. */
typedef enum {
    WH_KIND_WEIGHTS = 0,   /* NPU region-0 style constant blob                       */
    WH_KIND_CMS     = 1,   /* COP1-WRAPPED Vela command stream                       */
    WH_KIND_TABLE   = 2,   /* CPU-read table (mel CSR, FFT twiddles, embeddings)     */
    WH_KIND_AUDIO   = 3,
    WH_KIND_GOLDEN  = 4
} wh_tensor_kind_t;

/* Where the tensor wants to live. A tensor that does not fit is WH_FAIL_RESIDENCY -- never a
 * silent demotion, because a silent demotion still produces numbers and they are the wrong ones. */
typedef enum {
    WH_TIER_PSRAM    = 0,  /* stays in the XIP window; read by index or streamed        */
    WH_TIER_STREAM   = 1,  /* PSRAM master, DMA'd into an SRAM tile buffer on demand    */
    WH_TIER_SRAM     = 2,  /* resident in SRAM0 or SRAM1 for its phase                  */
    WH_TIER_SRAM0    = 3,  /* pinned to bank 0                                          */
    WH_TIER_SRAM1    = 4,  /* pinned to bank 1                                          */
    WH_TIER_DTCM     = 5,  /* 0-wait; front-end scratch and tables                      */
    /* In MRAM at WH_MRAM_W_BASE + offset, not in the PSRAM image: written once over J-Link and
     * kept across power cycles. The Ethos-U85 reads it in place over its EXT port, about six times
     * faster than PSRAM. `offset` is from WH_MRAM_W_BASE, and `crc32` is checked at open, so a
     * stale MRAM write is refused rather than run. */
    WH_TIER_MRAM     = 6
} wh_tier_t;

#define WH_MRAM_W_BASE      0x80040000u   /* above the firmware's 256 KB slot at 0x80000000      */
#define WH_MRAM_W_SIZE      0x00530000u   /* to 0x80570000, below the Security Toolkit's table   */

/* Element type. Read it rather than assuming int8: with a16w8 the OFM is int16, and an int8-only
 * delta readout on the host is wrong on exactly those graphs. */
typedef enum {
    WH_DT_INT8  = 0,
    WH_DT_UINT8 = 1,
    WH_DT_INT16 = 2,
    WH_DT_INT32 = 3,
    WH_DT_INT4  = 4,   /* Vela a8w4; per-channel scales, fp32, not a group-32/fp16 format       */
    WH_DT_FP16  = 5,
    WH_DT_FP32  = 6
} wh_dtype_t;

/* Directory entry. Exactly 32 bytes; asserted at compile time in wh_model.c. */
typedef struct {
    uint16_t role;      /* wh_tensor_role_t                                                     */
    uint16_t part;      /* layer index, or a sub-index within a role; 0 when there is only one  */
    uint8_t  kind;      /* wh_tensor_kind_t                                                     */
    uint8_t  tier;      /* wh_tier_t -- what it wants                                            */
    uint8_t  dtype;     /* wh_dtype_t                                                            */
    uint8_t  align_log2;/* required alignment of the blob, log2. >= 6 (64 B) for anything the
                         * weight streamer touches.                                              */
    uint32_t offset;    /* from the image base                                                   */
    uint32_t bytes;
    uint32_t crc32;     /* reflected IEEE CRC-32 over exactly those bytes                        */
    uint32_t elems;     /* element count, for a shape sanity check; 0 if not meaningful          */
    uint32_t stream_granule; /* preferred DMA granule for WH_TIER_STREAM; 0 = WH_STREAM_GRANULE  */
    uint32_t reserved;
} wh_tensor_desc;       /* 32 B */

#define WH_TENSOR_NONE 0xFFFFFFFFu

/* Graph descriptor: one Vela command stream and everything needed to invoke it.
 *
 * `region_tensor[i]` is the tensor index that backs NPU region i, or WH_TENSOR_NONE when region i
 * is the scratch ARENA (which the firmware allocates, it is not in the image).
 *
 * VELA chooses the region indices. Recover them from Vela's own
 * --verbose-register-command-stream output, as a multi-region stager's recover_layout does, and
 * write them here. Guessing does not fail loudly: an unmapped region resolves against base 0.
  */
typedef enum {
    WH_G_NONE        = 0,
    WH_G_ENC_STEM    = 1,
    WH_G_ENC_QKVO    = 2,
    WH_G_ENC_ATTN    = 3,   /* one Bq=64 query block                                            */
    WH_G_ENC_MLP     = 4,
    WH_G_ENC_BLOCK   = 5,   /* whole block, when it fits                                        */
    WH_G_DEC_BLOCK   = 6,
    WH_G_DEC_XATTN_KV= 7,
    WH_G_HEAD_TIER0  = 8,
    WH_G_HEAD_TAIL   = 9,
    /* whisper-tiny.en's own decoder, one program per weight-holding piece of a layer, every
     * LayerNorm, residual add and attention on the M55 between them. part = layer. */
    WH_G_DEC_QKV     = 10,  /* LN_sa(x) -> q (1/sqrt(dh) folded in), k, v                      */
    WH_G_DEC_O       = 11,  /* self-attention context -> out_proj                                */
    WH_G_DEC_XQ      = 12,  /* LN_ca(x) -> cross query (1/sqrt(dh) folded in)                    */
    WH_G_DEC_XO      = 13,  /* cross-attention context -> out_proj                               */
    WH_G_DEC_MLP     = 14,  /* LN_ff(x) -> fc2(gelu(fc1(.)))                                     */
    WH_G_DEC_HEAD    = 15,  /* R h -> coarse logits over the text ids; part 0                    */
    WH_G_PROBE       = 100  /* the trivial bring-up graph; selftest image                        */
} wh_graph_id_t;

typedef struct {
    uint16_t id;              /* wh_graph_id_t                                                  */
    uint16_t part;            /* layer index                                                    */
    uint16_t n_regions;
    uint16_t flags;           /* WH_GF_*                                                        */
    uint32_t cms_tensor;      /* tensor index of the COP1-wrapped command stream                */
    uint32_t arena_bytes;     /* SRAM **plus On-chip Flash**. NOT Vela's "Total SRAM used".     */
    uint32_t arena_region;    /* which region index the arena backs                             */
    uint32_t nn_macs;         /* Vela's MAC count. MAC/cyc and array fill are derived from it.   */
    uint32_t vela_cycles;     /* Vela's own cycle estimate. AN ESTIMATE. Over-predicts softmax /
                               * LUT graphs by ~2.5-3x. Never publish it as a measurement.  */
    uint32_t region_tensor[8];/* WH_NPU_MAX_REGIONS; WH_TENSOR_NONE for the arena               */
    uint32_t ifm_region, ifm_offset, ifm_bytes;
    uint32_t ofm_region, ofm_offset, ofm_bytes;
    uint8_t  ifm_dtype, ofm_dtype;   /* wh_dtype_t. READ THEM.                                  */
    uint16_t reserved0;
    uint32_t reserved[2];
} wh_graph_desc;              /* 96 B */

#define WH_GF_EXT_WEIGHTS (1u << 0)  /* region 0 may use the EXT AXI port (an A/B). Off by dflt.  */
#define WH_GF_TILED       (1u << 1)  /* invoked once per tile; ifm/ofm offsets are per-tile       */
#define WH_GF_A16W8       (1u << 2)  /* int16 activations: the OFM is int16, not int8            */

/* One entry of the WH_T_GRAPH_IO table. Exactly 32 bytes. `scale`/`zero_point` are the tensor's
 * quantization parameters as Vela reported them, so the M55 can convert an int8 table row or an
 * fp32 mel frame into the exact grid the command stream expects -- assuming them is how a graph
 * silently computes on the wrong numbers. */
typedef struct {
    uint16_t graph_index;   /* index into the graph directory                                   */
    uint8_t  is_output;     /* 0 = input, 1 = output                                            */
    uint8_t  io_index;      /* Vela's own ordering within inputs / outputs                      */
    uint8_t  dtype;         /* wh_dtype_t -- READ IT, a16w8 outputs are int16                   */
    uint8_t  reserved0[3];
    uint32_t region;        /* NPU region index; in this model always the arena region          */
    uint32_t offset;        /* byte offset within that region, baked into the command stream    */
    uint32_t bytes;
    float    scale;
    int32_t  zero_point;
    uint32_t reserved1;
} wh_graph_io;              /* 32 B */

/* Image header */
typedef struct {
    uint32_t magic;          /* WH_IMAGE_MAGIC                                                  */
    uint32_t version;        /* WH_IMAGE_VERSION                                                */
    uint32_t hdr_bytes;      /* WH_IMAGE_HDR_BYTES                                              */
    uint32_t flags;

    uint32_t tensor_off, tensor_count;
    uint32_t graph_off,  graph_count;
    uint32_t blob_off,   blob_bytes;
    uint32_t image_bytes;    /* whole image, header included                                    */
    uint32_t payload_crc;    /* CRC-32 over [hdr_bytes, image_bytes)                             */

    /* Model geometry. Present so the firmware can range-check a graph against the model it was
     * told it is running, rather than trusting a command stream it cannot read. Whisper base:
     * d=512 h=8 6+6 layers ffn=2048 vocab=51865 n_mels=80 audio_ctx=1500 text_ctx=448. */
    uint32_t model_id;
    uint32_t d_model, n_heads, n_enc_layers, n_dec_layers, n_ffn;
    uint32_t vocab, n_mels, audio_ctx, text_ctx;
    uint32_t enc_window_frames;  /* frames the encoder graphs were compiled for (500 at 10 s)   */
    uint32_t quant;              /* WH_QUANT_*                                                  */

    uint8_t  sha256[32];         /* identifies WHICH export this is                             */
    uint8_t  reserved[128];
} wh_image_hdr;

#define WH_MODEL_WHISPER_BASE   1u
#define WH_MODEL_WHISPER_DISTIL 2u   /* the distilled 2-layer MQA decoder         */
#define WH_MODEL_WHISPER_TINY_EN 3u  /* openai/whisper-tiny.en, its own 4-layer decoder */

/* Quantization recipe. MEASURED WER on full LibriSpeech test-clean, 2,620 utterances:
 *   fp baseline                                       5.04%
 *   stock symmetric int8 everywhere                 103.83%   <-- A dead model. Never ship it.
 *   int16 residual stream, int8 everything else       5.75%   <-- WH_QUANT_A8W8_RES16, the recipe
 * The cause is the pre-norm residual stream alone: crest factor 200, int8 SQNR 12.3 dB. */
#define WH_QUANT_A8W8        1u   /* do not use; recorded so an image cannot lie about itself   */
#define WH_QUANT_A8W8_RES16  2u   /* THE RECIPE                                                 */
#define WH_QUANT_A8W4_RES16  3u   /* int4 head/embedding. REQUIRES an MSE scale search: MEASURED
                                   * 6.26% with it, 21.24% without. Never compiled without.     */

/* Runtime API. Returns are WH_MODEL_* codes; the caller publishes them in R_ERROR. */
#define WH_MODEL_OK         0
#define WH_MODEL_E_MAGIC   (-1)   /* no header at the base -- unstaged, or the wrong address    */
#define WH_MODEL_E_VERSION (-2)
#define WH_MODEL_E_LAYOUT  (-3)   /* a directory or blob offset runs past image_bytes           */
#define WH_MODEL_E_CRC     (-4)   /* the payload is there and is not what the header says       */
#define WH_MODEL_E_GEOMETRY (-5)  /* the geometry is not the model this firmware was built for  */
#define WH_MODEL_E_GRAPH   (-6)   /* a graph descriptor is self-inconsistent (see the gather trap)*/
#define WH_MODEL_E_MISSING (-7)   /* a required tensor or graph is absent                       */
#define WH_MODEL_E_MRAM    (-8)   /* an MRAM tensor's bytes are not the ones the image names:
                                   * the MRAM weights were never written, or belong to another
                                   * image                                                       */

/* Bind an image already resident at `base` (normally WH_PSRAM_BASE). Validates the header, the
 * directory bounds and, unless `skip_crc`, the payload CRC. `crc_cycles` gets the cycles the CRC
 * pass took, which is the effective PSRAM read bandwidth and is published in R_IMAGE_CRC_CYC. */
int wh_model_open(const void *base, uint32_t avail_bytes, int skip_crc, uint32_t *crc_cycles);

const wh_image_hdr   *wh_model_header(void);
uint32_t              wh_model_tensor_count(void);
const wh_tensor_desc *wh_model_tensor(uint32_t index);
/* First tensor matching (role, part), or NULL. */
const wh_tensor_desc *wh_model_find(uint16_t role, uint16_t part);
/* A tensor outside the image (part 0 of `role`), found by wh_model_find() ahead of the image's
 * own. The recording a run was handed is the one use. */
void wh_model_set_extern(uint16_t role, const void *blob, uint32_t bytes, uint32_t elems);
uint32_t              wh_model_graph_count(void);
const wh_graph_desc  *wh_model_graph_at(uint32_t index);
const wh_graph_desc  *wh_model_graph(uint16_t id, uint16_t part);
/* Address of a tensor's bytes: in the window the image is bound in, or in MRAM for WH_TIER_MRAM. */
const uint8_t        *wh_model_blob(const wh_tensor_desc *t);

/* Readers for the WH_T_GRAPH_IO table above. `wh_model_graph_index` recovers a descriptor's directory index, which is the key the
 * table is sorted on; `wh_model_graph_io` returns the entry for one input or output of one graph,
 * or NULL when the image carries no table, the table is truncated, or that IO is not described.
 *
 * NULL is not automatically an error -- most graphs are fully described by wh_graph_desc's single
 * ifm/ofm pair and never need this. It is an error for any caller that needs a `scale` or a
 * `zero_point`, because there is no other source for those and inventing one produces numbers that
 * look right. Callers must fail closed, not default. */
uint32_t              wh_model_graph_index(const wh_graph_desc *g);
const wh_graph_io    *wh_model_graph_io(const wh_graph_desc *g, int is_output, uint32_t io_index);

/* Per-tensor CRC. Slower than the whole-payload pass but names the failing tensor, which is
 * what a staging failure needs. `*bad` gets the first failing tensor index. */
int wh_model_verify_tensors(uint32_t *bad);

/* Reflected IEEE CRC-32 (poly 0xEDB88320, init/final 0xFFFFFFFF) -- zlib.crc32, and the CRC
 * the image's payload_crc and crc32 fields carry. Slicing-by-4 with a 4 KiB table: a bytewise CRC
 * costs about 4 cycles a byte, which over a 62 MB image is ~0.6 s of pure compute and would make R_IMAGE_CRC_CYC report the CRC
 * loop rather than the PSRAM read bandwidth it is documented to reveal. */
uint32_t wh_crc32(const void *p, uint32_t n);

#endif /* WH_MODEL_H */
