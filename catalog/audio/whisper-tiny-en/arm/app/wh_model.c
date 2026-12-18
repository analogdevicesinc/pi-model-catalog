/* Model-image reader. See app/wh_model.h for the format.
 *
 * The CRC is slicing-by-4 over a 4 KiB table. A bytewise CRC costs ~4 cycles/byte, which over a
 * ~62 MB image is ~0.6 s of pure compute at 400 MHz -- and R_IMAGE_CRC_CYC is documented to reveal
 * the PSRAM read bandwidth, so a CRC loop that dominates the read would make that field a lie. */
#include <stddef.h>
#include <string.h>

#include "wh_model.h"
#include "../platform/wh_mem.h"
#include "../platform/wh_time.h"

/* The format is a wire format. If the compiler ever pads these, the host packer and the firmware
 * are describing different bytes and every offset downstream is wrong. */
_Static_assert(sizeof(wh_tensor_desc) == 32, "wh_tensor_desc must be exactly 32 bytes");
_Static_assert(sizeof(wh_graph_desc)  == 96, "wh_graph_desc must be exactly 96 bytes");
_Static_assert(sizeof(wh_graph_io)    == 32, "wh_graph_io must be exactly 32 bytes");
_Static_assert(sizeof(wh_image_hdr)   <= WH_IMAGE_HDR_BYTES, "header outgrew its 4 KiB sector");

static const uint8_t        *s_base;
static uint32_t              s_bytes;
static const wh_image_hdr   *s_hdr;
static const wh_tensor_desc *s_tensors;
static const wh_graph_desc  *s_graphs;

/* CRC-32, reflected IEEE (poly 0xEDB88320, init/final 0xFFFFFFFF) == zlib.crc32, the CRC
 * the image's payload_crc and per-tensor crc32 fields carry. Slicing-by-4: 4 KiB of table in MRAM, ~1 cycle/byte.
  */
static uint32_t s_crc_tab[4][256];
static int      s_crc_ready;

static void crc_build(void)
{
    for (uint32_t i = 0; i < 256; i++) {
        uint32_t c = i;
        for (int k = 0; k < 8; k++) c = (c >> 1) ^ (0xEDB88320u & (uint32_t)(-(int32_t)(c & 1u)));
        s_crc_tab[0][i] = c;
    }
    for (uint32_t i = 0; i < 256; i++) {
        uint32_t c = s_crc_tab[0][i];
        for (int t = 1; t < 4; t++) {
            c = s_crc_tab[0][c & 0xFFu] ^ (c >> 8);
            s_crc_tab[t][i] = c;
        }
    }
    s_crc_ready = 1;
}

uint32_t wh_crc32(const void *p, uint32_t n)
{
    if (!s_crc_ready) crc_build();
    const uint8_t *b = (const uint8_t *)p;
    uint32_t c = 0xFFFFFFFFu;

    /* Align to 4 before taking the wide path; an unaligned uint32_t load on a Device-mapped region
     * faults on M55, and PSRAM's attributes belong to a vendor MPU table this image does not own. */
    while (n && ((uintptr_t)b & 3u)) { c = s_crc_tab[0][(c ^ *b++) & 0xFFu] ^ (c >> 8); n--; }

    while (n >= 4) {
        uint32_t w;
        memcpy(&w, b, 4);
        c ^= w;                                /* little-endian: byte 0 is the low byte */
        c = s_crc_tab[3][ c        & 0xFFu] ^
            s_crc_tab[2][(c >>  8) & 0xFFu] ^
            s_crc_tab[1][(c >> 16) & 0xFFu] ^
            s_crc_tab[0][(c >> 24) & 0xFFu];
        b += 4;
        n -= 4;
    }
    while (n--) c = s_crc_tab[0][(c ^ *b++) & 0xFFu] ^ (c >> 8);
    return c ^ 0xFFFFFFFFu;
}


static int range_ok(uint32_t off, uint32_t len, uint32_t limit)
{
    return (off <= limit) && (len <= limit - off);
}

int wh_model_open(const void *base, uint32_t avail_bytes, int skip_crc, uint32_t *crc_cycles)
{
    s_base = 0; s_hdr = 0; s_tensors = 0; s_graphs = 0; s_bytes = 0;
    if (crc_cycles) *crc_cycles = 0;
    if (!base || avail_bytes < WH_IMAGE_HDR_BYTES) return WH_MODEL_E_LAYOUT;

    const wh_image_hdr *h = (const wh_image_hdr *)base;
    if (h->magic != WH_IMAGE_MAGIC)     return WH_MODEL_E_MAGIC;
    if (h->version != WH_IMAGE_VERSION) return WH_MODEL_E_VERSION;
    if (h->hdr_bytes != WH_IMAGE_HDR_BYTES) return WH_MODEL_E_LAYOUT;
    if (h->image_bytes > avail_bytes)   return WH_MODEL_E_LAYOUT;
    if (h->image_bytes < h->hdr_bytes)  return WH_MODEL_E_LAYOUT;

    /* Every directory must lie inside the image. Checked before anything is dereferenced: the
     * whole point of a header is that it is the one structure you have to trust, and the way to
     * limit that trust is to make it validate the rest. */
    if (!range_ok(h->tensor_off, h->tensor_count * (uint32_t)sizeof(wh_tensor_desc), h->image_bytes))
        return WH_MODEL_E_LAYOUT;
    if (!range_ok(h->graph_off, h->graph_count * (uint32_t)sizeof(wh_graph_desc), h->image_bytes))
        return WH_MODEL_E_LAYOUT;

    const wh_tensor_desc *td = (const wh_tensor_desc *)((const uint8_t *)base + h->tensor_off);
    for (uint32_t i = 0; i < h->tensor_count; i++) {
        uint32_t lim = (td[i].tier == WH_TIER_MRAM) ? WH_MRAM_W_SIZE : h->image_bytes;
        if (!range_ok(td[i].offset, td[i].bytes, lim)) return WH_MODEL_E_LAYOUT;
    }

    const wh_graph_desc *gd = (const wh_graph_desc *)((const uint8_t *)base + h->graph_off);
    for (uint32_t i = 0; i < h->graph_count; i++) {
        if (gd[i].n_regions > 8) return WH_MODEL_E_GRAPH;
        if (gd[i].cms_tensor >= h->tensor_count) return WH_MODEL_E_GRAPH;
        /* The gather trap, on-device shape. ExecuTorch delegates aten.embedding, Vela places it on
         * the CPU, and the export "succeeds" with zero NPU operators. Such a graph has no MACs and
         * essentially no regions. Rejecting it at open means an image packed from such a graph
         * fails here instead of quietly running the embedding on the CPU. */
        if (gd[i].id != WH_G_NONE && gd[i].nn_macs == 0 && gd[i].n_regions < 2)
            return WH_MODEL_E_GRAPH;
    }

    if (!skip_crc) {
        uint64_t t0 = wh_time_now();
        uint32_t c = wh_crc32((const uint8_t *)base + h->hdr_bytes,
                              h->image_bytes - h->hdr_bytes);
        uint64_t t1 = wh_time_now();
        if (crc_cycles) *crc_cycles = (uint32_t)((t1 - t0) > 0xFFFFFFFFull ? 0xFFFFFFFFull
                                                                          : (t1 - t0));
        if (c != h->payload_crc) return WH_MODEL_E_CRC;
        /* The payload's CRC covers the directory, and so each MRAM tensor's own CRC: checking
         * those is what ties the MRAM contents to this image. */
        for (uint32_t i = 0; i < h->tensor_count; i++) {
            if (td[i].tier != WH_TIER_MRAM || td[i].bytes == 0) continue;
            if (wh_crc32((const uint8_t *)(uintptr_t)(WH_MRAM_W_BASE + td[i].offset), td[i].bytes)
                != td[i].crc32) return WH_MODEL_E_MRAM;
        }
        uint64_t t2 = wh_time_now();
        if (crc_cycles) *crc_cycles = (uint32_t)((t2 - t0) > 0xFFFFFFFFull ? 0xFFFFFFFFull
                                                                          : (t2 - t0));
    }

    s_base    = (const uint8_t *)base;
    s_bytes   = h->image_bytes;
    s_hdr     = h;
    s_tensors = td;
    s_graphs  = gd;
    return WH_MODEL_OK;
}

const wh_image_hdr *wh_model_header(void)      { return s_hdr; }
uint32_t            wh_model_tensor_count(void){ return s_hdr ? s_hdr->tensor_count : 0; }
uint32_t            wh_model_graph_count(void) { return s_hdr ? s_hdr->graph_count  : 0; }

const wh_tensor_desc *wh_model_tensor(uint32_t index)
{
    if (!s_hdr || index >= s_hdr->tensor_count) return 0;
    return &s_tensors[index];
}

/* One tensor that lives outside the image: a recording the app received, which every reader of
 * WH_T_AUDIO_PCM then finds exactly as it finds a staged one. */
static wh_tensor_desc s_ext;
static const uint8_t *s_ext_blob;

void wh_model_set_extern(uint16_t role, const void *blob, uint32_t bytes, uint32_t elems)
{
    memset(&s_ext, 0, sizeof s_ext);
    s_ext.role  = role;
    s_ext.bytes = bytes;
    s_ext.elems = elems;
    s_ext_blob  = (const uint8_t *)blob;
}

const wh_tensor_desc *wh_model_find(uint16_t role, uint16_t part)
{
    if (s_ext_blob && s_ext.role == role && part == 0) return &s_ext;
    if (!s_hdr) return 0;
    for (uint32_t i = 0; i < s_hdr->tensor_count; i++)
        if (s_tensors[i].role == role && s_tensors[i].part == part) return &s_tensors[i];
    return 0;
}

const wh_graph_desc *wh_model_graph_at(uint32_t index)
{
    if (!s_hdr || index >= s_hdr->graph_count) return 0;
    return &s_graphs[index];
}

const wh_graph_desc *wh_model_graph(uint16_t id, uint16_t part)
{
    if (!s_hdr) return 0;
    for (uint32_t i = 0; i < s_hdr->graph_count; i++)
        if (s_graphs[i].id == id && s_graphs[i].part == part) return &s_graphs[i];
    return 0;
}

const uint8_t *wh_model_blob(const wh_tensor_desc *t)
{
    if (t == &s_ext) return s_ext_blob;
    if (!s_base || !t) return 0;
    if (t->tier == WH_TIER_MRAM) return (const uint8_t *)(uintptr_t)(WH_MRAM_W_BASE + t->offset);
    return s_base + t->offset;
}

/* WH_T_GRAPH_IO. The table carries the IOs that do not fit wh_graph_desc's single ifm/ofm pair.
 *
 * The one consumer that cannot work without it is the two-stage head (wh_decoder.c). Its exit test
 * compares a value produced by WH_G_HEAD_TIER0 against a value produced by WH_G_HEAD_TAIL, and
 * those are two different tensors with two different affine quantizations. Comparing the raw
 * integers is only correct if both graphs happen to share a scale and a zero point, which is an
 * assumption no descriptor states and no test would catch: it does not fault, it silently picks
 * the wrong token some of the time. So the scales are read from here and the comparison is done in
 * real units -- and when the table is absent the head refuses to run rather than guessing.
 *
 * Lookup is linear. The table is ~40 graphs x a handful of IOs and this runs at bind time, not per
 * token; a binary search over the documented (graph_index, is_output, io_index) sort would be
 * faster and would also silently return nothing if the packer ever emitted them unsorted.
  */
uint32_t wh_model_graph_index(const wh_graph_desc *g)
{
    if (!s_hdr || !g || g < s_graphs || g >= s_graphs + s_hdr->graph_count) return WH_TENSOR_NONE;
    return (uint32_t)(g - s_graphs);
}

const wh_graph_io *wh_model_graph_io(const wh_graph_desc *g, int is_output, uint32_t io_index)
{
    uint32_t gi = wh_model_graph_index(g);
    if (gi == WH_TENSOR_NONE) return 0;

    const wh_tensor_desc *t = wh_model_find(WH_T_GRAPH_IO, 0);
    if (!t) return 0;                                  /* an image without the table: not an error */
    const uint8_t *blob = wh_model_blob(t);
    if (!blob) return 0;

    uint32_t n = t->bytes / (uint32_t)sizeof(wh_graph_io);
    /* A partial trailing entry means the table was truncated. Refuse the whole table rather than
     * reading a half-written record as quantization parameters. */
    if (n == 0 || (t->bytes % (uint32_t)sizeof(wh_graph_io)) != 0) return 0;

    const wh_graph_io *io = (const wh_graph_io *)(const void *)blob;
    for (uint32_t i = 0; i < n; i++) {
        if (io[i].graph_index == (uint16_t)gi &&
            io[i].is_output   == (uint8_t)(is_output ? 1 : 0) &&
            io[i].io_index    == (uint8_t)io_index) return &io[i];
    }
    return 0;
}

int wh_model_verify_tensors(uint32_t *bad)
{
    if (bad) *bad = 0xFFFFFFFFu;
    if (!s_hdr) return WH_MODEL_E_MAGIC;
    for (uint32_t i = 0; i < s_hdr->tensor_count; i++) {
        if (s_tensors[i].bytes == 0) continue;
        if (wh_crc32(wh_model_blob(&s_tensors[i]), s_tensors[i].bytes) != s_tensors[i].crc32) {
            if (bad) *bad = i;
            return WH_MODEL_E_CRC;
        }
    }
    return WH_MODEL_OK;
}
