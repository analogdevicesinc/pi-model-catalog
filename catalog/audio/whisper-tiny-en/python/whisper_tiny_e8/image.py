"""The PSRAM model image format of arm/app/wh_model.h, and the one operation the board app needs on
it: the shipped image plus one recording as WH_T_AUDIO_PCM.

The struct format strings ARE the image format; wh_model.h is their twin, and the sizes are
asserted because a silent padding change on either side would make every offset downstream wrong.
Standard library only.
"""
from __future__ import annotations

import hashlib
import struct
import zlib

IMAGE_MAGIC = 0x48573845              # 'E8WH'
IMAGE_VERSION = 1
IMAGE_HDR_BYTES = 0x1000
IMAGE_BLOB_ALIGN = 64

HDR_FMT = "<24I32s128s"                  # 24 words + sha256 + reserved = 256 B, padded to 4096
TENSOR_FMT = "<HHBBBBIIIIII"             # 32 B
GRAPH_FMT = "<HHHH" + "IIIII" + "8I" + "III" + "III" + "BBH" + "II"   # 96 B
assert struct.calcsize(TENSOR_FMT) == 32, struct.calcsize(TENSOR_FMT)
assert struct.calcsize(GRAPH_FMT) == 96, struct.calcsize(GRAPH_FMT)
assert struct.calcsize(HDR_FMT) == 256, struct.calcsize(HDR_FMT)

HDR_KEYS = ("magic", "version", "hdr_bytes", "flags", "tensor_off", "tensor_count", "graph_off",
            "graph_count", "blob_off", "blob_bytes", "image_bytes", "payload_crc", "model_id",
            "d_model", "n_heads", "n_enc_layers", "n_dec_layers", "n_ffn", "vocab", "n_mels",
            "audio_ctx", "text_ctx", "enc_window_frames", "quant")

ROLE_AUDIO_PCM = 60                      # WH_T_AUDIO_PCM
KIND_AUDIO = 3
TIER_PSRAM = 0
TIER_STREAM = 1
TIER_MRAM = 6        # WH_TIER_MRAM: bytes in MRAM at WH_MRAM_W_BASE + offset, not in this file
DTYPE_INT16 = 2
TENSOR_NONE = 0xFFFFFFFF
STREAM_TXN_BYTES = 64                    # wh_mem.h; the MEASURED 130 MB/s DMA knee
QUANT_A8W8_RES16 = 2

# whisper-tiny.en geometry, exact (wh_model.h WH_MODEL_WHISPER_TINY_EN, 15 s window).
WHISPER_TINY_EN = dict(model_id=3, d_model=384, n_heads=6, n_enc_layers=4, n_dec_layers=4,
                       n_ffn=1536, vocab=51864, n_mels=80, audio_ctx=750, text_ctx=448)


class ImageError(Exception):
    pass


class ImageBuilder:
    """Builds a PSRAM model image in the frozen layout of wh_model.h."""

    def __init__(self, geometry=None, quant=QUANT_A8W8_RES16, enc_window_frames=1500):
        self.tensors = []
        self.graphs = []
        self.geom = dict(WHISPER_TINY_EN)
        if geometry:
            self.geom.update(geometry)
        self.quant = quant
        self.enc_window_frames = enc_window_frames

    def add_tensor(self, role, data, part=0, kind=0, tier=TIER_PSRAM, dtype=0, align_log2=6,
                   elems=0, stream_granule=0, mram=None):
        """`mram` = (offset, bytes, crc32) for a WH_TIER_MRAM tensor, whose `data` is empty."""
        if align_log2 < 6 and tier == TIER_STREAM:
            raise ValueError("a WH_TIER_STREAM tensor must be at least 64-byte aligned: that is "
                             "the MEASURED knee of the PSRAM DMA read curve")
        if (tier == TIER_MRAM) != (mram is not None) or (mram is not None and data):
            raise ValueError("a WH_TIER_MRAM tensor carries (offset, bytes, crc32) and no data")
        self.tensors.append(dict(role=role, part=part, kind=kind, tier=tier, dtype=dtype,
                                 align_log2=align_log2, elems=elems,
                                 stream_granule=stream_granule, data=bytes(data), mram=mram))
        return len(self.tensors) - 1

    def add_graph(self, gid, cms_tensor, arena_bytes, arena_region, region_tensor,
                  part=0, flags=0, nn_macs=0, vela_cycles=0,
                  ifm=(0, 0, 0), ofm=(0, 0, 0), ifm_dtype=0, ofm_dtype=0):
        regions = list(region_tensor) + [TENSOR_NONE] * (8 - len(region_tensor))
        self.graphs.append(dict(id=gid, part=part, n_regions=len(region_tensor), flags=flags,
                                cms_tensor=cms_tensor, arena_bytes=arena_bytes,
                                arena_region=arena_region, nn_macs=nn_macs,
                                vela_cycles=vela_cycles, region_tensor=regions,
                                ifm=tuple(ifm), ofm=tuple(ofm),
                                ifm_dtype=ifm_dtype, ofm_dtype=ofm_dtype))
        return len(self.graphs) - 1

    def build(self):
        n_t, n_g = len(self.tensors), len(self.graphs)
        tensor_off = IMAGE_HDR_BYTES
        graph_off = tensor_off + n_t * 32
        blob_off = (graph_off + n_g * 96 + IMAGE_BLOB_ALIGN - 1) & ~(IMAGE_BLOB_ALIGN - 1)

        blobs = bytearray()
        placed = []
        cursor = blob_off
        for t in self.tensors:
            align = 1 << t["align_log2"]
            pad = (-cursor) % align
            blobs += b"\x00" * pad
            cursor += pad
            placed.append(cursor)
            blobs += t["data"]
            cursor += len(t["data"])

        image_bytes = cursor
        tdir = bytearray()
        for t, off in zip(self.tensors, placed):
            o, n, c = t["mram"] or (off, len(t["data"]), zlib.crc32(t["data"]) & 0xFFFFFFFF)
            tdir += struct.pack(TENSOR_FMT, t["role"], t["part"], t["kind"], t["tier"],
                                t["dtype"], t["align_log2"], o, n, c, t["elems"],
                                t["stream_granule"], 0)
        gdir = bytearray()
        for g in self.graphs:
            gdir += struct.pack(GRAPH_FMT, g["id"], g["part"], g["n_regions"], g["flags"],
                                g["cms_tensor"], g["arena_bytes"], g["arena_region"],
                                g["nn_macs"], g["vela_cycles"], *g["region_tensor"],
                                *g["ifm"], *g["ofm"],
                                g["ifm_dtype"], g["ofm_dtype"], 0, 0, 0)

        # The payload is everything past the 4 KiB header sector, and the CRC covers exactly that.
        payload = bytearray()
        payload += tdir
        payload += gdir
        payload += b"\x00" * (blob_off - graph_off - len(gdir))
        payload += blobs
        assert len(payload) == image_bytes - IMAGE_HDR_BYTES, (len(payload), image_bytes)
        payload_crc = zlib.crc32(bytes(payload)) & 0xFFFFFFFF

        gm = self.geom
        hdr = struct.pack(
            HDR_FMT,
            IMAGE_MAGIC, IMAGE_VERSION, IMAGE_HDR_BYTES, 0,
            tensor_off, n_t, graph_off, n_g, blob_off, len(blobs), image_bytes, payload_crc,
            gm["model_id"], gm["d_model"], gm["n_heads"], gm["n_enc_layers"], gm["n_dec_layers"],
            gm["n_ffn"], gm["vocab"], gm["n_mels"], gm["audio_ctx"], gm["text_ctx"],
            self.enc_window_frames, self.quant,
            hashlib.sha256(bytes(payload)).digest(), b"\x00" * 128)
        image = bytearray(hdr) + b"\x00" * (IMAGE_HDR_BYTES - len(hdr)) + payload
        assert len(image) == image_bytes
        return bytes(image)


class ImageReader:
    """Parse an image ImageBuilder wrote, and check every checksum in it against its bytes."""

    def __init__(self, blob, name="<memory>"):
        self.blob = bytes(blob)
        self.name = name
        if len(self.blob) < IMAGE_HDR_BYTES:
            raise ImageError(f"{name}: {len(self.blob)} B is shorter than the {IMAGE_HDR_BYTES} B "
                             "header sector")
        vals = struct.unpack(HDR_FMT, self.blob[:struct.calcsize(HDR_FMT)])
        self.hdr = dict(zip(HDR_KEYS, vals[:24]))
        self.sha256 = vals[24].hex()
        h = self.hdr
        if h["magic"] != IMAGE_MAGIC:
            raise ImageError(f"{name}: magic 0x{h['magic']:08X}, expected 0x{IMAGE_MAGIC:08X} "
                             "('E8WH'). This is not a Whisper E8 image.")
        if h["version"] != IMAGE_VERSION:
            raise ImageError(f"{name}: image version {h['version']}, this host writes "
                             f"{IMAGE_VERSION}")
        if h["image_bytes"] != len(self.blob):
            raise ImageError(f"{name}: header says {h['image_bytes']:,} B, file is "
                             f"{len(self.blob):,} B: truncated or appended to")

        self.tensors = []
        for i in range(h["tensor_count"]):
            off = h["tensor_off"] + 32 * i
            (role, part, kind, tier, dtype, align_log2, toff, tbytes, crc, elems,
             granule, _res) = struct.unpack(TENSOR_FMT, self.blob[off:off + 32])
            if tier != TIER_MRAM and toff + tbytes > len(self.blob):
                raise ImageError(f"{name}: tensor {i} (role {role}) runs off the end of the image "
                                 f"at {toff + tbytes:,} B")
            self.tensors.append(dict(index=i, role=role, part=part, kind=kind, tier=tier,
                                     dtype=dtype, align_log2=align_log2, offset=toff,
                                     bytes=tbytes, crc32=crc, elems=elems,
                                     stream_granule=granule))
        self.graphs = []
        for i in range(h["graph_count"]):
            off = h["graph_off"] + 96 * i
            f = struct.unpack(GRAPH_FMT, self.blob[off:off + 96])
            self.graphs.append(dict(
                index=i, id=f[0], part=f[1], n_regions=f[2], flags=f[3], cms_tensor=f[4],
                arena_bytes=f[5], arena_region=f[6], nn_macs=f[7], vela_cycles=f[8],
                region_tensor=list(f[9:17]),
                ifm=(f[17], f[18], f[19]), ofm=(f[20], f[21], f[22]),
                ifm_dtype=f[23], ofm_dtype=f[24]))

    def data(self, t):
        if t["tier"] == TIER_MRAM:
            return b""
        return self.blob[t["offset"]:t["offset"] + t["bytes"]]

    def find(self, role, part=0):
        for t in self.tensors:
            if t["role"] == role and t["part"] == part:
                return t
        return None

    def verify(self):
        """A list of problems; empty means every checksum in the image agrees with its bytes. The
        payload CRC is what the device recomputes at boot (R_IMAGE_CRC), the per-tensor CRCs
        localise a fault to one tensor, and the sha256 names the payload."""
        bad = []
        payload = self.blob[IMAGE_HDR_BYTES:]
        crc = zlib.crc32(payload) & 0xFFFFFFFF
        if crc != self.hdr["payload_crc"]:
            bad.append(f"payload CRC32 0x{crc:08X} != header 0x{self.hdr['payload_crc']:08X}")
        sha = hashlib.sha256(payload).hexdigest()
        if sha != self.sha256:
            bad.append(f"payload sha256 {sha[:16]}... != header {self.sha256[:16]}...")
        for t in self.tensors:
            if t["tier"] == TIER_MRAM:
                continue
            got = zlib.crc32(self.data(t)) & 0xFFFFFFFF
            if got != t["crc32"]:
                bad.append(f"tensor {t['index']} (role {t['role']} part {t['part']}) CRC "
                           f"0x{got:08X} != 0x{t['crc32']:08X}")
            align = 1 << t["align_log2"]
            if t["offset"] % align:
                bad.append(f"tensor {t['index']} is at 0x{t['offset']:X}, not {align}-byte aligned")
            if t["tier"] == TIER_STREAM and t["offset"] % STREAM_TXN_BYTES:
                bad.append(f"tensor {t['index']} is WH_TIER_STREAM but not 64-byte aligned")
        for g in self.graphs:
            if g["cms_tensor"] != TENSOR_NONE and g["cms_tensor"] >= len(self.tensors):
                bad.append(f"graph {g['index']} names cms tensor {g['cms_tensor']}, out of range")
            for r in range(g["n_regions"]):
                ti = g["region_tensor"][r]
                if ti != TENSOR_NONE and ti >= len(self.tensors):
                    bad.append(f"graph {g['index']} region {r} names tensor {ti}, out of range")
        return bad


def image_with_audio(base: bytes, pcm_bytes: bytes, samples: int) -> bytes:
    """`base` (image bytes) plus one WH_T_AUDIO_PCM tensor of little-endian int16 PCM at 16 kHz.

    The firmware needs this tensor: wh_stage_frontend() finds its audio with
    wh_model_find(WH_T_AUDIO_PCM, 0). Every tensor and graph of `base` is carried over in order and
    the PCM is appended last, so the weights sit at the same offsets in every image built from the
    same base, which is what lets a sample switch send only the audio tensor and the header block.

    One window of PCM is all the one-window-per-boot path reaches: the front end makes exactly
    `enc_window_frames` of mel from the start of the tensor. A longer tensor is for
    WH_BOOT_LIVE_BLOB, where the device's sliding window walks the whole of it in one boot."""
    r = ImageReader(base, "base image")
    problems = r.verify()
    if problems:
        raise ImageError("the base image does not verify: " + "; ".join(problems[:3]))
    if r.find(ROLE_AUDIO_PCM) is not None:
        raise ImageError("the base image already carries WH_T_AUDIO_PCM; start from an image "
                         "without audio, such as weights/whisper_tiny_en_e8.image.bin")
    h = r.hdr
    geometry = {k: h[k] for k in ("model_id", "d_model", "n_heads", "n_enc_layers",
                                  "n_dec_layers", "n_ffn", "vocab", "n_mels", "audio_ctx",
                                  "text_ctx")}
    b = ImageBuilder(geometry=geometry, quant=h["quant"],
                     enc_window_frames=h["enc_window_frames"])
    for t in r.tensors:
        b.add_tensor(t["role"], r.data(t), part=t["part"], kind=t["kind"], tier=t["tier"],
                     dtype=t["dtype"], align_log2=t["align_log2"], elems=t["elems"],
                     stream_granule=t["stream_granule"],
                     mram=((t["offset"], t["bytes"], t["crc32"]) if t["tier"] == TIER_MRAM else None))
    for g in r.graphs:
        b.add_graph(g["id"], g["cms_tensor"], g["arena_bytes"], g["arena_region"],
                    g["region_tensor"][:g["n_regions"]], part=g["part"], flags=g["flags"],
                    nn_macs=g["nn_macs"], vela_cycles=g["vela_cycles"], ifm=g["ifm"],
                    ofm=g["ofm"], ifm_dtype=g["ifm_dtype"], ofm_dtype=g["ofm_dtype"])
    b.add_tensor(ROLE_AUDIO_PCM, pcm_bytes, kind=KIND_AUDIO, tier=TIER_PSRAM, dtype=DTYPE_INT16,
                 align_log2=6, elems=samples)
    return b.build()


def image_without_mram(base: bytes, mram: bytes) -> bytes:
    """`base` with every WH_TIER_MRAM tensor moved into the image as a WH_TIER_PSRAM tensor, its
    bytes taken from `mram` (weights/whisper_tiny_en_e8.mram.bin) at the tensor's offset.

    For the J-Link build, which runs on a board whose MRAM holds no application and no weights:
    the firmware resolves a tensor by its tier (app/wh_model.c, wh_model_blob), so the same tensors
    read from PSRAM instead of MRAM with no firmware change. Every tensor and graph is carried over
    in order, so graph references by tensor index stay valid. Each moved tensor's CRC-32 is checked
    against the directory entry before its bytes are used."""
    r = ImageReader(base, "base image")
    problems = r.verify()
    if problems:
        raise ImageError("the base image does not verify: " + "; ".join(problems[:3]))
    h = r.hdr
    geometry = {k: h[k] for k in ("model_id", "d_model", "n_heads", "n_enc_layers",
                                  "n_dec_layers", "n_ffn", "vocab", "n_mels", "audio_ctx",
                                  "text_ctx")}
    b = ImageBuilder(geometry=geometry, quant=h["quant"], enc_window_frames=h["enc_window_frames"])
    for t in r.tensors:
        tier, data = t["tier"], None
        if tier == TIER_MRAM:
            data = mram[t["offset"]:t["offset"] + t["bytes"]]
            if len(data) != t["bytes"] or (zlib.crc32(data) & 0xFFFFFFFF) != t["crc32"]:
                raise ImageError(f"tensor {t['index']} (role {t['role']}, part {t['part']}) does not "
                                 "match its CRC in the MRAM weights file")
            tier = TIER_PSRAM
        b.add_tensor(t["role"], data if data is not None else r.data(t), part=t["part"], kind=t["kind"],
                     tier=tier, dtype=t["dtype"], align_log2=t["align_log2"], elems=t["elems"],
                     stream_granule=t["stream_granule"])
    for g in r.graphs:
        b.add_graph(g["id"], g["cms_tensor"], g["arena_bytes"], g["arena_region"],
                    g["region_tensor"][:g["n_regions"]], part=g["part"], flags=g["flags"],
                    nn_macs=g["nn_macs"], vela_cycles=g["vela_cycles"], ifm=g["ifm"],
                    ofm=g["ofm"], ifm_dtype=g["ifm_dtype"], ofm_dtype=g["ofm_dtype"])
    return b.build()
