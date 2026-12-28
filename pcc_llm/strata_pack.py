"""Strata v1 pack directories, including the 16 KiB paged variant."""

import hashlib
import math
import struct

from .packs import Expert, Pack, Span, Weight, disjoint
from .safetensors import json_object

_SECTION = struct.Struct("<QQ32sIIQ")
_ENTRY = struct.Struct("<HBBHHQIIII")
_MAX = 64 << 20


def _sections(source):
    head = source.read_at(0, 4096)
    magic, version, _, count = struct.unpack_from("<8sIHH", head)
    if magic != b"STRATA\0\1" or version not in (0, 1) or count != 6:
        raise ValueError("invalid Strata header")
    file = Span(0, 0, source.size)
    for base, page in ((16, 4096), (32, 16384)):
        rows = [_SECTION.unpack_from(head, base + i * 64) for i in range(count)]
        if any(row[3] != i for i, row in enumerate(rows)):
            continue
        spans = []
        for i, (offset, size, digest, _, flags, reserved) in enumerate(rows):
            if reserved or offset % page or (size and offset < page):
                raise ValueError("invalid Strata section")
            if not size and i in (0, 1, 3, 4):
                raise ValueError("missing Strata section")
            spans.append(file.slice(offset, size))
        disjoint(s for s in spans if s.size)
        return spans, rows, page
    raise ValueError("invalid Strata section table")


def _manifest(blob):
    try:
        from compression import zstd
    except ImportError:
        from backports import zstd
    stream = zstd.ZstdDecompressor()
    try:
        data = stream.decompress(blob, max_length=_MAX + 1)
    except zstd.ZstdError as exc:
        raise ValueError("invalid Strata manifest frame") from exc
    if len(data) > _MAX or not stream.eof:
        raise ValueError("unbounded or incomplete Strata manifest")
    tail = stream.unused_data
    if tail:
        if len(tail) < 8:
            raise ValueError("invalid Strata manifest padding")
        magic, length = struct.unpack_from("<II", tail)
        if magic >> 4 != 0x184D2A5 or 8 + length != len(tail):
            raise ValueError("invalid Strata manifest padding")
    return json_object(data)


def _integer(value, minimum=1):
    if type(value) is not int or value < minimum:
        raise ValueError("invalid Strata integer")
    return value


def _trunk(meta, span):
    tensors = meta.get("trunk_tensors")
    if not isinstance(tensors, list) or not tensors:
        raise ValueError("missing Strata trunk")
    weights = {}
    for row in tensors:
        if not isinstance(row, dict) or not row:
            raise ValueError("invalid Strata tensor")
        name, fmt, dims = row.get("name"), row.get("format"), row.get("shape")
        if not isinstance(name, str) or not name or name in weights or not isinstance(fmt, str):
            raise ValueError("invalid or duplicate Strata tensor")
        if not isinstance(dims, list) or not 1 <= len(dims) <= 8:
            raise ValueError("invalid Strata shape")
        shape = tuple(_integer(n) for n in dims)
        size = _integer(row.get("bytes"))
        count = math.prod(shape)
        if fmt in {"S2_K", "S3_K", "S4_K", "S5_K", "S6_K", "S8_K"}:
            if shape[-1] % 256:
                raise ValueError("incomplete Strata row block")
            expected = count // 256 * (6 + int(fmt[1]) * 32)
        elif fmt == "Q8_ROW" and len(shape) == 2:
            expected = count + 4 * shape[0]
        else:
            expected = count * {"F32": 4, "BF16": 2, "F16": 2, "I16": 2, "U16": 2,
                                "I8": 1, "U8": 1, "BIN": 1}.get(fmt, 0)
        if expected != size:
            raise ValueError(f"{name}: invalid Strata storage {fmt}")
        region = span.slice(_integer(row.get("offset"), 0), size)
        weights[name] = Weight(shape, fmt, region, row)
    disjoint(w.span for w in weights.values())
    return weights


def _experts(meta, text, data, body, ordered):
    layers = _integer(meta.get("n_moe_layers", meta.get("num_moe_layers",
                      meta.get("num_physical_layers", text.get("num_hidden_layers")))))
    width = _integer(meta.get("n_experts_per_layer",
                     meta.get("num_experts_per_layer", text.get("num_experts"))))
    count = layers * width
    if count * (34 if ordered else 32) != len(data):
        raise ValueError("Strata expert count mismatch")
    entries = {}
    for i in range(count):
        expert, gu, dn, group, flags, start, size, down, a, b = _ENTRY.unpack_from(data, i * 32)
        # Directory blocks are MoE ordinals. They need not be transformer layer IDs.
        key = (i // width, expert)
        if key in entries or expert >= width or not 0 < down < size:
            raise ValueError("invalid Strata expert directory entry")
        entries[key] = Expert(body.slice(start, size), down, gu, dn, group, flags, (a, b))
    disjoint(e.body for e in entries.values())
    priority = ()
    if ordered:
        priority = struct.unpack_from(f"<{count}H", data, 32 * count)
        if sorted(priority) != list(range(count)):
            raise ValueError("invalid Strata expert priority")
    return entries, priority


def index_strata(source):
    spans, rows, page = _sections(source)

    def checked(i):
        span = spans[i]
        if span.size > _MAX:
            raise ValueError("oversized Strata index")
        blob = source.read_at(span.offset, span.size)
        if hashlib.sha256(blob).digest() != rows[i][2]:
            raise ValueError(f"Strata section {i} checksum mismatch")
        return blob

    manifest = _manifest(checked(0))
    config = manifest.get("config", {})
    if "config" in manifest and (not isinstance(config, dict)
                                 or not isinstance(config.get("text_config", {}), dict)):
        raise ValueError("invalid Strata config")
    arch = (manifest.get("arch") or manifest.get("architecture")
            or manifest.get("strata_family") or config.get("model_type"))
    if not isinstance(arch, str) or not arch:
        raise ValueError("missing Strata architecture")
    weights = _trunk(manifest, spans[1])
    # Bit zero denotes the appended order only in the original 4 KiB layout.
    ordered = page == 4096 and rows[3][4] & 1
    experts, priority = _experts(manifest, config.get("text_config", {}),
                                 checked(3), spans[4], ordered)
    return Pack("Strata", arch, manifest, weights, (source,), experts, priority)
