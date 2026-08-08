"""Stdlib-only Safetensors header gate for the build-only H3 TP loader.

The complete H3 tensor allowlist is not sealed, so every accepted header still
produces a runtime NO-GO plan.  Tensor payloads are never read here.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import io
import json
import os
import re
import stat
import struct
import sys
import tempfile


def _runtime_requested(argv: list[str]) -> bool:
    return "--runtime" in argv


if __name__ == "__main__" and _runtime_requested(sys.argv[1:]):
    sys.stderr.write("REFUSED: MiniMax H3 TP runtime is not implemented\n")
    raise SystemExit(78)


BLOCKS = 50
GROUP = 256
MAX_HEADER_SIZE = 16 * 1024 * 1024
MAX_TENSOR_RANK = 32
MAX_SYNTHETIC_TENSOR_BYTES = (1 << 63) - 1
TOPOLOGY = {"hidden": 5376, "heads": 56, "head_dim": 128, "ffn": 14336}
PROJECTIONS = {
    "attn.qkv_proj": ((21504, 5376), "row"),
    "attn.out_proj": ((5376, 7168), "column"),
    "mlp.fc1": ((28672, 5376), "row"),
    "mlp.fc2": ((5376, 14336), "column"),
}
DTYPE_BYTES = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "I16": 2,
    "U16": 2,
    "F16": 2,
    "BF16": 2,
    "I32": 4,
    "U32": 4,
    "F32": 4,
    "I64": 8,
    "U64": 8,
    "F64": 8,
}


def _unique_object(pairs: list[tuple[str, object]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _read_exact(handle, size: int) -> bytes:
    data = handle.read(size)
    if len(data) != size:
        raise ValueError("truncated Safetensors header")
    return data


def _nbytes(dtype: str, shape: list[int], max_bytes: int = MAX_SYNTHETIC_TENSOR_BYTES) -> int:
    if type(dtype) is not str or dtype not in DTYPE_BYTES:
        raise ValueError(f"unsupported Safetensors dtype: {dtype!r}")
    if (
        type(shape) is not list
        or len(shape) > MAX_TENSOR_RANK
        or any(type(value) is not int or value < 0 for value in shape)
    ):
        raise ValueError("invalid Safetensors shape")
    item_size = DTYPE_BYTES[dtype]
    if type(max_bytes) is not int or max_bytes < 0:
        raise ValueError("invalid Safetensors byte bound")
    max_elements = max_bytes // item_size
    elements = 1
    for value in shape:
        if value > max_elements or (value and elements > max_elements // value):
            raise ValueError("Safetensors shape exceeds source byte bound")
        elements *= value
    return elements * item_size


def extract_header(handle, total_size: int, source: dict) -> dict:
    """Extract every header entry and validate its real file range."""
    if type(total_size) is not int or total_size < 8 or type(source) is not dict:
        raise ValueError("invalid Safetensors source")
    handle.seek(0)
    prefix = _read_exact(handle, 8)
    header_size = struct.unpack("<Q", prefix)[0]
    if not 0 < header_size <= MAX_HEADER_SIZE:
        raise ValueError(f"invalid Safetensors header size: {header_size}")
    if header_size > total_size - 8:
        raise ValueError("Safetensors header extends past source end")
    header_bytes = _read_exact(handle, header_size)
    if header_bytes[:1] != b"{":
        raise ValueError("Safetensors header must begin with '{'")
    try:
        raw = json.loads(header_bytes.decode("utf-8"), object_pairs_hook=_unique_object)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError("invalid Safetensors JSON header") from error
    if type(raw) is not dict:
        raise ValueError("Safetensors header must be a JSON object")

    metadata = raw.get("__metadata__", {})
    if type(metadata) is not dict or any(
        type(key) is not str or type(value) is not str for key, value in metadata.items()
    ):
        raise ValueError("Safetensors __metadata__ must contain string pairs")

    data_start = 8 + header_size
    data_size = total_size - data_start
    tensors = {}
    ranges = []
    for name, descriptor in raw.items():
        if name == "__metadata__":
            continue
        if type(name) is not str or not name or "\0" in name:
            raise ValueError("invalid Safetensors tensor name")
        if type(descriptor) is not dict or set(descriptor) != {"dtype", "shape", "data_offsets"}:
            raise ValueError(f"invalid descriptor: {name}")
        dtype, shape, offsets = descriptor["dtype"], descriptor["shape"], descriptor["data_offsets"]
        size = _nbytes(dtype, shape, data_size)
        if (
            type(offsets) is not list
            or len(offsets) != 2
            or any(type(value) is not int for value in offsets)
        ):
            raise ValueError(f"invalid offsets: {name}")
        start, end = offsets
        if not 0 <= start <= end <= data_size:
            raise ValueError(f"out-of-bounds offsets: {name}")
        if end - start != size:
            raise ValueError(f"byte length mismatch: {name}")
        tensors[name] = {
            "dtype": dtype,
            "shape": list(shape),
            "data_offsets": list(offsets),
            "file_offsets": [data_start + start, data_start + end],
            "nbytes": size,
        }
        ranges.append((start, end, name))

    cursor = 0
    for start, end, name in sorted(ranges):
        if start != cursor:
            problem = "overlap" if start < cursor else "hole"
            raise ValueError(f"tensor map contains a {problem}: {name}")
        cursor = end
    if cursor != data_size:
        raise ValueError("Safetensors source has trailing unindexed payload")

    return {
        "schema": "minimax-h3-safetensors-header-v1",
        "source": copy.deepcopy(source),
        "header": {
            "size": header_size,
            "sha256": hashlib.sha256(prefix + header_bytes).hexdigest(),
            "data_start": data_start,
            "payload_size": data_size,
            "limit": MAX_HEADER_SIZE,
        },
        "metadata": copy.deepcopy(metadata),
        "tensors": tensors,
    }


def _identity(path: str, info: os.stat_result) -> dict:
    return {
        "kind": "regular-file",
        "path": path,
        "device": info.st_dev,
        "inode": info.st_ino,
        "size": info.st_size,
        "mtime_ns": info.st_mtime_ns,
    }


def read_checkpoint(path: str | os.PathLike[str]) -> dict:
    """Open one stable regular file and read only its length prefix and header."""
    path_string = os.fspath(path)
    if not isinstance(path_string, str):
        raise TypeError("checkpoint path must resolve to str")
    path_string = os.path.abspath(path_string)
    flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0)
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    elif stat.S_ISLNK(os.lstat(path_string).st_mode):
        raise ValueError("checkpoint source must not be a symlink")
    fd = os.open(path_string, flags)
    try:
        before = os.fstat(fd)
        if not stat.S_ISREG(before.st_mode):
            raise ValueError("checkpoint source is not a regular file")
        source = _identity(path_string, before)
        handle = os.fdopen(fd, "rb", buffering=0, closefd=False)
        try:
            manifest = extract_header(handle, before.st_size, source)
        finally:
            handle.close()
        if _identity(path_string, os.fstat(fd)) != source:
            raise ValueError("checkpoint source changed while reading its header")
        return manifest
    finally:
        os.close(fd)


def _projection_entries(prefix: str) -> dict[str, tuple[str, str]]:
    entries = {}
    for block in range(BLOCKS):
        for name, (_, split) in PROJECTIONS.items():
            weight = f"{prefix}blocks.{block}.{name}.weight"
            entries[weight] = (split, "weight")
            entries[f"{weight}_scale"] = (split, "scale")
    return entries


def _checkpoint_prefix(tensors: dict) -> str:
    suffix = "blocks.0.attn.qkv_proj.weight"
    candidates = {name[:-len(suffix)] for name in tensors if name.endswith(suffix)}
    matches = [prefix for prefix in candidates if set(_projection_entries(prefix)) <= set(tensors)]
    if len(matches) != 1:
        raise ValueError("checkpoint must contain exactly one complete 50-block H3 projection set")
    return matches[0]


def _validate_projection_tensors(tensors: dict, prefix: str) -> None:
    for block in range(BLOCKS):
        for name, (shape, _) in PROJECTIONS.items():
            weight = f"{prefix}blocks.{block}.{name}.weight"
            scale = f"{weight}_scale"
            expected = ((weight, "I8", list(shape)), (scale, "F32", [shape[0], 1]))
            for key, dtype, tensor_shape in expected:
                entry = tensors[key]
                if entry["dtype"] != dtype or entry["shape"] != tensor_shape:
                    raise ValueError(f"projection dtype/shape mismatch: {key}")


def _quantization_gate(manifest: dict, prefix: str) -> dict:
    metadata = manifest["metadata"]
    tensors = manifest["tensors"]
    raw_quant = metadata.get("_quantization_metadata")
    comfy_quant = [name for name in tensors if name.endswith(".comfy_quant")]
    if raw_quant is not None and comfy_quant:
        raise ValueError("mixed _quantization_metadata/comfy_quant sources are unsupported")
    if raw_quant is None:
        if not comfy_quant:
            raise ValueError("checkpoint has no ComfyUI quantization metadata")
        if any(tensors[name]["dtype"] != "U8" or len(tensors[name]["shape"]) != 1 for name in comfy_quant):
            raise ValueError("comfy_quant tensors must be one-dimensional U8")
        return {
            "source": "comfy_quant",
            "entries": len(comfy_quant),
            "projection_metadata_validated": False,
            "no_go": "comfy_quant JSON is payload data and was not read by this header-only gate",
        }

    try:
        quant = json.loads(raw_quant, object_pairs_hook=_unique_object)
    except json.JSONDecodeError as error:
        raise ValueError("invalid _quantization_metadata JSON") from error
    if type(quant) is not dict or type(quant.get("layers")) is not dict:
        raise ValueError("_quantization_metadata.layers must be an object")
    layers = quant["layers"]
    for block in range(BLOCKS):
        for name in PROJECTIONS:
            layer = f"{prefix}blocks.{block}.{name}"
            config = layers.get(layer)
            if type(config) is not dict:
                raise ValueError(f"missing projection quantization metadata: {layer}")
            params = config.get("params", {})
            if type(params) is not dict:
                raise ValueError(f"invalid projection quantization params: {layer}")
            convrot = config.get("convrot", params.get("convrot", False))
            group = config.get("convrot_groupsize", params.get("convrot_groupsize", GROUP))
            full_precision = config.get(
                "full_precision_matrix_mult",
                params.get("full_precision_matrix_mult", False),
            )
            if (
                config.get("format") != "int8_tensorwise"
                or convrot is not True
                or type(group) is not int
                or group != GROUP
                or full_precision is not False
            ):
                raise ValueError(f"unsupported projection quantization metadata: {layer}")
    return {
        "source": "_quantization_metadata",
        "entries": len(layers),
        "projection_metadata_validated": True,
    }


def plan(manifest: dict) -> dict:
    """Classify every payload byte, while keeping runtime unconditionally closed."""
    if manifest.get("schema") != "minimax-h3-safetensors-header-v1":
        raise ValueError("unsupported manifest schema")
    tensors = manifest.get("tensors")
    if type(tensors) is not dict:
        raise ValueError("missing tensor descriptors")
    prefix = _checkpoint_prefix(tensors)
    _validate_projection_tensors(tensors, prefix)
    quantization = _quantization_gate(manifest, prefix)
    projection_entries = _projection_entries(prefix)
    block_pattern = re.compile(rf"^{re.escape(prefix)}blocks\.(\d+)\.")
    classes = {}
    totals = {
        "checkpoint_payload": 0,
        "projection_sharded": 0,
        "per_block_replicated": 0,
        "rank0_only": 0,
        "rank0_resident": 0,
        "rank1_resident": 0,
    }
    unexpected_blocks = set()
    for name, entry in tensors.items():
        size = entry["nbytes"]
        totals["checkpoint_payload"] += size
        projection = projection_entries.get(name)
        match = block_pattern.match(name)
        if projection is not None:
            split, kind = projection
            if kind == "scale" and split == "column":
                rank_bytes = [size, size]
                policy = "replicate-row-scale"
            else:
                if size % 2:
                    raise ValueError(f"projection cannot split evenly: {name}")
                rank_bytes = [size // 2, size // 2]
                policy = f"{split}-split"
            category = "projection-sharded"
            totals["projection_sharded"] += size
        elif match and int(match.group(1)) < BLOCKS:
            category, policy, rank_bytes = "per-block-replicated", "replicate", [size, size]
            totals["per_block_replicated"] += size
        else:
            category, policy, rank_bytes = "rank0-only", "rank0", [size, 0]
            totals["rank0_only"] += size
            if match:
                unexpected_blocks.add(int(match.group(1)))
        totals["rank0_resident"] += rank_bytes[0]
        totals["rank1_resident"] += rank_bytes[1]
        classes[name] = {"class": category, "policy": policy, "rank_bytes": rank_bytes}

    if sum(totals[key] for key in ("projection_sharded", "per_block_replicated", "rank0_only")) != totals["checkpoint_payload"]:
        raise AssertionError("size classification lost checkpoint bytes")
    reasons = ["complete non-projection H3 tensor allowlist is not sealed"]
    if unexpected_blocks:
        reasons.append(f"unexpected block indices: {sorted(unexpected_blocks)}")
    if "no_go" in quantization:
        reasons.append(quantization["no_go"])
    return {
        "status": "NO-GO",
        "runtime_allowed": False,
        "reasons": reasons,
        "topology": {"blocks": BLOCKS, **TOPOLOGY},
        "checkpoint_prefix": prefix,
        "provenance": {
            "source": copy.deepcopy(manifest["source"]),
            "header_sha256": manifest["header"]["sha256"],
            "header_limit": MAX_HEADER_SIZE,
        },
        "quantization": quantization,
        "allowlist": {"complete": False, "projection_entries_validated": BLOCKS * len(PROJECTIONS) * 2},
        "classes": classes,
        "bytes": totals,
        "collectives_per_forward": BLOCKS * 2,
    }


def _add_tensor(raw: dict, name: str, dtype: str, shape: tuple[int, ...], offset: int) -> int:
    size = _nbytes(dtype, list(shape))
    raw[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [offset, offset + size]}
    return offset + size


def _synthetic_raw() -> tuple[dict, int]:
    raw, layers, offset = {}, {}, 0
    for block in range(BLOCKS):
        for name, (shape, _) in PROJECTIONS.items():
            weight = f"blocks.{block}.{name}.weight"
            offset = _add_tensor(raw, weight, "I8", shape, offset)
            offset = _add_tensor(raw, f"{weight}_scale", "F32", (shape[0], 1), offset)
            layers[weight.removesuffix(".weight")] = {
                "format": "int8_tensorwise",
                "convrot": True,
                "convrot_groupsize": GROUP,
            }
        offset = _add_tensor(raw, f"blocks.{block}.norm1.weight", "BF16", (5376,), offset)
    offset = _add_tensor(raw, "adaln_t_table", "F32", (1025, 8), offset)
    raw["__metadata__"] = {
        "format": "pt",
        "_quantization_metadata": json.dumps({"layers": layers}, separators=(",", ":")),
    }
    return raw, offset


def _bytesio_manifest(raw: dict, payload_size: int) -> dict:
    header = json.dumps(raw, separators=(",", ":")).encode("utf-8")
    header += b" " * (-len(header) % 8)
    prefix = struct.pack("<Q", len(header))
    return extract_header(
        io.BytesIO(prefix + header),
        len(prefix) + len(header) + payload_size,
        {"kind": "synthetic", "name": "BytesIO", "size": len(prefix) + len(header) + payload_size},
    )


def _must_reject(raw: dict, payload_size: int, message: str) -> None:
    try:
        plan(_bytesio_manifest(raw, payload_size))
    except ValueError:
        return
    raise AssertionError(message)


def _must_reject_manifest(manifest: dict, message: str) -> None:
    try:
        plan(manifest)
    except ValueError:
        return
    raise AssertionError(message)


def self_check() -> None:
    raw, payload_size = _synthetic_raw()
    manifest = _bytesio_manifest(raw, payload_size)
    result = plan(manifest)
    assert result["status"] == "NO-GO" and not result["runtime_allowed"]
    assert result["allowlist"] == {"complete": False, "projection_entries_validated": 400}
    assert result["collectives_per_forward"] == 100
    assert len(manifest["tensors"]) == len(raw) - 1
    assert result["bytes"]["checkpoint_payload"] == manifest["header"]["payload_size"]
    assert sum(result["bytes"][key] for key in ("projection_sharded", "per_block_replicated", "rank0_only")) == payload_size
    first = manifest["tensors"]["blocks.0.attn.qkv_proj.weight"]
    assert first["file_offsets"][0] == manifest["header"]["data_start"]
    assert result["classes"]["blocks.0.attn.out_proj.weight_scale"]["rank_bytes"] == [21504, 21504]
    assert result["classes"]["blocks.0.norm1.weight"]["class"] == "per-block-replicated"
    assert result["classes"]["adaln_t_table"]["class"] == "rank0-only"

    missing = copy.deepcopy(manifest)
    missing["tensors"].pop("blocks.49.mlp.fc2.weight")
    _must_reject_manifest(missing, "missing projection accepted")
    wrong_shape = copy.deepcopy(manifest)
    wrong_shape["tensors"]["blocks.0.attn.qkv_proj.weight"]["shape"] = [1, 1]
    _must_reject_manifest(wrong_shape, "wrong projection shape accepted")
    overlap = copy.deepcopy(raw)
    overlap["blocks.0.attn.qkv_proj.weight_scale"]["data_offsets"][0] -= 1
    _must_reject(overlap, payload_size, "overlap accepted")
    wrong_quant = copy.deepcopy(raw)
    quant = json.loads(wrong_quant["__metadata__"]["_quantization_metadata"])
    quant["layers"]["blocks.0.mlp.fc2"]["convrot_groupsize"] = 128
    wrong_quant["__metadata__"]["_quantization_metadata"] = json.dumps(quant)
    _must_reject(wrong_quant, payload_size, "wrong ConvRot group accepted")
    full_precision = copy.deepcopy(raw)
    quant = json.loads(full_precision["__metadata__"]["_quantization_metadata"])
    quant["layers"]["blocks.0.attn.qkv_proj"]["full_precision_matrix_mult"] = True
    full_precision["__metadata__"]["_quantization_metadata"] = json.dumps(quant)
    _must_reject(full_precision, payload_size, "full-precision projection accepted")

    try:
        _nbytes("U8", [1 << 100_000], 1)
    except ValueError:
        pass
    else:
        raise AssertionError("computationally amplified shape accepted")

    comfy_raw = copy.deepcopy(raw)
    comfy_raw["__metadata__"].pop("_quantization_metadata")
    comfy_size = _add_tensor(
        comfy_raw, "blocks.0.attn.qkv_proj.comfy_quant", "U8", (3,), payload_size
    )
    comfy_result = plan(_bytesio_manifest(comfy_raw, comfy_size))
    assert comfy_result["quantization"]["source"] == "comfy_quant"
    assert not comfy_result["quantization"]["projection_metadata_validated"]
    assert "payload data" in comfy_result["reasons"][1]

    duplicate_quant = copy.deepcopy(raw)
    duplicate_quant["__metadata__"]["_quantization_metadata"] = (
        '{"layers":{"x":{"format":"int8_tensorwise","format":"bad"}}}'
    )
    _must_reject(duplicate_quant, payload_size, "duplicate quantization key accepted")

    duplicate = b'{"x":{"dtype":"U8","shape":[0],"data_offsets":[0,0]},"x":{"dtype":"U8","shape":[0],"data_offsets":[0,0]}}'
    duplicate += b" " * (-len(duplicate) % 8)
    try:
        extract_header(io.BytesIO(struct.pack("<Q", len(duplicate)) + duplicate), 8 + len(duplicate), {"kind": "synthetic"})
    except ValueError:
        pass
    else:
        raise AssertionError("duplicate header key accepted")

    with tempfile.TemporaryDirectory() as directory:
        target = os.path.join(directory, "checkpoint")
        link = os.path.join(directory, "checkpoint-link")
        with open(target, "wb") as output:
            output.write(b"not-a-safetensors")
        os.symlink(target, link)
        try:
            read_checkpoint(link)
        except (OSError, ValueError):
            pass
        else:
            raise AssertionError("symlink checkpoint source accepted")

    called = False
    def forbidden_reader(_path):
        nonlocal called
        called = True
        raise AssertionError("runtime refusal opened a checkpoint")
    assert cli(["--runtime", "--checkpoint", "/not-opened"], reader=forbidden_reader, stdout=io.StringIO(), stderr=io.StringIO()) == 78
    assert not called
    print("PASS: full Safetensors header/ranges/provenance/classes/accounting; H3 runtime NO-GO")


def cli(argv: list[str], *, reader=read_checkpoint, stdout=sys.stdout, stderr=sys.stderr) -> int:
    if _runtime_requested(argv):
        stderr.write("REFUSED: MiniMax H3 TP runtime is not implemented\n")
        return 78
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint")
    parser.add_argument("--emit-plan", action="store_true")
    args = parser.parse_args(argv)
    if not args.checkpoint:
        self_check()
        return 0
    result = plan(reader(args.checkpoint))
    if args.emit_plan:
        print(json.dumps(result, sort_keys=True), file=stdout)
    else:
        print("PASS: complete header classified; runtime NO-GO (allowlist unsealed)", file=stdout)
    return 0


if __name__ == "__main__":
    raise SystemExit(cli(sys.argv[1:]))
