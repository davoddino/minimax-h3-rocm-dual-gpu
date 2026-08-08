#!/usr/bin/env python3
"""Stdlib-only exact H3 ConvRot slice plan; never opens a checkpoint or GPU."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import stat
import sys

from minimax_h3_tp_loader_build_only import BLOCKS, GROUP, PROJECTIONS, TOPOLOGY, plan as validate_manifest


DTYPES = {"weight": ("I8", 1), "scale": ("F32", 4)}
AIS_STAGING_BYTES = 64 << 20
READER_HASHES = {
    "backend_cpp": "9b98b760763c5295c6adeb449db96e5464b2cff1edfc3ea5a14848c145dc9aae",
    "extension": "264baf4f65dacbe0a3d2365f7882391b2396b193f27398c6d4f84ae36b14320e",
}

AIS_SCHEMA = (
    "read_file_exact_many_(Tensor(a!)[] destinations, str path, "
    "int[] file_offsets, int source_device, int source_inode, "
    "int source_size, int source_mtime_ns) -> ()"
)


def _reader_plan(
    full_shape: tuple[int, int],
    local_shape: tuple[int, int],
    policy: str,
    segments: list[dict],
    itemsize: int,
) -> dict:
    rows, cols = full_shape
    full_bytes = rows * cols * itemsize
    resident_bytes = local_shape[0] * local_shape[1] * itemsize
    if policy == "replicate-full-scale":
        ranges = [[0, full_bytes]]
        allocations = [list(full_shape)]
        strategy = "exact-direct-base-allocation"
        composition = "none"
        peak_bytes = resident_bytes
    elif policy == "row-segments":
        ranges = []
        allocations = []
        for segment in segments:
            (row_start, row_stop), (col_start, col_stop) = segment["source"]
            if (col_start, col_stop) != (0, cols):
                raise AssertionError("row segment is not a contiguous source span")
            ranges.append([row_start * cols * itemsize, (row_stop - row_start) * cols * itemsize])
            allocations.append([row_stop - row_start, cols])
        strategy = "exact-segment-base-allocations"
        composition = "gpu-cat-dim0-into-final-base-allocation"
        peak_bytes = 2 * resident_bytes
    else:
        # A column rectangle is strided in row-major Safetensors storage. The
        # current exact AIS ABI cannot write tensor views, so the minimum sane
        # implementation reads one full source tensor into owner-local VRAM,
        # compacts the selected columns on that GPU, then releases the source.
        ranges = [[0, full_bytes]]
        allocations = [list(full_shape)]
        strategy = "exact-full-source-base-allocation"
        composition = "gpu-column-narrow-contiguous-into-final-base-allocation"
        peak_bytes = full_bytes + resident_bytes
    return {
        "strategy": strategy,
        "source_byte_ranges_relative_to_tensor": ranges,
        "source_allocation_shapes": allocations,
        "composition": composition,
        "ais_read_bytes": sum(length for _, length in ranges),
        "tensor_allocation_peak_bytes": peak_bytes,
        "ais_staging_bytes": AIS_STAGING_BYTES,
        "peak_gpu_bytes_for_tensor": peak_bytes + AIS_STAGING_BYTES,
        "cpu_payload_bytes": 0,
    }


def _row_ranges(name: str, rank: int) -> tuple[tuple[int, int], ...]:
    if name == "attn.qkv_proj":
        inner = TOPOLOGY["heads"] * TOPOLOGY["head_dim"]
        half = inner // 2
        return tuple((base + rank * half, base + (rank + 1) * half) for base in (0, inner, 2 * inner))
    if name == "mlp.fc1":
        ffn, half = TOPOLOGY["ffn"], TOPOLOGY["ffn"] // 2
        return ((rank * half, (rank + 1) * half), (ffn + rank * half, ffn + (rank + 1) * half))
    raise ValueError(f"no row plan for {name}")


def tensor_plan(name: str, kind: str, rank: int) -> dict:
    if name not in PROJECTIONS or kind not in DTYPES or rank not in (0, 1):
        raise ValueError("unsupported H3 projection slice request")
    (rows, cols), split = PROJECTIONS[name]
    dtype, itemsize = DTYPES[kind]
    full_shape = (rows, cols) if kind == "weight" else (rows, 1)
    segments = []

    if kind == "scale" and split == "column":
        local_shape = full_shape
        segments.append({"source": [[0, rows], [0, 1]], "destination": [[0, rows], [0, 1]]})
        policy = "replicate-full-scale"
    elif split == "row":
        ranges = _row_ranges(name, rank)
        local_rows = sum(stop - start for start, stop in ranges)
        local_shape = (local_rows, full_shape[1])
        cursor = 0
        for start, stop in ranges:
            length = stop - start
            segments.append({
                "source": [[start, stop], [0, full_shape[1]]],
                "destination": [[cursor, cursor + length], [0, full_shape[1]]],
            })
            cursor += length
        policy = "row-segments"
    else:
        half = cols // 2
        start, stop = rank * half, (rank + 1) * half
        local_shape = (rows, half)
        segments.append({"source": [[0, rows], [start, stop]], "destination": [[0, rows], [0, half]]})
        policy = "column-rectangle"

    elements = local_shape[0] * local_shape[1]
    return {
        "projection": name,
        "kind": kind,
        "rank": rank,
        "dtype": dtype,
        "full_shape": list(full_shape),
        "local_shape": list(local_shape),
        "policy": policy,
        "segments": segments,
        "reader": _reader_plan(full_shape, local_shape, policy, segments, itemsize),
        "resident_bytes": elements * itemsize,
    }


def bind_manifest(manifest: dict) -> dict:
    """Bind validated projection slices to absolute source-file offsets."""
    validated = validate_manifest(manifest)
    prefix = validated["checkpoint_prefix"]
    tensors = manifest["tensors"]
    bound = []
    for block in range(BLOCKS):
        for rank in (0, 1):
            for projection in PROJECTIONS:
                for kind in DTYPES:
                    suffix = ".weight" if kind == "weight" else ".weight_scale"
                    source_name = f"{prefix}blocks.{block}.{projection}{suffix}"
                    source = tensors[source_name]
                    item = tensor_plan(projection, kind, rank)
                    start, stop = source["file_offsets"]
                    absolute = []
                    for relative, length in item["reader"]["source_byte_ranges_relative_to_tensor"]:
                        offset = start + relative
                        if not start <= offset < stop or length <= 0 or offset + length > stop:
                            raise ValueError(f"slice escapes source tensor: {source_name}")
                        absolute.append([offset, length])
                    bound.append({
                        "block": block,
                        "rank": rank,
                        "source_name": source_name,
                        "source_file_offsets": [start, stop],
                        "ais_file_ranges": absolute,
                        "tensor": item,
                    })
    return {
        "status": "BUILD-ONLY",
        "runtime_allowed": False,
        "source": manifest["source"],
        "header_sha256": manifest["header"]["sha256"],
        "checkpoint_prefix": prefix,
        "entries": bound,
    }


def verify_reader_pin(backend_path: str, extension_path: str) -> dict:
    evidence = {}
    for name, path, expected in (
        ("backend_cpp", backend_path, READER_HASHES["backend_cpp"]),
        ("extension", extension_path, READER_HASHES["extension"]),
    ):
        info = os.lstat(path)
        if stat.S_ISLNK(info.st_mode) or not stat.S_ISREG(info.st_mode):
            raise ValueError(f"reader pin is not a regular non-symlink file: {path}")
        with open(path, "rb") as source:
            data = source.read()
        actual = hashlib.sha256(data).hexdigest()
        if actual != expected:
            raise ValueError(f"reader {name} sha256 {actual}, expected {expected}")
        evidence[name] = {"path": os.path.realpath(path), "sha256": actual, "size": len(data)}
        if name == "backend_cpp":
            if b"read_file_exact_many_(Tensor(a!)[] destinations" not in data:
                raise ValueError("reader schema missing from backend source")
        elif AIS_SCHEMA.encode() not in data:
            raise ValueError("reader schema missing from compiled extension")
    evidence["schema"] = AIS_SCHEMA
    evidence["status"] = "STATIC-PIN-VERIFIED; EXTENSION NOT LOADED"
    return evidence


def build_plan(reader_evidence: dict | None = None) -> dict:
    tensors = [tensor_plan(name, kind, rank) for rank in (0, 1) for name in PROJECTIONS for kind in DTYPES]
    rank_bytes = [sum(item["resident_bytes"] for item in tensors if item["rank"] == rank) for rank in (0, 1)]
    rank_read_bytes = [sum(item["reader"]["ais_read_bytes"] for item in tensors if item["rank"] == rank) for rank in (0, 1)]
    return {
        "schema": "minimax-h3-convrot-direct-slice-plan-v3",
        "status": "BUILD-ONLY",
        "runtime_allowed": False,
        "reader_contract": {
            "status": "SELECTED-BUILD-ONLY; H3 RUNTIME REMAINS NO-GO",
            "selected": {
                "api": "torch.ops.kilo48.read_file_exact_many_",
                "schema": AIS_SCHEMA,
                "targets": ["cuda:0", "cuda:1"],
                "payload_route": "O_DIRECT -> HSA AIS -> 64MiB owner-local GPU staging -> owner-local CUDA allocation",
                "staging_bytes_per_target": AIS_STAGING_BYTES,
                "source_lifecycle": [
                    "open one O_RDONLY|O_CLOEXEC|O_NOFOLLOW descriptor",
                    "parse the bounded Safetensors header with pread from that descriptor",
                    "retain it and pass /proc/self/fd/<fd> plus its fstat device/inode/size/mtime_ns",
                    "revalidate the retained descriptor after every synchronous exact-many acknowledgement",
                    "close only after every source allocation and GPU composition completed",
                ],
                "destination_invariants": [
                    "physical owner-local cuda:0 or cuda:1",
                    "contiguous complete base allocation with storage_offset==0",
                    "nonempty, no conjugate/negative bits, requires_grad==False",
                ],
                "implementation_pin": {
                    "package": "torch-kilo48 0.0.1",
                    "torch": "2.12.0+rocm7.14.0",
                    "backend_cpp_sha256": READER_HASHES["backend_cpp"],
                    "extension_sha256": READER_HASHES["extension"],
                    "static_evidence": reader_evidence,
                    "runtime_import_tested": False,
                },
            },
            "rejected": [
                {
                    "api": "safetensors._safe_open_handle",
                    "reason": "0.8.0 reopens handle.name, is not descriptor-bound, and mmap get_slice is host-mapped rather than AIS-to-VRAM",
                },
                {
                    "api": "safetensors get_tensor / backend=pread",
                    "reason": "materializes a full CPU or pinned-host source tensor before CUDA transfer",
                },
                {
                    "api": "stock Comfy load_torch_file",
                    "reason": "passes device.type, loses the physical GPU index, and builds a CPU state dict",
                },
            ],
        },
        "rank_projection_bytes_per_block": rank_bytes,
        "rank_projection_bytes_50_blocks": [value * 50 for value in rank_bytes],
        "rank_ais_read_bytes_per_block": rank_read_bytes,
        "rank_ais_read_bytes_50_blocks": [value * 50 for value in rank_read_bytes],
        "tensors": tensors,
    }


def _rectangles_cover(shape: list[int], segments: list[dict], field: str) -> None:
    rows, cols = shape
    by_row = [[] for _ in range(rows)]
    for segment in segments:
        (r0, r1), (c0, c1) = segment[field]
        if not (0 <= r0 < r1 <= rows and 0 <= c0 < c1 <= cols):
            raise AssertionError(f"out-of-range {field} rectangle")
        for row in range(r0, r1):
            by_row[row].append((c0, c1))
    for intervals in by_row:
        cursor = 0
        for start, stop in sorted(intervals):
            if start != cursor:
                raise AssertionError(f"{field} rectangles overlap or leave a hole")
            cursor = stop
        if cursor != cols:
            raise AssertionError(f"{field} rectangles overlap or leave a hole")


def self_check() -> None:
    plan = build_plan()
    tensors = plan["tensors"]
    selected = plan["reader_contract"]["selected"]
    assert selected["api"] == "torch.ops.kilo48.read_file_exact_many_"
    assert selected["schema"] == AIS_SCHEMA
    assert any(item["api"] == "safetensors._safe_open_handle" for item in plan["reader_contract"]["rejected"])
    for item in tensors:
        _rectangles_cover(item["local_shape"], item["segments"], "destination")
        reader = item["reader"]
        assert reader["cpu_payload_bytes"] == 0
        assert reader["ais_staging_bytes"] == AIS_STAGING_BYTES
        assert reader["peak_gpu_bytes_for_tensor"] == reader["tensor_allocation_peak_bytes"] + AIS_STAGING_BYTES
        full_bytes = item["full_shape"][0] * item["full_shape"][1] * DTYPES[item["kind"]][1]
        for offset, length in reader["source_byte_ranges_relative_to_tensor"]:
            assert 0 <= offset < full_bytes and 0 < length <= full_bytes - offset
        if item["policy"] == "row-segments":
            assert reader["ais_read_bytes"] == item["resident_bytes"]
            assert reader["tensor_allocation_peak_bytes"] == 2 * item["resident_bytes"]
        elif item["policy"] == "column-rectangle":
            assert reader["ais_read_bytes"] == full_bytes
            assert reader["tensor_allocation_peak_bytes"] == full_bytes + item["resident_bytes"]
        else:
            assert reader["ais_read_bytes"] == item["resident_bytes"]
            assert reader["tensor_allocation_peak_bytes"] == item["resident_bytes"]
        if item["kind"] == "weight":
            for segment in item["segments"]:
                start, stop = segment["source"][1]
                assert start % GROUP == 0 and stop % GROUP == 0

    for name, (shape, split) in PROJECTIONS.items():
        weights = [item for item in tensors if item["projection"] == name and item["kind"] == "weight"]
        _rectangles_cover(list(shape), [segment for item in weights for segment in item["segments"]], "source")
        assert all(item["resident_bytes"] == shape[0] * shape[1] // 2 for item in weights)
        scales = [item for item in tensors if item["projection"] == name and item["kind"] == "scale"]
        expected = shape[0] * 4 * (1 if split == "column" else 0.5)
        assert all(item["resident_bytes"] == expected for item in scales)

    qkv0 = tensor_plan("attn.qkv_proj", "weight", 0)
    qkv1 = tensor_plan("attn.qkv_proj", "weight", 1)
    assert [part["source"][0] for part in qkv0["segments"]] == [[0, 3584], [7168, 10752], [14336, 17920]]
    assert [part["source"][0] for part in qkv1["segments"]] == [[3584, 7168], [10752, 14336], [17920, 21504]]
    assert [part["source"][0] for part in tensor_plan("mlp.fc1", "weight", 0)["segments"]] == [[0, 7168], [14336, 21504]]
    assert [part["source"][0] for part in tensor_plan("mlp.fc1", "weight", 1)["segments"]] == [[7168, 14336], [21504, 28672]]
    assert tensor_plan("attn.out_proj", "weight", 0)["segments"][0]["source"][1] == [0, 3584]
    assert tensor_plan("attn.out_proj", "weight", 1)["segments"][0]["source"][1] == [3584, 7168]
    assert tensor_plan("mlp.fc2", "weight", 0)["segments"][0]["source"][1] == [0, 7168]
    assert tensor_plan("mlp.fc2", "weight", 1)["segments"][0]["source"][1] == [7168, 14336]
    assert plan["rank_projection_bytes_per_block"] == [192_819_200, 192_819_200]
    assert plan["rank_ais_read_bytes_per_block"] == [250_621_952, 250_621_952]

    from minimax_h3_tp_loader_build_only import _bytesio_manifest, _synthetic_raw
    raw, payload_size = _synthetic_raw()
    manifest = _bytesio_manifest(raw, payload_size)
    binding = bind_manifest(manifest)
    assert len(binding["entries"]) == BLOCKS * 2 * len(PROJECTIONS) * len(DTYPES)
    for entry in binding["entries"]:
        start, stop = entry["source_file_offsets"]
        assert all(start <= offset < stop and offset + length <= stop
                   for offset, length in entry["ais_file_ranges"])
    print("PASS: exact H3 slice/AIS plans, provenance contract, coverage, alignment and byte accounting; runtime NO-GO")


def main(argv: list[str]) -> int:
    if "--runtime" in argv:
        print("REFUSED: this is a build-only slice plan; no checkpoint/GPU path exists", file=sys.stderr)
        return 78
    parser = argparse.ArgumentParser()
    parser.add_argument("--emit-plan", action="store_true")
    parser.add_argument("--backend-cpp")
    parser.add_argument("--extension")
    args = parser.parse_args(argv)
    if bool(args.backend_cpp) != bool(args.extension):
        parser.error("--backend-cpp and --extension must be supplied together")
    self_check()
    evidence = verify_reader_pin(args.backend_cpp, args.extension) if args.backend_cpp else None
    if args.emit_plan:
        print(json.dumps(build_plan(evidence), sort_keys=True))
    elif evidence:
        print(json.dumps(evidence, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
