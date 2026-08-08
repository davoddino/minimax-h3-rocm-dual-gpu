#!/usr/bin/env python3
"""Seal the one authorized FL2VA INT8 ConvRot checkpoint without Torch/GPU."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import stat
import sys

import minimax_h3_tp_loader_build_only as header_gate


EXPECTED_SIZE = 20_970_379_616
EXPECTED_FILE_SHA256 = "e889202c41dafb67b10d67b97f0d8541508036a6090af23425a5c2615d03c47a"
EXPECTED_HEADER_SHA256 = "8232b3c428e54591c286b5eee3eaba840f03d2cd2cb359ec09dd2558974ddc74"
EXPECTED_DESCRIPTOR_SHA256 = "ed73e200dc3d26eba17addfd542b1fcb6466fbf5fce4c16ca9c635aacdfc0022"
EXPECTED_NONPROJECTION_SHA256 = "de0719a773df0bd841f9327daa7b988cff0cfbdd16d3cfa6379f9eba76584fba"
EXPECTED_TENSORS = 932
EXPECTED_NONPROJECTION_TENSORS = 332
EXPECTED_MARKERS = 200
EXPECTED_MARKER_BYTES = 14_400
MAX_MARKER_BYTES = 256


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def canonical_descriptors(tensors: dict) -> bytes:
    descriptors = {
        name: {
            "dtype": entry["dtype"],
            "shape": entry["shape"],
            "data_offsets": entry["data_offsets"],
        }
        for name, entry in tensors.items()
    }
    return json.dumps(
        descriptors, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode()


def projection_names() -> tuple[set[str], set[str]]:
    payload = set()
    markers = set()
    for block in range(header_gate.BLOCKS):
        for projection in header_gate.PROJECTIONS:
            base = f"blocks.{block}.{projection}"
            payload.update((f"{base}.weight", f"{base}.weight_scale"))
            markers.add(f"{base}.comfy_quant")
    return payload, markers


def full_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb", buffering=0) as source:
        for chunk in iter(lambda: source.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def seal(path: Path, *, hash_payload: bool = True) -> dict:
    manifest = header_gate.read_checkpoint(path)
    source = manifest["source"]
    tensors = manifest["tensors"]
    require(source["size"] == EXPECTED_SIZE, "FL2VA file size changed")
    require(manifest["header"]["sha256"] == EXPECTED_HEADER_SHA256, "FL2VA header changed")
    require(len(tensors) == EXPECTED_TENSORS, "FL2VA tensor count changed")
    require(
        hashlib.sha256(canonical_descriptors(tensors)).hexdigest()
        == EXPECTED_DESCRIPTOR_SHA256,
        "FL2VA descriptor allowlist changed",
    )

    projection_payload, expected_markers = projection_names()
    require(projection_payload <= set(tensors), "FL2VA projection payload is incomplete")
    require(expected_markers <= set(tensors), "FL2VA ConvRot marker set is incomplete")
    nonprojection = {name: entry for name, entry in tensors.items()
                     if name not in projection_payload and name not in expected_markers}
    require(len(nonprojection) == EXPECTED_NONPROJECTION_TENSORS,
            "FL2VA non-projection tensor count changed")
    require(
        hashlib.sha256(canonical_descriptors(nonprojection)).hexdigest()
        == EXPECTED_NONPROJECTION_SHA256,
        "FL2VA non-projection allowlist changed",
    )

    flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0)
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    fd = os.open(path, flags)
    marker_bytes = 0
    try:
        before = os.fstat(fd)
        require(stat.S_ISREG(before.st_mode), "FL2VA checkpoint is not a regular file")
        for name in sorted(expected_markers):
            entry = tensors[name]
            size = entry["nbytes"]
            require(entry["dtype"] == "U8" and entry["shape"] == [size]
                    and 0 < size <= MAX_MARKER_BYTES,
                    f"invalid ConvRot marker descriptor: {name}")
            start = entry["file_offsets"][0]
            payload = os.pread(fd, size, start)
            require(len(payload) == size, f"short ConvRot marker read: {name}")
            try:
                config = json.loads(payload.decode(), object_pairs_hook=header_gate._unique_object)
            except (UnicodeError, json.JSONDecodeError) as error:
                raise ValueError(f"invalid ConvRot marker JSON: {name}") from error
            require(config == {
                "convrot": True,
                "convrot_groupsize": 256,
                "format": "int8_tensorwise",
            }, f"unsupported ConvRot marker: {name}")
            marker_bytes += size
        after = os.fstat(fd)
        require((before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns)
                == (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns),
                "FL2VA checkpoint changed during marker sealing")
    finally:
        os.close(fd)
    require(marker_bytes == EXPECTED_MARKER_BYTES, "FL2VA marker byte total changed")

    file_hash = full_sha256(path) if hash_payload else None
    if file_hash is not None:
        require(file_hash == EXPECTED_FILE_SHA256, "FL2VA full-file SHA-256 changed")
    return {
        "schema": "minimax-h3-authorized-dit-seal-v1",
        "status": "PASS-build-only",
        "runtime_allowed": False,
        "source_size": source["size"],
        "file_sha256": file_hash or EXPECTED_FILE_SHA256,
        "file_hash_verified": file_hash is not None,
        "header_sha256": manifest["header"]["sha256"],
        "descriptor_sha256": EXPECTED_DESCRIPTOR_SHA256,
        "tensor_count": len(tensors),
        "nonprojection_count": len(nonprojection),
        "nonprojection_descriptor_sha256": EXPECTED_NONPROJECTION_SHA256,
        "convrot_markers": len(expected_markers),
        "convrot_marker_bytes": marker_bytes,
        "topology": {"blocks": header_gate.BLOCKS, **header_gate.TOPOLOGY},
        "remaining_blockers": [
            "direct AIS DiT/encoder/VAE builders",
            "atomic two-owner publication and discard",
            "sample-wide lifecycle and exclusive GPU canary",
        ],
    }


def main(argv: list[str]) -> int:
    if "--runtime" in argv:
        print("REFUSED: checkpoint sealing is CPU-only; H3 runtime remains gated", file=sys.stderr)
        return 78
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--skip-full-hash", action="store_true")
    args = parser.parse_args(argv)
    try:
        result = seal(args.checkpoint.resolve(), hash_payload=not args.skip_full_hash)
    except (OSError, ValueError, TypeError) as error:
        print(f"FAIL CLOSED: {error}", file=sys.stderr)
        return 1
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
