#!/usr/bin/env python3
"""Build two owner-local H3 shards without changing quantization or using a GPU."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import stat
import struct
import sys
import tempfile

import minimax_h3_authorized_dit_seal as authorized
import minimax_h3_direct_slice_plan_build_only as slices
import minimax_h3_tp_loader_build_only as header_gate


SHARD_NAMES = (
    "minimax_h3_fl2va_pruned_int8_convrot.rank0.safetensors",
    "minimax_h3_fl2va_pruned_int8_convrot.rank1.safetensors",
)
PAIR_MANIFEST = "minimax_h3_fl2va_pruned_int8_convrot.tp2.json"
DEFAULT_CHUNK_BYTES = 8 << 20


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _write_exact(fd: int, data: bytes | bytearray | memoryview, offset: int) -> None:
    view = memoryview(data)
    written = 0
    while written < len(view):
        count = os.pwrite(fd, view[written:], offset + written)
        if count <= 0:
            raise OSError("short shard write")
        written += count


def _read_exact(fd: int, size: int, offset: int) -> bytearray:
    data = bytearray(size)
    view = memoryview(data)
    read = 0
    while read < size:
        if hasattr(os, "preadv"):
            count = os.preadv(fd, [view[read:]], offset + read)
        else:
            chunk = os.pread(fd, size - read, offset + read)
            count = len(chunk)
            view[read:read + count] = chunk
        if count <= 0:
            raise ValueError("short checkpoint read")
        read += count
    return data


def _chunks(fd: int, offset: int, length: int, chunk_bytes: int):
    cursor = 0
    while cursor < length:
        size = min(chunk_bytes, length - cursor)
        yield _read_exact(fd, size, offset + cursor)
        cursor += size


def _projection(name: str, prefix: str) -> tuple[str, str] | None:
    if not name.startswith(prefix):
        return None
    body = name[len(prefix):]
    if not body.startswith("blocks."):
        return None
    block, separator, tail = body[len("blocks."):].partition(".")
    if not separator or not block.isdigit() or not 0 <= int(block) < header_gate.BLOCKS:
        return None
    for projection in header_gate.PROJECTIONS:
        stem = f"{projection}.weight"
        for kind, suffix in (("weight", stem), ("scale", f"{stem}_scale")):
            if tail == suffix:
                return projection, kind
    return None


def _output_plan(manifest: dict, rank: int) -> dict:
    require(rank in (0, 1), "rank must be zero or one")
    classified = header_gate.plan(manifest)
    prefix = classified["checkpoint_prefix"]
    raw: dict[str, object] = {"__metadata__": manifest["metadata"]}
    items = {}
    payload_offset = 0
    for name, source in manifest["tensors"].items():
        category = classified["classes"][name]
        if category["rank_bytes"][rank] == 0:
            continue
        projection = _projection(name, prefix)
        tensor_plan = None
        shape = source["shape"]
        if projection is not None:
            tensor_plan = slices.tensor_plan(*projection, rank)
            shape = tensor_plan["local_shape"]
            require(tensor_plan["resident_bytes"] == category["rank_bytes"][rank],
                    f"classification/slice size mismatch: {name}")
        nbytes = header_gate._nbytes(source["dtype"], shape, source["nbytes"])
        require(nbytes == category["rank_bytes"][rank], f"rank byte mismatch: {name}")
        raw[name] = {
            "dtype": source["dtype"],
            "shape": shape,
            "data_offsets": [payload_offset, payload_offset + nbytes],
        }
        items[name] = {
            "source": source,
            "descriptor": raw[name],
            "output_offset": payload_offset,
            "nbytes": nbytes,
            "tensor_plan": tensor_plan,
        }
        payload_offset += nbytes

    header = json.dumps(raw, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    header += b" " * (-len(header) % 8)
    prefix_bytes = struct.pack("<Q", len(header))
    return {
        "rank": rank,
        "items": items,
        "prefix": prefix_bytes + header,
        "header_sha256": hashlib.sha256(prefix_bytes + header).hexdigest(),
        "payload_size": payload_offset,
        "file_size": len(prefix_bytes) + len(header) + payload_offset,
    }


def _split_columns(data: bytes | bytearray, rows: int, full_cols: int,
                   itemsize: int) -> tuple[bytearray, bytearray]:
    row_bytes = full_cols * itemsize
    half_bytes = row_bytes // 2
    require(full_cols % 2 == 0 and len(data) == rows * row_bytes,
            "invalid column-split chunk")
    rank0 = bytearray(rows * half_bytes)
    rank1 = bytearray(rows * half_bytes)
    source = memoryview(data)
    for row in range(rows):
        source_start = row * row_bytes
        target_start = row * half_bytes
        rank0[target_start:target_start + half_bytes] = source[
            source_start:source_start + half_bytes
        ]
        rank1[target_start:target_start + half_bytes] = source[
            source_start + half_bytes:source_start + row_bytes
        ]
    return rank0, rank1


def _fd_sha256(fd: int, size: int, chunk_bytes: int) -> str:
    digest = hashlib.sha256()
    for data in _chunks(fd, 0, size, chunk_bytes):
        digest.update(data)
    return digest.hexdigest()


def _source_identity(info: os.stat_result) -> tuple[int, int, int, int]:
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns


def _open_directory_chain(path: Path) -> int:
    require(path.is_absolute(), "directory chain must be absolute")
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_CLOEXEC", 0)
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    fd = os.open(os.path.sep, flags)
    try:
        for component in path.parts[1:]:
            next_fd = os.open(component, flags, dir_fd=fd)
            os.close(fd)
            fd = next_fd
        require(stat.S_ISDIR(os.fstat(fd).st_mode), "path component is not a directory")
        return fd
    except BaseException:
        os.close(fd)
        raise


def _open_source(path: Path) -> tuple[int, os.stat_result]:
    flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0)
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    elif stat.S_ISLNK(os.lstat(path).st_mode):
        raise ValueError("checkpoint source must not be a symlink")
    parent_fd = _open_directory_chain(path.parent)
    try:
        fd = os.open(path.name, flags, dir_fd=parent_fd)
    finally:
        os.close(parent_fd)
    try:
        info = os.fstat(fd)
        require(stat.S_ISREG(info.st_mode), "checkpoint source is not a regular file")
        return fd, info
    except BaseException:
        os.close(fd)
        raise


def _open_output_at(directory_fd: int, name: str) -> int:
    require(name not in ("", ".", "..") and "/" not in name,
            "invalid shard output name")
    flags = os.O_RDWR | os.O_CREAT | os.O_EXCL | getattr(os, "O_CLOEXEC", 0)
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    return os.open(name, flags, 0o600, dir_fd=directory_fd)


def _validate_shard_fd(fd: int, plan: dict, chunk_bytes: int) -> str:
    info = os.fstat(fd)
    require(stat.S_ISREG(info.st_mode) and info.st_size == plan["file_size"],
            f"rank{plan['rank']} file size/type mismatch")
    require(bytes(_read_exact(fd, len(plan["prefix"]), 0)) == plan["prefix"],
            f"rank{plan['rank']} written header mismatch")
    duplicate = os.dup(fd)
    with os.fdopen(duplicate, "rb", buffering=0) as source:
        actual = header_gate.extract_header(
            source, info.st_size,
            {"kind": "retained-output-fd", "rank": plan["rank"], "size": info.st_size},
        )
    require(actual["header"]["sha256"] == plan["header_sha256"],
            f"rank{plan['rank']} reparsed header hash mismatch")
    require(list(actual["tensors"]) == list(plan["items"]),
            f"rank{plan['rank']} tensor order/set mismatch")
    for name, item in plan["items"].items():
        descriptor = item["descriptor"]
        tensor = actual["tensors"][name]
        require(
            tensor["dtype"] == descriptor["dtype"]
            and tensor["shape"] == descriptor["shape"]
            and tensor["data_offsets"] == descriptor["data_offsets"]
            and tensor["nbytes"] == item["nbytes"],
            f"rank{plan['rank']} descriptor mismatch: {name}",
        )
    return _fd_sha256(fd, info.st_size, chunk_bytes)


def shard(checkpoint: Path, output_dir: Path, chunk_bytes: int) -> dict:
    require(1 << 20 <= chunk_bytes <= 64 << 20, "chunk budget must be 1..64 MiB")
    checkpoint_lexical = Path(os.path.abspath(os.fspath(checkpoint)))
    checkpoint = checkpoint_lexical.resolve(strict=True)
    require(checkpoint == checkpoint_lexical,
            "checkpoint path must not contain a symlink")
    output_lexical = Path(os.path.abspath(os.fspath(output_dir)))
    require(not os.path.lexists(output_lexical), "output directory already exists")
    output_parent_lexical = output_lexical.parent
    output_parent = output_parent_lexical.resolve(strict=True)
    require(output_parent == output_parent_lexical,
            "output parent path must not contain a symlink")
    require(output_parent.is_dir(), "output parent is not a directory")
    output_dir = output_parent / output_lexical.name

    # Header, descriptor and marker seal first; the full payload hash is then
    # computed from the descriptor retained for the entire transform.
    seal = authorized.seal(checkpoint, hash_payload=False)
    manifest = header_gate.read_checkpoint(checkpoint)
    plans = [_output_plan(manifest, rank) for rank in (0, 1)]
    source_fd = -1
    parent_fd = -1
    directory_fd = -1
    manifest_fd = -1
    output_fds = [-1, -1]
    committed = False
    try:
        parent_fd = _open_directory_chain(output_parent)
        os.mkdir(output_dir.name, 0o700, dir_fd=parent_fd)
        directory_flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
        if hasattr(os, "O_NOFOLLOW"):
            directory_flags |= os.O_NOFOLLOW
        directory_fd = os.open(output_dir.name, directory_flags, dir_fd=parent_fd)
        require(stat.S_ISDIR(os.fstat(directory_fd).st_mode),
                "reserved output is not a directory")
        source_fd, source_info = _open_source(checkpoint)
        require(_source_identity(source_info) == (
            manifest["source"]["device"], manifest["source"]["inode"],
            manifest["source"]["size"], manifest["source"]["mtime_ns"],
        ), "checkpoint identity changed after sealing")
        digests = [hashlib.sha256(), hashlib.sha256()]
        cursors = [0, 0]
        data_starts = [len(plan["prefix"]) for plan in plans]
        for rank, plan in enumerate(plans):
            output_fds[rank] = _open_output_at(directory_fd, SHARD_NAMES[rank])
            _write_exact(output_fds[rank], plan["prefix"], 0)
            digests[rank].update(plan["prefix"])

        source_prefix = _read_exact(source_fd, manifest["header"]["data_start"], 0)
        require(hashlib.sha256(source_prefix).hexdigest() == manifest["header"]["sha256"],
                "retained checkpoint header changed")
        source_digest = hashlib.sha256(source_prefix)
        source_cursor = len(source_prefix)
        checkpoint_prefix = header_gate.plan(manifest)["checkpoint_prefix"]
        for name, source in manifest["tensors"].items():
            selected = [rank for rank in (0, 1) if name in plans[rank]["items"]]
            require(bool(selected), f"source tensor has no owner: {name}")
            rank_items = {rank: plans[rank]["items"][name] for rank in selected}
            source_start, source_stop = source["file_offsets"]
            require(source_start == source_cursor, f"source tensor order/gap changed: {name}")
            projection = _projection(name, checkpoint_prefix)

            if projection is None or all(
                    rank_items[rank]["tensor_plan"] is None
                    or rank_items[rank]["tensor_plan"]["policy"] == "replicate-full-scale"
                    for rank in selected):
                for data in _chunks(source_fd, source_start, source_stop - source_start, chunk_bytes):
                    source_digest.update(data)
                    source_cursor += len(data)
                    for rank in selected:
                        _write_exact(output_fds[rank], data,
                                     data_starts[rank] + cursors[rank])
                        digests[rank].update(data)
                        cursors[rank] += len(data)
            else:
                policies = {rank_items[rank]["tensor_plan"]["policy"] for rank in selected}
                if policies == {"row-segments"}:
                    source_ranges = []
                    for rank, item in rank_items.items():
                        for relative, length in item["tensor_plan"]["reader"][
                                "source_byte_ranges_relative_to_tensor"]:
                            source_ranges.append((relative, length, rank))
                    relative_cursor = 0
                    for relative, length, rank in sorted(source_ranges):
                        require(relative == relative_cursor,
                                f"row shards overlap or leave a source hole: {name}")
                        for data in _chunks(source_fd, source_start + relative, length, chunk_bytes):
                            source_digest.update(data)
                            source_cursor += len(data)
                            _write_exact(output_fds[rank], data,
                                         data_starts[rank] + cursors[rank])
                            digests[rank].update(data)
                            cursors[rank] += len(data)
                        relative_cursor += length
                    require(relative_cursor == source_stop - source_start,
                            f"row shards do not cover source tensor: {name}")
                elif policies == {"column-rectangle"} and selected == [0, 1]:
                    rows, full_cols = source["shape"]
                    itemsize = header_gate.DTYPE_BYTES[source["dtype"]]
                    row_bytes = full_cols * itemsize
                    rows_per_chunk = max(1, chunk_bytes // row_bytes)
                    row = 0
                    while row < rows:
                        count = min(rows_per_chunk, rows - row)
                        data = _read_exact(source_fd, count * row_bytes,
                                           source_start + row * row_bytes)
                        source_digest.update(data)
                        source_cursor += len(data)
                        halves = _split_columns(data, count, full_cols, itemsize)
                        for rank in (0, 1):
                            _write_exact(output_fds[rank], halves[rank],
                                         data_starts[rank] + cursors[rank])
                            digests[rank].update(halves[rank])
                            cursors[rank] += len(halves[rank])
                        row += count
                else:
                    raise ValueError(f"unsupported shard policy: {name}: {sorted(policies)}")

            for rank in selected:
                item = rank_items[rank]
                require(cursors[rank] == item["output_offset"] + item["nbytes"],
                        f"shard write length mismatch: rank{rank}: {name}")
            require(source_cursor == source_stop,
                    f"source tensor was not consumed exactly once: {name}")

        require(source_cursor == source_info.st_size
                and source_digest.hexdigest() == authorized.EXPECTED_FILE_SHA256,
                "exact bytes used for sharding do not match the authorized checkpoint")
        require(_source_identity(os.fstat(source_fd)) == _source_identity(source_info),
                "checkpoint changed while sharding")
        shards = []
        for rank, plan in enumerate(plans):
            require(cursors[rank] == plan["payload_size"], f"rank{rank} payload incomplete")
            os.fsync(output_fds[rank])
            actual_digest = _validate_shard_fd(output_fds[rank], plan, chunk_bytes)
            require(actual_digest == digests[rank].hexdigest(),
                    f"rank{rank} written payload differs from transform")
            shards.append({
                "rank": rank,
                "file": SHARD_NAMES[rank],
                "size": plan["file_size"],
                "sha256": actual_digest,
                "header_sha256": plan["header_sha256"],
                "tensor_count": len(plan["items"]),
                "payload_size": plan["payload_size"],
            })

        pair = {
            "schema": "minimax-h3-fl2va-convrot-tp2-shards-v1",
            "status": "SEALED-BUILD-ONLY",
            "runtime_allowed": False,
            "source": {
                "file": checkpoint.name,
                "size": seal["source_size"],
                "sha256": seal["file_sha256"],
                "header_sha256": seal["header_sha256"],
                "descriptor_sha256": seal["descriptor_sha256"],
            },
            "shards": shards,
            "transform": {
                "quantization": "unchanged-int8-tensorwise-convrot-256",
                "row_projections": "concatenate owner rows",
                "column_projections": "stream owner columns into contiguous storage",
                "replicated_block_state": True,
                "gpu_bytes": 0,
                "max_source_chunk_bytes": chunk_bytes,
                "max_transform_buffers_bytes": 2 * chunk_bytes,
            },
            "remaining_blockers": [
                "direct AIS pair builder",
                "atomic pair publication/discard",
                "sample-wide lease and exclusive GPU canary",
            ],
        }
        manifest_bytes = (json.dumps(pair, sort_keys=True, separators=(",", ":")) + "\n").encode()
        partial_name = f".{PAIR_MANIFEST}.partial"
        manifest_fd = _open_output_at(directory_fd, partial_name)
        _write_exact(manifest_fd, manifest_bytes, 0)
        os.fsync(manifest_fd)
        manifest_info = os.fstat(manifest_fd)
        require(stat.S_ISREG(manifest_info.st_mode)
                and manifest_info.st_size == len(manifest_bytes)
                and bytes(_read_exact(manifest_fd, len(manifest_bytes), 0)) == manifest_bytes,
                "written pair manifest differs from sealed bytes")
        os.fsync(directory_fd)
        os.fsync(parent_fd)
        for fd in output_fds:
            os.close(fd)
        output_fds = [-1, -1]
        os.close(source_fd)
        source_fd = -1
        path_info = os.stat(output_dir.name, dir_fd=parent_fd, follow_symlinks=False)
        descriptor_info = os.fstat(directory_fd)
        require(stat.S_ISDIR(path_info.st_mode)
                and (path_info.st_dev, path_info.st_ino)
                == (descriptor_info.st_dev, descriptor_info.st_ino),
                "reserved output directory was replaced before publication")
        try:
            os.link(partial_name, PAIR_MANIFEST,
                    src_dir_fd=directory_fd, dst_dir_fd=directory_fd,
                    follow_symlinks=False)
        except OSError as link_error:
            # link(2) can report an ambiguous transport error after committing.
            # Continue only when the final name is provably this retained inode.
            try:
                final_info = os.stat(PAIR_MANIFEST, dir_fd=directory_fd,
                                     follow_symlinks=False)
                retained_info = os.fstat(manifest_fd)
            except OSError:
                raise link_error
            if (not stat.S_ISREG(final_info.st_mode)
                    or (final_info.st_dev, final_info.st_ino)
                    != (retained_info.st_dev, retained_info.st_ino)):
                raise link_error
            committed = True
        else:
            committed = True
        # Once link() succeeds, the final name points only at fully verified,
        # fsynced bytes. Cleanup/durability hints must not turn that success into
        # an ambiguous failure; a crash leaves either a valid link or no link.
        try:
            os.unlink(partial_name, dir_fd=directory_fd)
            os.fsync(directory_fd)
        except OSError as error:
            try:
                print(f"WARNING: committed shard manifest cleanup/fsync: {error}",
                      file=sys.stderr)
            except OSError:
                pass
        return pair
    finally:
        if not committed and directory_fd >= 0 and manifest_fd >= 0:
            try:
                final_info = os.stat(PAIR_MANIFEST, dir_fd=directory_fd,
                                     follow_symlinks=False)
                manifest_info = os.fstat(manifest_fd)
                committed = (stat.S_ISREG(final_info.st_mode)
                             and (final_info.st_dev, final_info.st_ino)
                             == (manifest_info.st_dev, manifest_info.st_ino))
            except OSError:
                pass
        if source_fd >= 0:
            try:
                os.close(source_fd)
            except OSError:
                pass
        for fd in output_fds:
            if fd >= 0:
                try:
                    os.close(fd)
                except OSError:
                    pass
        if manifest_fd >= 0:
            try:
                os.close(manifest_fd)
            except OSError:
                pass
        if directory_fd >= 0:
            try:
                os.close(directory_fd)
            except OSError:
                pass
        if parent_fd >= 0:
            try:
                os.close(parent_fd)
            except OSError:
                pass
        if not committed:
            print(f"FAIL CLOSED: partial shard directory retained for inspection: {output_dir}",
                  file=sys.stderr)


def self_check() -> None:
    left, right = _split_columns(bytes(range(24)), 3, 8, 1)
    assert left == bytes((0, 1, 2, 3, 8, 9, 10, 11, 16, 17, 18, 19))
    assert right == bytes((4, 5, 6, 7, 12, 13, 14, 15, 20, 21, 22, 23))
    raw, payload_size = header_gate._synthetic_raw()
    manifest = header_gate._bytesio_manifest(raw, payload_size)
    plans = [_output_plan(manifest, rank) for rank in (0, 1)]
    assert len(plans[0]["items"]) > len(plans[1]["items"])
    assert plans[0]["payload_size"] > plans[1]["payload_size"]
    for rank, plan in enumerate(plans):
        cursor = 0
        for item in plan["items"].values():
            assert item["output_offset"] == cursor
            cursor += item["nbytes"]
        assert cursor == plan["payload_size"]
        assert plan["file_size"] == len(plan["prefix"]) + cursor
    raw_header = {
        "x": {"dtype": "U8", "shape": [4], "data_offsets": [0, 4]},
    }
    header = json.dumps(raw_header, separators=(",", ":")).encode()
    header += b" " * (-len(header) % 8)
    prefix = struct.pack("<Q", len(header)) + header
    tiny_plan = {
        "rank": 0,
        "prefix": prefix,
        "header_sha256": hashlib.sha256(prefix).hexdigest(),
        "file_size": len(prefix) + 4,
        "items": {
            "x": {
                "descriptor": raw_header["x"],
                "nbytes": 4,
            },
        },
    }
    with tempfile.TemporaryFile() as output:
        _write_exact(output.fileno(), prefix + b"abcd", 0)
        os.fsync(output.fileno())
        expected = hashlib.sha256(prefix + b"abcd").hexdigest()
        assert _validate_shard_fd(output.fileno(), tiny_plan, 1 << 20) == expected
    print("PASS: H3 TP shard plans and bounded column transform; runtime NO-GO")


def main(argv: list[str]) -> int:
    if "--runtime" in argv:
        print("REFUSED: sharding is CPU/disk-only; H3 runtime remains gated", file=sys.stderr)
        return 78
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--chunk-mib", type=int, default=DEFAULT_CHUNK_BYTES >> 20)
    args = parser.parse_args(argv)
    if args.checkpoint is None and args.output_dir is None:
        self_check()
        return 0
    if args.checkpoint is None or args.output_dir is None:
        parser.error("--checkpoint and --output-dir are required together")
    try:
        pair = shard(args.checkpoint, args.output_dir,
                     args.chunk_mib << 20)
    except (OSError, ValueError, TypeError) as error:
        print(f"FAIL CLOSED: {error}", file=sys.stderr)
        return 1
    print(json.dumps(pair, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
