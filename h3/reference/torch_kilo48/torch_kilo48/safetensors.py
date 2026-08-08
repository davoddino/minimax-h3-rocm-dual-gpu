"""Read safetensors metadata without touching tensor payloads."""

from __future__ import annotations

import json
import os
import stat
import struct
from collections.abc import Iterable
from typing import TYPE_CHECKING, NamedTuple


if TYPE_CHECKING:
    import torch


MAX_HEADER_SIZE = 16 * 1024 * 1024
_DTYPE_BYTES = {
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
_TORCH_DTYPE_NAMES = {
    "BOOL": "bool",
    "U8": "uint8",
    "I8": "int8",
    "F8_E4M3": "float8_e4m3fn",
    "F8_E5M2": "float8_e5m2",
    "I16": "int16",
    "U16": "uint16",
    "F16": "float16",
    "BF16": "bfloat16",
    "I32": "int32",
    "U32": "uint32",
    "F32": "float32",
    "I64": "int64",
    "U64": "uint64",
    "F64": "float64",
}


class TensorDescriptor(NamedTuple):
    dtype: str
    shape: tuple[int, ...]
    file_offset: int
    nbytes: int


def _pread_exact(fd: int, size: int, offset: int) -> bytes:
    chunks = []
    while size:
        chunk = os.pread(fd, size, offset)
        if not chunk:
            raise ValueError("truncated safetensors header")
        chunks.append(chunk)
        size -= len(chunk)
        offset += len(chunk)
    return b"".join(chunks)


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate safetensors key: {key!r}")
        result[key] = value
    return result


def read_header(
    path: str | os.PathLike[str],
) -> tuple[int, dict[str, TensorDescriptor], dict[str, str]]:
    """Return ``(data_start, tensors, metadata)`` using header bytes only."""

    fd = os.open(path, os.O_RDONLY | getattr(os, "O_CLOEXEC", 0))
    try:
        file_stat = os.fstat(fd)
        if not stat.S_ISREG(file_stat.st_mode):
            raise ValueError("safetensors path is not a regular file")
        if file_stat.st_size < 8:
            raise ValueError("safetensors file is shorter than its length prefix")

        header_size = struct.unpack("<Q", _pread_exact(fd, 8, 0))[0]
        if not 0 < header_size <= MAX_HEADER_SIZE:
            raise ValueError(f"invalid safetensors header size: {header_size}")
        if header_size > file_stat.st_size - 8:
            raise ValueError("safetensors header extends past end of file")

        header_bytes = _pread_exact(fd, header_size, 8)
    finally:
        os.close(fd)

    if header_bytes[:1] != b"{":
        raise ValueError("safetensors header must begin with '{'")
    try:
        raw = json.loads(
            header_bytes.decode("utf-8"), object_pairs_hook=_unique_object
        )
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("invalid safetensors JSON header") from exc
    if type(raw) is not dict:
        raise ValueError("safetensors header must be a JSON object")

    raw_metadata = raw.pop("__metadata__", {})
    if type(raw_metadata) is not dict or any(
        type(key) is not str or type(value) is not str
        for key, value in raw_metadata.items()
    ):
        raise ValueError("safetensors __metadata__ must contain string pairs")

    data_start = 8 + header_size
    data_size = file_stat.st_size - data_start
    tensors = {}
    ranges = []
    for name, info in raw.items():
        if type(info) is not dict or set(info) != {"dtype", "shape", "data_offsets"}:
            raise ValueError(f"invalid descriptor for tensor {name!r}")

        dtype = info["dtype"]
        shape = info["shape"]
        offsets = info["data_offsets"]
        if type(dtype) is not str or dtype not in _DTYPE_BYTES:
            raise ValueError(f"unsupported safetensors dtype {dtype!r}")
        if type(shape) is not list or any(
            type(dimension) is not int or dimension < 0 for dimension in shape
        ):
            raise ValueError(f"invalid shape for tensor {name!r}")
        if (
            type(offsets) is not list
            or len(offsets) != 2
            or any(type(offset) is not int for offset in offsets)
        ):
            raise ValueError(f"invalid data_offsets for tensor {name!r}")

        start, end = offsets
        if not 0 <= start <= end <= data_size:
            raise ValueError(f"out-of-bounds data_offsets for tensor {name!r}")
        numel = 1
        for dimension in shape:
            numel *= dimension
        nbytes = numel * _DTYPE_BYTES[dtype]
        if end - start != nbytes:
            raise ValueError(f"wrong byte count for tensor {name!r}")

        tensors[name] = TensorDescriptor(
            dtype, tuple(shape), data_start + start, nbytes
        )
        ranges.append((start, end, name))

    cursor = 0
    for start, end, name in sorted(ranges):
        if start != cursor:
            problem = "overlap" if start < cursor else "hole"
            raise ValueError(f"tensor {name!r} creates a data {problem}")
        cursor = end
    if cursor != data_size:
        raise ValueError("safetensors file has trailing unindexed data")

    return data_start, tensors, dict(raw_metadata)


def load_file(
    path: str | os.PathLike[str], names: Iterable[str] | None = None
) -> dict[str, torch.Tensor]:
    """Load selected tensors directly from safetensors into ``kilo48:0``."""

    path_string = os.fspath(path)
    if not isinstance(path_string, str):
        raise TypeError("safetensors path must resolve to str")
    _, tensors, _ = read_header(path_string)

    if names is None:
        selected = list(tensors)
    else:
        if isinstance(names, (str, bytes)):
            raise TypeError("safetensors names must be an iterable of strings")
        selected = list(names)
        if any(type(name) is not str for name in selected):
            raise TypeError("safetensors names must contain only strings")
        if len(selected) != len(set(selected)):
            raise ValueError("duplicate requested safetensors name")
        unknown = [name for name in selected if name not in tensors]
        if unknown:
            raise KeyError(f"unknown safetensors names: {unknown!r}")

    if not selected:
        return {}

    import torch

    dtypes = {}
    for name in selected:
        descriptor = tensors[name]
        dtype_name = _TORCH_DTYPE_NAMES.get(descriptor.dtype)
        dtype = getattr(torch, dtype_name, None) if dtype_name else None
        if dtype is None:
            raise ValueError(
                f"unsupported torch dtype for tensor {name!r}: {descriptor.dtype}"
            )
        dtypes[name] = dtype

    loaded = {}
    for name in selected:
        descriptor = tensors[name]
        tensor = torch.empty(
            descriptor.shape, dtype=dtypes[name], device="kilo48:0"
        )
        torch.ops.kilo48.read_file_(tensor, path_string, descriptor.file_offset)
        loaded[name] = tensor
    return loaded
