"""Bounded GGUF-v3 descriptors without importing Torch or mapping payloads."""

from __future__ import annotations

import os
import re
import stat
import struct
from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping

try:
    from .safetensors import MAX_HEADER_SIZE, _pread_exact
except ImportError:  # Standalone header-only gate; avoid torch_kilo48.__init__.
    from safetensors import MAX_HEADER_SIZE, _pread_exact


_DEFAULT_ALIGNMENT = 32
_MAX_METADATA = 16_384
_MAX_TENSORS = 16_384
_MAX_METADATA_KEY_BYTES = 65_535
_MAX_TENSOR_NAME_BYTES = 127  # ComfyUI-GGUF builds ggml with GGML_MAX_NAME=128.
_METADATA_KEY = re.compile(r"[a-z0-9_]+(?:\.[a-z0-9_]+)*\Z")
_SCALARS = {
    0: "<B",
    1: "<b",
    2: "<H",
    3: "<h",
    4: "<I",
    5: "<i",
    6: "<f",
    7: "<B",
    10: "<Q",
    11: "<q",
    12: "<d",
}
_QTYPES = {
    0: ("F32", 1, 4, "float32"),
    1: ("F16", 1, 2, "float16"),
    2: ("Q4_0", 32, 18, "uint8"),
    12: ("Q4_K", 256, 144, "uint8"),
    13: ("Q5_K", 256, 176, "uint8"),
    14: ("Q6_K", 256, 210, "uint8"),
    30: ("BF16", 1, 2, "uint8"),
}
_MAX_I64 = (1 << 63) - 1


@dataclass(frozen=True)
class SourceIdentity:
    path: str
    device: int
    inode: int
    size: int
    mtime_ns: int


@dataclass(frozen=True)
class TensorDescriptor:
    source: SourceIdentity
    name: str
    file_offset: int
    nbytes: int
    ggml_dims: tuple[int, ...]
    logical_shape: tuple[int, ...]
    raw_shape: tuple[int, ...]
    qtype: int
    qtype_name: str
    raw_dtype: str


@dataclass(frozen=True)
class GGUFHeader:
    source: SourceIdentity
    alignment: int
    data_offset: int
    metadata: Mapping[str, object]
    tensors: tuple[TensorDescriptor, ...]


class _Reader:
    def __init__(self, fd: int, size: int):
        self.fd = fd
        self.size = size
        self.offset = 0

    def read(self, size: int) -> bytes:
        if size < 0 or self.offset > MAX_HEADER_SIZE - size:
            raise ValueError("GGUF header exceeds the configured limit")
        if self.offset > self.size - size:
            raise ValueError("truncated GGUF header")
        value = _pread_exact(self.fd, size, self.offset)
        self.offset += size
        return value

    def unpack(self, fmt: str):
        return struct.unpack(fmt, self.read(struct.calcsize(fmt)))[0]

    def string(self, maximum: int = MAX_HEADER_SIZE) -> str:
        size = self.unpack("<Q")
        if size > maximum:
            raise ValueError("GGUF string exceeds the configured limit")
        try:
            return self.read(size).decode("utf-8")
        except UnicodeDecodeError as error:
            raise ValueError("invalid UTF-8 in GGUF header") from error


def _checked_product(values: tuple[int, ...]) -> int:
    result = 1
    for value in values:
        if value <= 0 or result > _MAX_I64 // value:
            raise ValueError("invalid or overflowing GGUF tensor dimensions")
        result *= value
    return result


def _metadata_value(reader: _Reader, value_type: int):
    if value_type == 8:
        return reader.string()
    if value_type == 9:
        raise ValueError("GGUF metadata arrays are unsupported in strict mode")
    fmt = _SCALARS.get(value_type)
    if fmt is None:
        raise ValueError(f"unsupported GGUF metadata type: {value_type}")
    value = reader.unpack(fmt)
    if value_type == 7:
        if value not in (0, 1):
            raise ValueError("invalid GGUF boolean")
        return bool(value)
    return value


def _source(path: str, info: os.stat_result) -> SourceIdentity:
    return SourceIdentity(path, info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns)


def read_header(path: str | os.PathLike[str]) -> GGUFHeader:
    """Parse the strict LTX GGUF subset using header bytes only."""

    path_string = os.fspath(path)
    if not isinstance(path_string, str):
        raise TypeError("GGUF path must resolve to str")
    path_string = os.path.abspath(path_string)
    fd = os.open(path_string, os.O_RDONLY | getattr(os, "O_CLOEXEC", 0))
    try:
        initial = os.fstat(fd)
        if not stat.S_ISREG(initial.st_mode):
            raise ValueError("GGUF source must be a regular file")
        if initial.st_size < 24:
            raise ValueError("GGUF file is shorter than its fixed header")
        if initial.st_blocks * 512 < initial.st_size:
            raise ValueError("GGUF source must not be sparse")
        source = _source(path_string, initial)
        reader = _Reader(fd, initial.st_size)
        if reader.read(4) != b"GGUF" or reader.unpack("<I") != 3:
            raise ValueError("strict loading requires little-endian GGUF v3")
        tensor_count = reader.unpack("<Q")
        metadata_count = reader.unpack("<Q")
        if tensor_count > _MAX_TENSORS or metadata_count > _MAX_METADATA:
            raise ValueError("GGUF object count exceeds the strict LTX limit")

        metadata: dict[str, object] = {}
        metadata_types: dict[str, int] = {}
        for _ in range(metadata_count):
            name = reader.string(_MAX_METADATA_KEY_BYTES)
            if not _METADATA_KEY.fullmatch(name):
                raise ValueError(f"invalid GGUF metadata key: {name!r}")
            if name in metadata:
                raise ValueError(f"duplicate GGUF metadata key: {name!r}")
            value_type = reader.unpack("<I")
            metadata[name] = _metadata_value(reader, value_type)
            metadata_types[name] = value_type

        if metadata_types.get("general.architecture") != 8 or not metadata.get(
            "general.architecture"
        ):
            raise ValueError("GGUF general.architecture must be a non-empty string")
        if "general.alignment" in metadata and metadata_types["general.alignment"] != 4:
            raise ValueError("GGUF general.alignment must be uint32")

        raw_descriptors = []
        names = set()
        has_quantized_tensor = False
        for _ in range(tensor_count):
            name = reader.string(_MAX_TENSOR_NAME_BYTES)
            if not name or "\0" in name:
                raise ValueError("invalid GGUF tensor name")
            if name in names:
                raise ValueError(f"duplicate GGUF tensor name: {name!r}")
            names.add(name)
            dimensions = reader.unpack("<I")
            if not 1 <= dimensions <= 4:
                raise ValueError(f"invalid GGUF rank for tensor {name!r}")
            ggml_dims = tuple(reader.unpack("<Q") for _ in range(dimensions))
            qtype = reader.unpack("<I")
            relative_offset = reader.unpack("<Q")
            qtype_info = _QTYPES.get(qtype)
            if qtype_info is None:
                raise ValueError(f"unsupported GGUF qtype {qtype} for tensor {name!r}")
            qtype_name, block_size, type_size, raw_dtype = qtype_info
            has_quantized_tensor |= qtype not in (0, 1, 30)
            _checked_product(ggml_dims)
            if ggml_dims[0] % block_size:
                raise ValueError(f"GGUF tensor {name!r} splits a quantization row")
            logical_shape = tuple(reversed(ggml_dims))
            if raw_dtype == "uint8":
                raw_last = ggml_dims[0] // block_size * type_size
                raw_shape = logical_shape[:-1] + (raw_last,)
                nbytes = _checked_product(raw_shape)
            else:
                raw_shape = logical_shape
                elements = _checked_product(raw_shape)
                if elements > _MAX_I64 // type_size:
                    raise ValueError(f"GGUF tensor {name!r} byte size overflows")
                nbytes = elements * type_size
            raw_descriptors.append(
                (
                    name,
                    relative_offset,
                    nbytes,
                    ggml_dims,
                    logical_shape,
                    raw_shape,
                    qtype,
                    qtype_name,
                    raw_dtype,
                )
            )

        if has_quantized_tensor and (
            metadata_types.get("general.quantization_version") != 4
            or metadata.get("general.quantization_version") != 2
        ):
            raise ValueError("strict loading requires GGUF quantization version 2")

        alignment = metadata.get("general.alignment", _DEFAULT_ALIGNMENT)
        if (
            type(alignment) is not int
            or alignment <= 0
            or alignment > MAX_HEADER_SIZE
            or alignment & (alignment - 1)
        ):
            raise ValueError("invalid GGUF alignment")
        data_offset = (reader.offset + alignment - 1) // alignment * alignment
        padding = reader.read(data_offset - reader.offset)
        if any(padding):
            raise ValueError("GGUF header padding is not zero")

        payload_size = initial.st_size - data_offset
        cursor = 0
        for descriptor in sorted(raw_descriptors, key=lambda value: value[1]):
            relative_offset, nbytes = descriptor[1], descriptor[2]
            expected_offset = (cursor + alignment - 1) // alignment * alignment
            if relative_offset != expected_offset:
                problem = "overlap" if relative_offset < expected_offset else "hole"
                raise ValueError(f"GGUF tensor map contains a {problem}")
            if nbytes > payload_size - relative_offset:
                raise ValueError("GGUF tensor range extends past end of file")
            cursor = relative_offset + nbytes
        padded_end = (cursor + alignment - 1) // alignment * alignment
        if padded_end != payload_size:
            raise ValueError("GGUF file has trailing unindexed payload")

        tensors = tuple(
            TensorDescriptor(
                source,
                name,
                data_offset + relative_offset,
                nbytes,
                ggml_dims,
                logical_shape,
                raw_shape,
                qtype,
                qtype_name,
                raw_dtype,
            )
            for (
                name,
                relative_offset,
                nbytes,
                ggml_dims,
                logical_shape,
                raw_shape,
                qtype,
                qtype_name,
                raw_dtype,
            ) in raw_descriptors
        )
        final = os.fstat(fd)
        if _source(path_string, final) != source:
            raise ValueError("GGUF source changed while parsing its header")
        return GGUFHeader(
            source,
            alignment,
            data_offset,
            MappingProxyType(metadata),
            tensors,
        )
    finally:
        os.close(fd)


__all__ = ["GGUFHeader", "SourceIdentity", "TensorDescriptor", "read_header"]
