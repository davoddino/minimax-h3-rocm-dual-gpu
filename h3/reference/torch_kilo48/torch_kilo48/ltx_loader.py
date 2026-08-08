"""LTX 1.1.7 safetensors loader backed by KILO48 AIS."""

from __future__ import annotations

import json
import math
import os
from collections.abc import Callable

import torch
from ltx_core.loader import (
    LTXV_LORA_COMFY_RENAMING_MAP,
    SDKeyValueOperation,
    SDOps,
    SingleGPUModelBuilder,
    StateDict,
    StateDictLoader,
)
from ltx_core.model.transformer import (
    LTXV_MODEL_COMFY_RENAMING_MAP,
    LTXModelConfigurator,
)

from .safetensors import _TORCH_DTYPE_NAMES, read_header

_DEVICE = torch.device("kilo48:0")
_MINIMUM_FREE_VRAM = 3 << 30
_AIS_STAGING_BYTES = 64 << 20
_LORA_CHUNK_BYTES = 128 << 20


def _free_vram(index: int) -> int:
    base = f"/sys/class/drm/card{index}/device"
    try:
        with open(f"{base}/mem_info_vram_total", encoding="ascii") as source:
            total = int(source.read())
        with open(f"{base}/mem_info_vram_used", encoding="ascii") as source:
            return total - int(source.read())
    except (OSError, ValueError):
        return torch.cuda.mem_get_info(index)[0]


def _metadata(path: str) -> dict:
    metadata = read_header(path)[2]
    if "config" not in metadata:
        return {}
    config = json.loads(metadata["config"])
    if not isinstance(config, dict):
        raise ValueError("safetensors config metadata must be a JSON object")
    return config


def _preflight_exact(planned: list[tuple]) -> None:
    required = [_AIS_STAGING_BYTES, _AIS_STAGING_BYTES]
    granularity = None
    for _, shard_plan in planned:
        for descriptor, _, _, target in shard_plan:
            if target.type == "cuda" and target.index in (0, 1):
                required[target.index] += descriptor.nbytes
            elif target.type == "kilo48" and target.index in (None, 0):
                if granularity is None:
                    granularity = torch.kilo48.get_device_properties().granularity_bytes
                pair = 2 * granularity
                per_owner = ((descriptor.nbytes + pair - 1) // pair * pair) // 2
                required[0] += per_owner
                required[1] += per_owner
            else:
                raise ValueError(f"AIS target must be cuda:0, cuda:1, or kilo48:0; got {target}")
    for index, payload in enumerate(required):
        if _free_vram(index) - payload < _MINIMUM_FREE_VRAM:
            raise RuntimeError(
                f"AIS load would leave less than 3 GiB free on cuda:{index}"
            )


def _load_exact(
    path: str | list[str],
    sd_ops: SDOps | None,
    device: torch.device | Callable[[str], torch.device],
) -> StateDict:
    placed = callable(device)
    planned = []
    for shard in path if isinstance(path, list) else [path]:
        shard = os.fspath(shard)
        if not isinstance(shard, str):
            raise TypeError("safetensors path must resolve to str")
        descriptors = read_header(shard)[1]
        shard_plan = []
        if any(
            descriptor.dtype not in ("F16", "BF16", "F32")
            or source_name.endswith("_scale")
            for source_name, descriptor in descriptors.items()
        ):
            raise NotImplementedError(
                "AIS direct loading requires an unquantized floating-point checkpoint"
            )
        for source_name, descriptor in descriptors.items():
            output_name = (
                source_name if sd_ops is None else sd_ops.apply_to_key(source_name)
            )
            if output_name is None:
                continue
            dtype_name = _TORCH_DTYPE_NAMES.get(descriptor.dtype)
            dtype = getattr(torch, dtype_name, None) if dtype_name else None
            if dtype is None:
                raise ValueError(
                    f"unsupported torch dtype for tensor {source_name!r}: "
                    f"{descriptor.dtype}"
                )
            target = torch.device(device(output_name)) if placed else device
            shard_plan.append((descriptor, output_name, dtype, target))
        planned.append((shard, shard_plan))

    _preflight_exact(planned)
    state_dict = {}
    dtypes = set()
    storages = set()
    size = 0
    for shard, shard_plan in planned:
        destinations = []
        offsets = []
        for descriptor, output_name, dtype, target in shard_plan:
            tensor = torch.empty(descriptor.shape, dtype=dtype, device=target)
            destinations.append(tensor)
            offsets.append(descriptor.file_offset)
        if destinations:
            info = os.stat(shard)
            for target in dict.fromkeys(entry[3] for entry in shard_plan):
                indices = [index for index, entry in enumerate(shard_plan) if entry[3] == target]
                torch.ops.kilo48.read_file_exact_many_(
                    [destinations[index] for index in indices],
                    shard,
                    [offsets[index] for index in indices],
                    info.st_dev,
                    info.st_ino,
                    info.st_size,
                    info.st_mtime_ns,
                )
        for tensor, (_, output_name, _, target) in zip(destinations, shard_plan, strict=True):
            key_value_pairs = (
                [(output_name, tensor)]
                if sd_ops is None
                else sd_ops.apply_to_key_value(output_name, tensor)
            )
            for key, value in key_value_pairs:
                if key in state_dict:
                    raise ValueError(f"duplicate remapped state-dict key: {key!r}")
                expected = torch.device(device(key)) if placed else target
                if value.device.type != expected.type or value.device.index != expected.index:
                    raise ValueError(
                        "AIS state-dict operations must keep tensors on the target GPU"
                    )
                state_dict[key] = value
                dtypes.add(value.dtype)
                storage = (value.device, value.untyped_storage().data_ptr())
                if storage not in storages:
                    storages.add(storage)
                    size += value.nbytes

    return StateDict(
        sd=state_dict,
        device=torch.device("meta") if placed else device,
        size=size,
        dtype=dtypes,
    )


def load_exact_placed(
    path: str | list[str],
    sd_ops: SDOps,
    device_for_name: Callable[[str], torch.device],
) -> StateDict:
    """Load a sharded state dict directly to per-tensor physical devices."""
    return _load_exact(path, sd_ops, device_for_name)


class Kilo48SafetensorsModelStateDictLoader(StateDictLoader):
    """Load checkpoint payloads from disk directly into ``kilo48:0``."""

    metadata = staticmethod(_metadata)

    def load(
        self,
        path: str | list[str],
        sd_ops: SDOps | None = None,
        device: torch.device | None = None,
    ) -> StateDict:
        requested_device = _DEVICE if device is None else torch.device(device)
        if requested_device.type != "kilo48" or requested_device.index not in (None, 0):
            raise ValueError("KILO48 LTX weights must be loaded on kilo48:0")
        if sd_ops is not None and any(
            isinstance(operation, SDKeyValueOperation) for operation in sd_ops.mapping
        ):
            raise NotImplementedError(
                "KILO48 direct loading does not support SDOps value operations"
            )
        return _load_exact(path, sd_ops, _DEVICE)


def _lora_plan(path: str, state_dict: dict) -> list[tuple]:
    descriptors = read_header(path)[1]
    entries = []
    targets = set()
    suffix = ".lora_A.weight"
    sources_a = sorted(name for name in descriptors if name.endswith(suffix))
    sources_b = {name for name in descriptors if name.endswith(".lora_B.weight")}
    paired_b = set()
    for source_a in sources_a:
        source_b = f"{source_a[: -len('A.weight')]}B.weight"
        descriptor_a = descriptors[source_a]
        descriptor_b = descriptors.get(source_b)
        mapped_a = LTXV_LORA_COMFY_RENAMING_MAP.apply_to_key(source_a)
        if descriptor_b is None or mapped_a is None:
            raise ValueError(f"incomplete LoRA pair: {source_a!r}")
        paired_b.add(source_b)
        target = f"{mapped_a[: -len(suffix)]}.weight"
        weight = state_dict.get(target)
        if weight is None:
            raise ValueError(f"LoRA target is absent from transformer: {target!r}")
        if (
            descriptor_a.dtype != "BF16"
            or descriptor_b.dtype != "BF16"
            or len(descriptor_a.shape) != 2
            or len(descriptor_b.shape) != 2
            or weight.dtype != torch.bfloat16
            or weight.device.type != "kilo48"
            or weight.device.index not in (None, 0)
            or weight.dim() != 2
            or not weight.is_contiguous()
            or tuple(weight.shape)
            != (descriptor_b.shape[0], descriptor_a.shape[1])
            or descriptor_a.shape[0] != descriptor_b.shape[1]
        ):
            raise ValueError(f"incompatible LoRA pair for {target!r}")
        if target in targets:
            raise ValueError(f"duplicate LoRA target: {target!r}")
        targets.add(target)
        entries.append(
            (target, source_a, descriptor_a, source_b, descriptor_b)
        )
    if paired_b != sources_b:
        raise ValueError("LoRA checkpoint contains an unpaired B weight")
    if not entries:
        raise ValueError("LoRA checkpoint contains no compatible pairs")
    return entries


def _lora_chunks(entries: list[tuple]) -> list[list[tuple]]:
    chunks = []
    chunk = []
    chunk_bytes = 0
    for entry in entries:
        payload = entry[2].nbytes + entry[4].nbytes
        if payload > _LORA_CHUNK_BYTES:
            raise ValueError(f"LoRA pair exceeds chunk budget: {entry[0]!r}")
        if chunk and chunk_bytes + payload > _LORA_CHUNK_BYTES:
            chunks.append(chunk)
            chunk = []
            chunk_bytes = 0
        chunk.append(entry)
        chunk_bytes += payload
    if chunk:
        chunks.append(chunk)
    return chunks


def _fuse_lora_exact_(
    state_dict: dict,
    path: str,
    strength: float,
    physical_device: int | None = None,
) -> None:
    if not math.isfinite(strength):
        raise ValueError("LoRA strength must be finite")
    if strength == 0:
        return
    if physical_device is None:
        physical_device = max(range(2), key=_free_vram)
    if physical_device not in (0, 1):
        raise ValueError("LoRA fusion device must be cuda:0 or cuda:1")
    device = torch.device("cuda", physical_device)
    info = os.stat(path)
    for chunk in _lora_chunks(_lora_plan(path, state_dict)):
        payload = sum(entry[2].nbytes + entry[4].nbytes for entry in chunk)
        working = max(state_dict[entry[0]].nbytes for entry in chunk)
        granularity = torch.kilo48.get_device_properties().granularity_bytes
        logical_half = (
            (working + 2 * granularity - 1) // (2 * granularity)
        ) * granularity
        required = [logical_half + (72 << 20)] * 2
        required[physical_device] += payload + working
        for index in range(2):
            free = _free_vram(index)
            if free - required[index] < _MINIMUM_FREE_VRAM:
                raise RuntimeError(
                    f"LoRA fusion would leave less than 3 GiB free on cuda:{index}"
                )

        loaded = {}
        destinations = []
        offsets = []
        for _, source_a, descriptor_a, source_b, descriptor_b in chunk:
            for source, descriptor in (
                (source_a, descriptor_a),
                (source_b, descriptor_b),
            ):
                tensor = torch.empty(
                    descriptor.shape, dtype=torch.bfloat16, device=device
                )
                loaded[source] = tensor
                destinations.append(tensor)
                offsets.append(descriptor.file_offset)
        torch.ops.kilo48.read_file_exact_many_(
            destinations,
            path,
            offsets,
            info.st_dev,
            info.st_ino,
            info.st_size,
            info.st_mtime_ns,
        )

        for target, source_a, _, source_b, _ in sorted(
            chunk, key=lambda entry: state_dict[entry[0]].nbytes, reverse=True
        ):
            weight = state_dict[target]
            delta = torch.matmul(loaded[source_b].mul_(strength), loaded[source_a])
            logical_delta = torch.empty_like(weight).copy_(delta)
            weight.add_(logical_delta)
            del logical_delta, delta
        del loaded, destinations
        with torch.cuda.device(device):
            torch.cuda.empty_cache()


def _refuse_lora_exact_(
    state_dict: dict,
    checkpoint_path: str,
    lora_path: str,
    strength: float,
    physical_device: int | None = None,
) -> None:
    """Replace LoRA targets with exact ``base + strength * delta`` weights."""
    if not math.isfinite(strength):
        raise ValueError("LoRA strength must be finite")
    if physical_device is None:
        physical_device = max(range(2), key=_free_vram)
    if physical_device not in (0, 1):
        raise ValueError("LoRA fusion device must be cuda:0 or cuda:1")

    checkpoint_before = os.stat(checkpoint_path)
    lora_before = os.stat(lora_path)
    base_descriptors = read_header(checkpoint_path)[1]
    lora_entries = _lora_plan(lora_path, state_dict)
    checkpoint_info = os.stat(checkpoint_path)
    lora_info = os.stat(lora_path)
    identity = lambda info: (  # noqa: E731
        info.st_dev,
        info.st_ino,
        info.st_size,
        info.st_mtime_ns,
    )
    if (
        identity(checkpoint_before) != identity(checkpoint_info)
        or identity(lora_before) != identity(lora_info)
    ):
        raise RuntimeError("LoRA source identity changed during preflight")

    mapping = LTXV_MODEL_COMFY_RENAMING_MAP.with_additional_allowed_keys(
        frozenset(state_dict)
    )
    base_by_target = {}
    for source, descriptor in base_descriptors.items():
        target = mapping.apply_to_key(source)
        if target is None:
            continue
        if target in base_by_target:
            raise ValueError(f"duplicate base weight for LoRA target {target!r}")
        base_by_target[target] = descriptor

    plan = []
    for target, _, descriptor_a, _, descriptor_b in lora_entries:
        descriptor_base = base_by_target.get(target)
        weight = state_dict[target]
        if (
            descriptor_base is None
            or descriptor_base.dtype != "BF16"
            or tuple(descriptor_base.shape) != tuple(weight.shape)
            or descriptor_base.nbytes != weight.nbytes
        ):
            raise ValueError(f"incompatible base weight for LoRA target {target!r}")
        plan.append(
            (
                target,
                descriptor_base,
                descriptor_a,
                descriptor_b,
            )
        )

    device = torch.device("cuda", physical_device)
    largest = max(
        2 * entry[1].nbytes + entry[2].nbytes + entry[3].nbytes
        for entry in plan
    )
    required = [72 << 20, 72 << 20]
    required[physical_device] += largest
    for index in range(2):
        if _free_vram(index) - required[index] < _MINIMUM_FREE_VRAM:
            raise RuntimeError(
                f"absolute LoRA fusion would leave less than 3 GiB free on cuda:{index}"
            )

    for target, descriptor_base, descriptor_a, descriptor_b in sorted(
        plan, key=lambda entry: entry[1].nbytes, reverse=True
    ):
        pair_required = [72 << 20, 72 << 20]
        pair_required[physical_device] += (
            2 * descriptor_base.nbytes
            + descriptor_a.nbytes
            + descriptor_b.nbytes
        )
        for index in range(2):
            if _free_vram(index) - pair_required[index] < _MINIMUM_FREE_VRAM:
                raise RuntimeError(
                    f"absolute LoRA fusion would leave less than 3 GiB free on cuda:{index}"
                )
        base = torch.empty(
            descriptor_base.shape, dtype=torch.bfloat16, device=device
        )
        a = torch.empty(descriptor_a.shape, dtype=torch.bfloat16, device=device)
        b = torch.empty(descriptor_b.shape, dtype=torch.bfloat16, device=device)
        torch.ops.kilo48.read_file_exact_many_(
            [base],
            checkpoint_path,
            [descriptor_base.file_offset],
            checkpoint_info.st_dev,
            checkpoint_info.st_ino,
            checkpoint_info.st_size,
            checkpoint_info.st_mtime_ns,
        )
        torch.ops.kilo48.read_file_exact_many_(
            [a, b],
            lora_path,
            [descriptor_a.file_offset, descriptor_b.file_offset],
            lora_info.st_dev,
            lora_info.st_ino,
            lora_info.st_size,
            lora_info.st_mtime_ns,
        )
        fused = torch.matmul(b.mul_(strength), a)
        fused.add_(base)
        state_dict[target].copy_(fused)
        del base, a, b, fused
        with torch.cuda.device(device):
            torch.cuda.empty_cache()

    torch.kilo48.synchronize()


class Kilo48LoraSafetensorsModelStateDictLoader(
    Kilo48SafetensorsModelStateDictLoader
):
    """Load the BF16 transformer and fuse a LoRA one bounded VRAM chunk at a time."""

    def __init__(self, lora_path: str, strength: float) -> None:
        self._lora_path = lora_path
        self._strength = strength

    def load(
        self,
        path: str | list[str],
        sd_ops: SDOps | None = None,
        device: torch.device | None = None,
    ) -> StateDict:
        state = super().load(path, sd_ops, device)
        _fuse_lora_exact_(state.sd, self._lora_path, self._strength)
        return state


class ExactCudaSafetensorsModelStateDictLoader(StateDictLoader):
    """Load selected checkpoint payloads directly into physical CUDA VRAM."""

    metadata = staticmethod(_metadata)

    def load(
        self,
        path: str | list[str],
        sd_ops: SDOps | None = None,
        device: torch.device | None = None,
    ) -> StateDict:
        requested_device = (
            torch.device("cuda") if device is None else torch.device(device)
        )
        if requested_device.type != "cuda":
            raise ValueError("physical AIS LTX weights must be loaded on a CUDA device")
        if requested_device.index is None:
            requested_device = torch.device("cuda", torch.cuda.current_device())
        if requested_device.index not in (0, 1):
            raise ValueError(
                "physical AIS LTX weights must be loaded on cuda:0 or cuda:1"
            )
        return _load_exact(path, sd_ops, requested_device)


def kilo48_ltx_builder(
    path: str,
    lora_path: str | None = None,
    lora_strength: float = 0.0,
) -> SingleGPUModelBuilder:
    """Build only the full-precision LTX transformer directly on ``kilo48:0``."""
    loader = (
        Kilo48SafetensorsModelStateDictLoader()
        if lora_path is None
        else Kilo48LoraSafetensorsModelStateDictLoader(
            lora_path, lora_strength
        )
    )
    with torch.device("meta"):
        probe = LTXModelConfigurator.from_config(loader.metadata(path))
    allowed_keys = frozenset(probe.state_dict())
    del probe
    mapping = LTXV_MODEL_COMFY_RENAMING_MAP.with_additional_allowed_keys(allowed_keys)
    return SingleGPUModelBuilder(
        LTXModelConfigurator,
        path,
        model_sd_ops=mapping,
        model_loader=loader,
    )


__all__ = [
    "ExactCudaSafetensorsModelStateDictLoader",
    "Kilo48LoraSafetensorsModelStateDictLoader",
    "Kilo48SafetensorsModelStateDictLoader",
    "_fuse_lora_exact_",
    "_refuse_lora_exact_",
    "kilo48_ltx_builder",
    "load_exact_placed",
]
