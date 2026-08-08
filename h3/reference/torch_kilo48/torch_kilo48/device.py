import torch
from types import SimpleNamespace

from . import _C


def _index(value=None) -> int:
    if value is None:
        return 0
    if isinstance(value, int):
        index = value
    elif isinstance(value, str) and (value == "kilo48" or value.startswith("kilo48:")):
        _, separator, raw_index = value.partition(":")
        index = 0 if not separator else int(raw_index)
    else:
        value = torch.device(value)
        if value.type != "kilo48":
            raise ValueError(f"expected a kilo48 device, got {value}")
        index = 0 if value.index is None else value.index
    if index != 0:
        raise ValueError(f"KILO48 exposes only kilo48:0, got index {index}")
    return index


def logical_device(value=0) -> torch.device:
    """Return the parsed logical device object whose repr is ``kilo48:0``."""
    return torch.device("kilo48", _index(value))


class device:
    def __init__(self, value=None):
        self.index = _index(value)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False


def is_available() -> bool:
    return _C.runtime_available()


def device_count() -> int:
    return 1 if is_available() else 0


def current_device() -> int:
    return 0


def set_device(value) -> None:
    _index(value)


def synchronize(value=None) -> None:
    _index(value)
    if not is_available():
        raise RuntimeError(_C.runtime_status())
    torch.accelerator.synchronize(0)


def get_device_properties(value=0):
    _index(value)
    if not _C.runtime_ready():
        raise RuntimeError(_C.runtime_status())
    return SimpleNamespace(
        name="KILO48 logical accelerator",
        total_memory=_C.total_memory(),
        physical_device_count=2,
        backing_chunk_bytes=_C.backing_chunk(),
        granularity_bytes=_C.granularity(),
        access_mode="local-owner",
    )


def _is_in_bad_fork() -> bool:
    return _C.runtime_bad_fork()


def manual_seed_all(seed: int) -> None:
    # KILO48 has no generator; global CPU/CUDA seeding must still remain usable.
    del seed


def initial_seed() -> int:
    raise RuntimeError("KILO48 RNG is not implemented")


def get_rng_state(device="kilo48:0"):
    _index(device)
    raise RuntimeError("KILO48 RNG state serialization is not implemented")


def set_rng_state(new_state, device="kilo48:0") -> None:
    del new_state
    _index(device)
    raise RuntimeError("KILO48 RNG state serialization is not implemented")


def init() -> None:
    if not _C.runtime_ready():
        raise RuntimeError(_C.runtime_status())


def is_initialized() -> bool:
    return _C.runtime_is_initialized() and not _is_in_bad_fork()
