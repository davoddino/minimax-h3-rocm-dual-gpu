import torch


_EXPECTED_TORCH = "2.12.0+rocm7.14.0"
if torch.__version__ != _EXPECTED_TORCH:
    raise RuntimeError(
        f"torch-kilo48 requires torch {_EXPECTED_TORCH}; found {torch.__version__}"
    )

_backend = torch._C._get_privateuse1_backend_name()
if _backend != "privateuseone":
    raise RuntimeError(f"PrivateUse1 is already owned by backend {_backend!r}")

from . import _C  # noqa: E402,F401
from . import device  # noqa: E402
from .safetensors import load_file as load_safetensors  # noqa: E402

torch.utils.rename_privateuse1_backend("kilo48")

torch._register_device_module("kilo48", device)
torch.utils.generate_methods_for_privateuse1_backend(for_storage=True)


def runtime_status() -> str:
    return _C.runtime_status()


__all__ = ["load_safetensors", "runtime_status"]
