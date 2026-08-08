import os
from pathlib import Path

import _rocm_sdk_core
rocm_sdk = Path(_rocm_sdk_core.__file__).parent
os.environ["ROCM_HOME"] = str(rocm_sdk)
os.environ.setdefault("CXX", str(rocm_sdk / "lib/llvm/bin/clang++"))
os.environ.setdefault("MAX_JOBS", "1")
os.environ.setdefault("PYTORCH_ROCM_ARCH", "gfx1100")

from setuptools import setup  # noqa: E402
from torch.utils.cpp_extension import BuildExtension, CppExtension  # noqa: E402


setup(
    packages=["torch_kilo48"],
    ext_modules=[
        CppExtension(
            "torch_kilo48._C",
            ["csrc/backend.cpp", "csrc/kernels.hip"],
            include_dirs=[str(rocm_sdk / "include")],
            library_dirs=[str(rocm_sdk / "lib")],
            libraries=["c10_hip", "torch_hip"],
            define_macros=[("__HIP_PLATFORM_AMD__", None)],
            extra_compile_args={
                "cxx": ["-O0", "-g0"],
                "nvcc": ["-O2", "-g0"],
            },
            extra_link_args=[
                f"-Wl,-rpath,{rocm_sdk / 'lib'}",
                "-l:libamdhip64.so.7",
                "-l:libhsa-runtime64.so.1",
            ],
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)
