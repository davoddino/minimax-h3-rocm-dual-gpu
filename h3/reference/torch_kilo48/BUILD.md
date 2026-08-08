# Frozen native build recipe

This recipe records the environment and command shape used by the originating
research build. It is evidence for a future clean rebuild, not an installation
instruction for end users. Building does not authorize importing the module or
touching a GPU.

## Exact observed toolchain

| Component | Version/setting |
| --- | --- |
| OS/Python ABI | Linux x86_64, CPython 3.12.3 |
| PyTorch | `2.12.0+rocm7.14.0` |
| `rocm-sdk-core` | `7.14.0` |
| HIP runtime | `7.14.60850` |
| setuptools | `81.0.0` |
| ninja | `1.11.1.4` |
| target architecture | `gfx1100` |
| parallel compile jobs | `1` |

The build used the `clang++` and `hipcc` shipped inside the
`rocm-sdk-core==7.14.0` package, not an arbitrary system `/opt/rocm`. The
existing `pyproject.toml` does not declare Torch or `rocm-sdk-core`; therefore
PEP 517 build isolation is unsupported for this frozen snapshot.

## Command shape

In a private scratch copy of this directory, with the exact packages already
installed in the active Python 3.12 environment:

```bash
export CUDA_VISIBLE_DEVICES=
export HIP_VISIBLE_DEVICES=
export ROCR_VISIBLE_DEVICES=
export MAX_JOBS=1
export PYTORCH_ROCM_ARCH=gfx1100

python setup.py build_ext --force \
  --build-lib ../out \
  --build-temp ../temp
```

Do not use `pip install .` or an isolated wheel build for the reproduction
gate. First record:

```bash
python -VV
python -c 'import importlib.metadata as m; print(m.version("torch")); print(m.version("rocm-sdk-core")); print(m.version("setuptools")); print(m.version("ninja"))'
```

The observed DSO was named `_C.cpython-312-x86_64-linux-gnu.so` and had
SHA-256 `264baf4f65dacbe0a3d2365f7882391b2396b193f27398c6d4f84ae36b14320e`.
A clean build must either reproduce that digest or retain the compiler/linker
logs and explain every binary difference before runtime testing.

No prebuilt DSO is distributed. The module claims PyTorch PrivateUse1 and
expects exactly two physical GPUs at runtime; importing it is a separate,
exclusive GPU gate.
