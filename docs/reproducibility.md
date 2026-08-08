# Reproducibility contract

The repository currently preserves an exact research state. It does not yet
offer a supported H3 installer.

## Frozen inputs

| Item | Pin |
| --- | --- |
| ComfyUI base | `344b43989e8c56b5bb4a66cf028c834192ab59dd` |
| Exact 19-file H3 patch | SHA-256 `14494b632232001875ca0d23b8e9d8e9ba228aacbea2ab4c63e1392d4a2946b2` |
| Exact runtime `backend.cpp` | SHA-256 `9b98b760763c5295c6adeb449db96e5464b2cff1edfc3ea5a14848c145dc9aae` |
| Observed native DSO, not included | SHA-256 `264baf4f65dacbe0a3d2365f7882391b2396b193f27398c6d4f84ae36b14320e` |
| Exact quality canary, not included | SHA-256 `5eaa4e536201331d120624fda4dc0cf2689a7933f1a0caf5bd6d76d221be3287`; sanitized behavior in `h3/runtime-observation.json` |
| Python | 3.12.3 |
| Torch | `2.12.0+rocm7.14.0` |
| HIP runtime | `7.14.60850` |
| comfy-kitchen | `0.2.27`, HIP backend selected first |
| Hardware | two RX 7900 XTX with bidirectional peer access |
| MiniMax model revision | `Comfy-Org/MiniMax-H3@eb8a16107c595128b3a578f82d2ce2f75920c355` |

The patch was reconstructed by applying the full working-tree diff from the
runtime host to a clean checkout of the pinned commit. All 19 resulting file
SHA-256 values matched the runtime host byte for byte.

That does not make the bundle a complete executable reproduction. The stock
patched orchestrator defaults to 608x352 and 5 frames. The omitted canary
mutated it to 1344x768 and 124 frames, set the prompt and seed, sealed the
environment and called the private entry. Those changes are explicit in
`h3/runtime-observation.json`; the future public harness must implement them as
validated parameters rather than hidden global mutation.

## Model manifest

Model names, sizes and hashes live in
[`h3/model-manifest.json`](../h3/model-manifest.json). They are verification
data, not download authorization. The repository never stores the files or
derived rank shards.

## CPU-only verification

From this repository:

```bash
python3 tests/test_repository.py
python3 seedvr2/seedvr2_upscale.py --self-check
```

To apply the patch in a disposable clone and verify all 19 resulting hashes,
first prepare a clean pinned ComfyUI checkout, then run:

```bash
git clone https://github.com/comfyanonymous/ComfyUI.git /tmp/ComfyUI-h3-check
git -C /tmp/ComfyUI-h3-check checkout 344b43989e8c56b5bb4a66cf028c834192ab59dd
python3 tests/verify_comfy_patch.py /tmp/ComfyUI-h3-check
```

This is a static check. It does not authorize importing the native extension
or touching a GPU.

## Why there is no H3 run command yet

The exact runtime used all of the following research-only assumptions:

- a native PrivateUse1 backend implementing KILO48 allocation and AIS reads;
- an exact two-GPU topology;
- a private `_execute_unpublished_t2va_5f` entry;
- machine-specific environment, overlay and lifecycle admission;
- a model-manager-empty precondition;
- fixed prompt, seed and output contract in the evidence canary.

Publishing those assumptions as a “quick start” would be misleading and could
leave a GPU process in an undefined lifecycle state. The next implementation
step is a clean native build, followed by a reviewed parameterized interface.

## Required clean reproduction sequence

1. build the frozen native sources in a new environment with the exact
   Torch/ROCm pins;
2. record compiler, linker and resulting DSO hashes;
3. apply the exact patch to a clean ComfyUI checkout;
4. verify the four model files and offline-generated shard manifest;
5. run CPU/static imports with all GPU visibility variables empty;
6. on an idle pair, run the AIS fixture on each physical owner;
7. run the 5-frame smoke test;
8. run the 124-frame quality test while recording VRAM, process RSS, cgroup
   events, PSI, global swap and KFD clients;
9. decode the complete output with `ffmpeg -xerror` and compare its contract;
10. induce lifecycle faults and prove rollback leaves no stale owners.

Only then may the README move H3 from “runtime-tested on the originating
stack” to “reproduced from this repository.”

## Evidence vocabulary

- A successful import is not a runtime test.
- A successful 5-frame run is not a quality or long-shape test.
- Correct owner placement is not simultaneous utilization or scaling.
- Zero process swap is not zero global page-out.
- A visually good clip is not a general perceptual-quality benchmark.
- A single hardware pair is not universal ROCm compatibility.
