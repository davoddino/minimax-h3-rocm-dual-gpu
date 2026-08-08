# Repository handoff

## Objective

Turn the observed MiniMax H3 dual-RX-7900-XTX run into a small, reproducible,
community-reviewable ROCm/ComfyUI project. Preserve exact evidence, keep model
data and compute on GPU where the tested semantics support it, bound host
pressure, and fail closed when ownership or lifecycle is uncertain.

Never make a universal AMD, transparent 48 GiB, zero-copy, scaling or speedup
claim without a reproducible baseline and evidence.

## Read first

1. `README.md`
2. `STATUS.md`
3. `docs/reproducibility.md`
4. `docs/how-it-works.it.md`
5. `evidence/2026-08-08-runtime-candidate.md`

## Current frontier

- The exact successful 19-file ComfyUI working-tree diff is frozen and
  clean-applies to commit `344b43989e8c56b5bb4a66cf028c834192ab59dd`.
- The exact deployment-specific quality canary is not bundled. Its SHA-256 and
  the global shape overrides required by the successful run are frozen in
  `h3/runtime-observation.json`.
- The exact native source corresponding to the observed DSO is frozen under
  `h3/reference/torch_kilo48/`; a clean build has not yet been completed.
- The successful H3 canary used a private `_unpublished` entry. Do not expose
  it as a public workflow before lifecycle and parameterization review.
- The SeedVR2 v0 runner is CPU/static-tested only after sanitization. Its fixed
  1344x768/124f/24fps to 2560x1440 contract must be runtime-revalidated.
- The observed campaign failed promotion because global page-out occurred.

## Next order

1. Rebuild the frozen native source in a clean exact-pinned environment.
2. Add a small CPU test that reconstructs and verifies the TP2 shard format.
3. Replace the private canary with one narrow public H3 runner or registered
   ComfyUI node; keep unsupported modes closed.
4. Run 5-frame smoke, then 124-frame quality, then the packaged SeedVR2 runner.
5. Instrument process, cgroup and global memory on one timeline.
6. Only after reproduction, perform the A/B work in
   `docs/optimization-roadmap.md` one variable at a time.

## Safety and publication

- Never add model weights, derived shards, tokens, authorization emails,
  generated private media or machine-specific paths.
- Do not touch a GPU without checking current clients and obtaining an idle
  pair. Do not terminate unrelated workloads to gain exclusivity.
- Never disable hardware thermal protection.
- Keep ComfyUI loopback-only by default; LAN exposure is a separate explicit
  operator decision with authentication/firewall review.
- Preserve exact hashes and failed evidence. Do not rewrite history to make a
  result look cleaner.
- Do not push a public remote until `docs/publishing-checklist.md` is complete.

Before any commit, run:

```bash
python3 -O tests/test_repository.py
python3 -O seedvr2/seedvr2_upscale.py --self-check
```
