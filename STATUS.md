# Status and claim ledger

Date: 2026-08-08

The labels below are deliberately strict:

- **frozen**: exact bytes and hashes were captured;
- **static-tested**: CPU-only structure or syntax checks passed;
- **runtime-tested**: executed on the originating machine;
- **reproduced**: rebuilt and rerun from this repository in a clean checkout;
- **promoted**: all declared correctness, resource and rollback gates passed.

| Item | Status | Meaning |
| --- | --- | --- |
| Exact ComfyUI H3 diff | Frozen + clean-apply verified | 19 files, 6,464 insertions, 197 deletions; patch SHA-256 `14494b632232001875ca0d23b8e9d8e9ba228aacbea2ab4c63e1392d4a2946b2` |
| Exact native backend source | Frozen | Source used for the installed DSO was recovered; clean build still open |
| Exact quality canary | Hash/contract only | Full file omitted because it is deployment-specific; SHA and shape overrides are recorded in `h3/runtime-observation.json` |
| Existing H3 124-frame run | Runtime-tested | Passed only on the originating KiloLab stack |
| Public H3 ComfyUI node | Closed | The tested path called a private `_unpublished` entry; no public node is registered |
| H3 clean rebuild | **Open** | Required before a public release or installation guide |
| H3 fresh-install run | **Open** | Required after clean rebuild; first 5 frames, then 124 frames |
| Persistent whole H3 model | Unsupported | Encoder + DiT + VAE cannot all remain resident within the tested 24 GiB owner |
| Phase-campaign persistence | Design candidate | Load once per phase for a small campaign; not implemented or benchmarked |
| Packaged SeedVR2 runner | Static-tested | Exact fixed contract and safety gates pass; sanitized v0 has not run end-to-end yet |
| Existing 1440p artifact | Runtime-tested | Full decode and structural checks passed |
| Host-memory promotion | **Failed** | A global page-out event occurred despite zero job-cgroup swap peaks |
| Performance claim | None | Single run only; no baseline, scaling study or statistically valid comparison |

## Release gates

The first public release remains **NO-GO** until all of these pass:

1. build the frozen native source in a clean ROCm 7.14 environment;
2. apply the frozen patch to the pinned ComfyUI commit and verify every result
   hash;
3. replace the omitted machine-specific canary and private entry with a
   reviewed parameterized/public
   interface while retaining fail-closed behavior;
4. run a 5-frame GPU smoke test and a 124-frame quality test from the clean
   install;
5. reproduce memory, swap, VRAM, output-decode and fault-cleanup evidence;
6. finish third-party and model-license review.
