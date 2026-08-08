# MiniMax H3 768p + SeedVR2 1440p runtime candidate

Date: 2026-08-08, Europe/Rome

Status: **runtime-tested technical candidate; not promoted**. One complete
5.1667-second artifact passed structural, decode, image-integrity and limited
visual seam checks. The campaign also caused a global host page-out event, so
it failed the memory-promotion invariant.

## Result

| Stage | Contract | Wall time | Process/cgroup evidence |
| --- | --- | ---: | --- |
| MiniMax H3 | 1344x768, 124 frames, 24 fps, H.264 + AAC stereo | 1,438.238 s | CPU 26m02.201s; 3.0G memory peak; 0B swap peak |
| SeedVR2 + encode | 2560x1440, 124 frames, 24 fps, HEVC Main10 BT.709 + copied AAC | 64m11s | CPU 34m09.591s; 2.9G memory peak; 0B swap peak |

The successful neural path took about 1h28m wall time. Setup, failed admission,
workflow revisions and idle intervals are excluded; native H3 service start to
final artifact spanned about 2h17m.

## Artifact identities

Native H3:

- size: 13,999,900 bytes;
- SHA-256: `4b8880c0fd9b5c333f307dc0489674232dbbd492f7182bd81a0a643194ec14b2`;
- seed: 1101; steps: 20;
- prompt SHA-256:
  `f284b4e9de59104079baac4e9f2cbe7ce33ea555ed4fdcbb5e516f0403761685`;
- returned video device: `cuda:0`; returned audio device: `cuda:1`.

The device assignments prove the tested owner placement, not simultaneous
two-GPU compute, scaling, or general compatibility.

SeedVR2 master:

- size: 36,191,383 bytes;
- SHA-256: `29bf53959ac847fc7367945c87a15cbf871f0097821c12185042d7e6aa271f7b`;
- HEVC Main10, `hvc1`, `yuv420p10le`, 2560x1440, 124 frames,
  24/1 fps, 5.166667 s, limited-range BT.709;
- original AAC-LC stereo audio at 32 kHz;
- complete `ffmpeg -xerror` decode passed.

Generated media is not distributed in this repository.

## Exact observed stack

- two RX 7900 XTX cards;
- ComfyUI commit `344b43989e8c56b5bb4a66cf028c834192ab59dd` plus the
  exact patch frozen in `h3/patches/`;
- machine-specific quality canary SHA-256
  `5eaa4e536201331d120624fda4dc0cf2689a7933f1a0caf5bd6d76d221be3287`,
  omitted from the public bundle; it changed the stock 608x352/5-frame module
  globals to 1344x768/124 frames before calling the private entry;
- Torch `2.12.0+rocm7.14.0`; HIP `7.14.60850`;
- SeedVR2 7B FP16 SHA-256
  `2742ca6fee63bc5cc1773f426dd4b07b78cad27f51c9ea5cd42b035e6b592252`;
- SeedVR2 VAE FP16 SHA-256
  `20678548f420d98d26f11442d3528f8b8c94e57ee046ef93dbb7633da8612ca1`.

The originating SeedVR2 runner had SHA-256
`ea3a58a5381d75fcb6baaf79ece9eec52795dafff180bb4c9ae3661cfd7d91a0` and
its workflow had SHA-256
`d5aae29db4b3ae8a255495e56a064f47cd0bd1227e87885f3f18177672babeea`.
The sanitized repository runner and workflow deliberately have different
hashes and have not yet been revalidated end to end.

This is evidence only for the exact stack. It is not a general AMD, ROCm,
ComfyUI or AIMDO compatibility claim.

## Temporal and integrity protocol

- 25 windows, each 9 frames (`4n+1`);
- two leading and two trailing context frames;
- five owned core frames per normal window, four in the final core;
- tiny 512x288 five-frame warm-up before the full-size shape;
- full-size preflight required two consecutive valid batches;
- the first full-size preflight was constant or near-constant and was rejected;
- the next two preflights were valid;
- all 25 production windows passed the luma-integrity gate first attempt.

The first bad large-shape result is an observation. The available evidence does
not prove whether AIMDO, DynamicVRAM, page faults, model initialization or
another component caused it.

## Limited seam QA

Decoded-frame `signalstats` produced:

- boundary median YDIF: 51.3604;
- non-boundary median YDIF: 47.7036;
- boundary maximum: 86.4893;
- non-boundary maximum: 92.8137;
- non-boundary p95: 73.9851.

Three boundary frames exceeded the non-boundary p95: 20, 25 and 30. Visual
inspection of each before/after pair found continuous car geometry, camera
motion, reflections and spray with no obvious cut or black frame. This is one
unblinded clip and is not proof of general temporal consistency.

## Resource incident

Both isolated jobs reported `0B` swap peak. Nevertheless, global `SwapFree`
fell from approximately 2,611,800 kB to 37,044 kB in about 21 seconds while the
SeedVR2 service remained resident and x265 read approximately 1.67 GB of PNG
intermediates. ComfyUI was stopped later, so the timestamps refute attributing
the start of the page-out event to graceful teardown.

Likely pressure sources are the overlap of resident ComfyUI, PNG page cache and
a 71-thread x265 process initially constrained below its working set. That is a
hypothesis, not a demonstrated root cause. No OOM occurred, but the global
event still makes this campaign a promotion failure.

## What this result does not establish

- universal ROCm or AMD support;
- multi-GPU SeedVR2 acceleration;
- zero-copy or disk-to-VRAM loading;
- lossless restoration or invented-detail correctness;
- absence of seams on other content or longer videos;
- quality superiority without a blinded comparison;
- a performance promotion, linear scaling or `10x` speedup.
