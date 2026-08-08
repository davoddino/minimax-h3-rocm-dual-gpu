# MiniMax H3 on dual RDNA3 GPUs

Evidence-first research on running MiniMax H3 FL2VA INT8 ConvRot across two
AMD Radeon RX 7900 XTX cards with ROCm, then restoring the result to 1440p
with SeedVR2.

> **Current status: research snapshot, not a one-click release.** One complete
> 5.17-second clip ran successfully on the originating KiloLab machine. The
> exact ComfyUI patch and native source used by that machine are now frozen in
> this repository. The machine-specific quality canary is not bundled; its
> hash and 1344x768/124-frame overrides are preserved as a sanitized runtime
> contract. A clean rebuild has not yet reproduced the H3 run. The
> packaged SeedVR2 runner has passed CPU/static checks and still needs its own
> clean runtime revalidation.

This repository exists to teach what worked, preserve the exact evidence, and
make the remaining engineering work reviewable. It does not claim universal
AMD support, 48 GiB of transparent VRAM, linear multi-GPU scaling, zero-copy
loading, or a `10x` speedup.

## What was demonstrated

| Stage | Observed result | Evidence level |
| --- | --- | --- |
| H3 generation | 1344x768, 124 frames, 24 fps, stereo audio stream | Runtime-tested once on the originating stack |
| H3 DiT placement | Two owner-local rank shards on physical GPU 0 and GPU 1 | Runtime owner-placement checks passed; scaling not measured |
| SeedVR2 restoration | 2560x1440, 124 frames, HEVC Main 10 + copied AAC | One artifact fully decoded and structurally verified |
| Host bounds | H3 cgroup peak 3.0 GiB; upscale runner peak 2.9 GiB; each reported 0 B swap | Process evidence passed, but global page-out occurred |
| Reproduction elsewhere | Not yet performed | **Open gate** |

The final artifact SHA-256 is
`29bf53959ac847fc7367945c87a15cbf871f0097821c12185042d7e6aa271f7b`.
Generated media and model weights are intentionally excluded from Git.

## The important idea

The successful path did not keep every H3 component resident at once. That is
not possible within one 24 GiB card for this exact stack: the encoder is about
15.7 GB, DiT rank 0 about 11.3 GB, and video VAE about 5.2 GB before runtime
working memory.

Instead, it used explicit phases:

1. encode the prompt on GPU 0, then release the encoder;
2. load two pre-sharded DiT owners and execute every transformer block across
   GPU 0 and GPU 1;
3. release the DiT pair;
4. decode video on GPU 0 and audio on GPU 1;
5. run SeedVR2 in bounded temporal windows and encode the selected frames.

The direct loader avoids materializing the complete checkpoints as ordinary
CPU tensors before GPU placement. It does **not** prove a literal zero-copy
disk-to-VRAM path: filesystem cache, driver staging and I/O buffers still need
to be measured separately.

The detailed Italian walkthrough is in
[`docs/how-it-works.it.md`](docs/how-it-works.it.md).

## Repository map

```text
h3/
  patches/       exact 19-file ComfyUI diff recovered from the runtime host
  reference/     exact native/backend and offline-sharder research sources
  runtime-observation.json  sanitized contract of the omitted quality canary
seedvr2/
  seedvr2_upscale.py
  workflows/     fixed 1344x768 -> 2560x1440 API workflow
docs/            architecture, reproduction, memory incident and next A/B work
evidence/        sanitized hashes, timings and claims ledger
tests/           CPU-only publication gates
```

## Safe first checks

These commands do not import Torch, contact ComfyUI, or touch a GPU:

```bash
python3 seedvr2/seedvr2_upscale.py --self-check
python3 tests/test_repository.py
# With a separate clean pinned ComfyUI checkout:
python3 tests/verify_comfy_patch.py /path/to/ComfyUI
```

Do not attempt the H3 runtime from this snapshot yet. The public entry remains
fail-closed, the tested canary used a private research entry, and the next
required gate is a clean build from the frozen sources. See
[`STATUS.md`](STATUS.md) and [`docs/reproducibility.md`](docs/reproducibility.md).

## Model access

No MiniMax H3 or SeedVR2 weights, derived shards, authorization email, access
token, generated media, or private machine path is included. Obtain the model
from its official publisher, accept the applicable terms, and secure any
authorization required for your territory and use case. One organization's
authorization is not transferable to repository users.

## Network and machine safety

The bundled runner accepts a loopback ComfyUI URL only. ComfyUI nodes execute
Python code; do not expose an unauthenticated instance to an untrusted network.
Before any GPU gate, inspect current KFD clients and use an idle pair. Never
kill unrelated jobs merely to gain exclusivity.

## Upstream and license status

The ComfyUI patch targets commit
[`344b43989e8c56b5bb4a66cf028c834192ab59dd`](https://github.com/comfyanonymous/ComfyUI/tree/344b43989e8c56b5bb4a66cf028c834192ab59dd).
The working repository license is GPL-3.0 to remain compatible with that
derived patch. Model licenses remain completely separate. Third-party origins
and boundaries are recorded in [`THIRD_PARTY.md`](THIRD_PARTY.md). A public
push is intentionally blocked until the code owner confirms this choice, the
remaining third-party review closes, and the clean reproduction gate passes.
