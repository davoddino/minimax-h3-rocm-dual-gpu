# Draft post for X

Do not publish this draft until the clean reproduction and license gates pass.
Replace the placeholders and attach a short sample only after checking its
publication rights.

## Short version — Italian

Abbiamo fatto girare MiniMax H3 localmente su 2x RX 7900 XTX con ROCm: DiT
INT8 ConvRot diviso tra le due GPU, caricamento senza materializzare l'intero
checkpoint in RAM CPU, decode video/audio per owner e upscale SeedVR2 a 1440p.

Non è una promessa “48 GB magici”: è un research snapshot con codice, hash,
tempi, failure e limiti riproducibili. H3: ~23m58s per 5.17 s; pipeline neurale
completa: ~1h28m. Un solo run, nessun claim di scaling.

Codice/evidence: [REPO_URL]
Sample: [VIDEO_URL]

## Thread — English

**1/5**

We got MiniMax H3 running locally on 2x Radeon RX 7900 XTX with ROCm, then
restored the 1344x768 result to 2560x1440 with SeedVR2.

This is not “two GPUs magically become one 48 GB GPU.” It is explicit
owner-local placement, tensor-parallel DiT execution, and phase-based model
residency.

**2/5**

What changed:

- offline INT8 ConvRot sharding without dequant/requant;
- direct bounded reads into owner allocations instead of a full CPU
  state-dict;
- two-rank attention/MLP with P2P root reduction and broadcast;
- lifecycle leases, event acknowledgements, rollback and fail-closed gates;
- bounded 9-frame SeedVR2 windows.

**3/5**

Observed result on the originating stack:

- H3: 1344x768, 124 frames, 24 fps, stereo audio;
- 23m58s for the native 20-step generation;
- 64m11s for SeedVR2 + final encode;
- 2560x1440 HEVC Main10 master, full decode passed.

One sample only. No speedup or universal AMD claim.

**4/5**

We are publishing the uncomfortable parts too: one invalid large-shape
preflight recovered, external temporal-window seam risk, and a global page-out
event during ComfyUI + PNG + x265 overlap even though both job cgroups reported
zero swap.

Good output does not automatically mean a promoted system.

**5/5**

The repository includes the exact ComfyUI patch, frozen native source,
fixed-contract SeedVR2 runner, evidence ledger, Italian architecture deep dive,
and an A/B optimization roadmap.

Clean rebuild first; release claims second.

[REPO_URL]
[VIDEO_URL]
