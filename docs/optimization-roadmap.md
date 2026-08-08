# Optimization roadmap — hypotheses only

No item in this document is implemented or claimed as a speedup. Each change
must be tested one variable at a time against the frozen baseline.

## Ranked opportunities

| Priority | Experiment | Expected value | Risk |
| --- | --- | --- | --- |
| P0 | Instrument teardown, RSS, page cache, PSI and global swap | Removes the largest stability uncertainty | Low |
| P1 | H3 phase-resident campaign, starting with two shots | Avoids repeated large model loads | Medium |
| P1 | Rework external SeedVR2 windows and measure every seam | Higher temporal quality, possibly less duplicated work | Medium |
| P1 | Bound x265 pools and frame threads | Lower RAM pressure with easy rollback | Low |
| P2 | Run independent SeedVR2 shots one per physical GPU | Higher production throughput | Medium |
| P2 | Remove duplicated PNG retention, then test `image2pipe` | Less disk/page-cache pressure | Low/medium |
| P2 | Hardware HEVC Main10 preview via VCN/VAAPI | Faster previews; master remains x265 initially | Medium |
| P3 | Controlled AIMDO/DynamicVRAM caching study | Potentially less allocation churn | High |
| P4 | `torch.compile` on the real fixed shape | Unknown; compile and recompile cost may dominate | High |
| P4 | Sequence-parallel SeedVR2 on one clip | Potential benefit but no validated ROCm/Comfy path yet | High |

## A/B protocol

### A. Observe before changing

Record on one timeline:

- phase start/end and unload calls;
- `memory.current`, `memory.peak`, `memory.events` and cgroup swap;
- system `MemAvailable`, `SwapFree`, PSI, `pswpout`, `pgscan`, `pgsteal`;
- per-device VRAM and utilization;
- output publish, encoder start and service teardown.

This separates output draining from GPU object destruction and prevents
post-hoc causal stories.

### B. H3 phase persistence

Compare one shot with two sequential shots while loading each component once
per phase. Measure load time, latency per shot, peak VRAM/RAM, and exact
rollback behavior if shot two fails. Do not enable tensor batching yet.

### C. SeedVR2 temporal windows

Baseline: 9 frames, 2 context, 5 owned. Compare:

1. 13 frames, 4 context, 5 owned;
2. a larger external window while delegating temporal subdivision to the
   native SeedVR2 chunk/merge nodes;
3. an explicit blend only if it does not double-blur real motion.

Evaluate all 24 boundaries with the same temporal metrics and blinded visual
inspection at normal playback speed.

### D. Encoder RAM

Keep CRF, preset and color metadata identical. Compare x265 automatic threads
with `pools=4/frame-threads=2` and `pools=2/frame-threads=1`. Record wall time,
peak RSS, global page-out and output hashes/quality metrics.

### E. Intermediate frames

First replace duplicate copies with move/reflink where safe and delete context
frames immediately. Only then test one persistent FFmpeg `image2pipe` process
with explicit backpressure. Raw `rgb48le` streaming is a later experiment
because a blocked encoder can otherwise retain a large producer buffer.

### F. Multi-GPU upscale throughput

After H3 releases both devices completely, run two isolated SeedVR2 processes,
one shot per GPU. This tests throughput parallelism without inventing a new
single-clip distributed algorithm. Sequence parallelism comes later.

### G. Hardware preview encoding

The RX 7900 family advertises HEVC 4:2:0 10-bit encode support. First verify
that the installed Mesa/VAAPI stack actually exposes Main10. Compare at equal
bitrate or perceptual quality. Keep the archival master on x265 until evidence
supports a change.

## Stop conditions

Reject an optimization if it:

- changes output shape, fps, color contract or seed without being the tested
  variable;
- silently uses host offload or swap;
- weakens lifecycle acknowledgement or rollback;
- requires disabling thermal protection;
- produces only a faster first run but regresses steady-state or recovery;
- cannot be reproduced from recorded commands and hashes.

## Primary references

- [ComfyUI at the tested base commit](https://github.com/comfyanonymous/ComfyUI/tree/344b43989e8c56b5bb4a66cf028c834192ab59dd)
- [Official ComfyUI MiniMax H3 workflows](https://docs.comfy.org/tutorials/video/minimax/minimax-h3)
- [comfy-aimdo upstream](https://github.com/Comfy-Org/comfy-aimdo)
- [Official SeedVR2 repository](https://github.com/ByteDance-Seed/SeedVR)
- [PyTorch `torch.compile` documentation](https://docs.pytorch.org/docs/stable/generated/torch.compile.html)
- [Linux cgroup v2 memory interface](https://docs.kernel.org/admin-guide/cgroup-v2.html)
- [FFmpeg formats documentation](https://ffmpeg.org/ffmpeg-formats.html)
- [x265 CLI and threading documentation](https://x265.readthedocs.io/en/3.2.1/cli.html)
- [AMD Radeon video encode capabilities](https://www.amd.com/en/products/graphics/radeon-for-creators/video-editing.html)
