# SeedVR2 bounded 1440p/QHD runner

Status: narrow v0 reference implementation. It packages the validated shape
contract; it is not a general video upscaler and it makes no universal hardware,
quality or memory claim.

The packaged runner is CPU/static-tested and has not yet been revalidated end
to end. Exact packaged and originating-runtime hashes are separated in
`seedvr2/manifest.json`.

## Fixed contract

Input:

- one 1344x768 video stream;
- exactly 124 frames at 24/1 fps;
- exactly one audio stream whose duration matches the 5.1667-second video
  contract within 50 ms.

Output:

- 2560x1440 QHD/1440p, not DCI 2K;
- exactly 124 frames at 24/1 fps, or 5.1667 seconds;
- HEVC Main 10, yuv420p10le, hvc1, BT.709 limited range;
- source audio packets are copied and bounded to the fixed clip duration,
  while source metadata and chapters are stripped;
- mode 0600 and atomic no-overwrite publication.

The input is center-cropped while changing from 1.75:1 to 16:9. This can remove
a small amount at the top and bottom. The 16-bit PNG intermediates and 10-bit
output container do not create ground-truth detail or prove 16-bit source
information.

## Dependencies

- Python 3.10 or newer;
- ffmpeg and ffprobe on PATH, with FFV1, zscale and libx265;
- a running same-host ComfyUI server reachable only through loopback;
- a ComfyUI tree whose input, output and models directories are visible to both
  the runner and server under the same root and user account;
- Comfy core nodes for SeedVR2, LoadVideo, GetVideoComponents,
  SaveImageAdvanced, tiled VAE encode/decode and temporal chunk/merge.

Pin and record the exact ComfyUI commit used for evidence. The bundled workflow
uses node contracts present in comfy-core 0.27.0 and 0.28.0; saying “latest
ComfyUI” is not a reproducibility statement.

Install the official ComfyUI repacks from:

- https://huggingface.co/Comfy-Org/SeedVR2

Required files:

| Destination under ComfyUI | Bytes | SHA-256 |
| --- | ---: | --- |
| models/diffusion_models/seedvr2_7b_fp16.safetensors | 16,480,583,960 | 2742ca6fee63bc5cc1773f426dd4b07b78cad27f51c9ea5cd42b035e6b592252 |
| models/vae/seedvr2_ema_vae_fp16.safetensors | 501,324,814 | 20678548f420d98d26f11442d3528f8b8c94e57ee046ef93dbb7633da8612ca1 |

The runner verifies both size and full SHA-256 before a real run. Hashing the
16.5 GB model adds a full sequential read and must be included in timing and
system-pressure observations.

## CPU-only contract check

From the repository root:

    python3 seedvr2/seedvr2_upscale.py --self-check

This parses the workflow, checks exact node and quality settings, proves that
the 25-window plan owns frames 0 through 123 exactly once, validates the first
and final padded windows, exercises loopback URL rejection, and tests ComfyUI
output-path traversal rejection in a private temporary directory. It does not
import Torch, contact ComfyUI or touch a GPU.

## Run

    python3 seedvr2/seedvr2_upscale.py \
      input.mp4 output-qhd.mp4 \
      --comfy-root /absolute/path/to/ComfyUI \
      --comfy-url http://127.0.0.1:8190

The output and its parent must not already contain the requested output path.
The runner refuses LAN, wildcard, DNS, `localhost` and credential-bearing
ComfyUI URLs; use a literal loopback address such as `127.0.0.1`. It is
intentionally not a remote upload client: the runner writes scratch segments
inside an owner-only random subdirectory of the same-host ComfyUI input tree.

## What the integrity gates do

The runner submits a five-frame low-resolution warmup, then requires two
consecutive structurally valid full-size preflight batches within four tries.
An invalid first large-shape batch was observed on the originating stack. The
preflight is a defensive response to that observation; it does not establish
page faults, dynamic mappings or another mechanism as the cause.

Production uses 25 independent nine-frame windows. Each normal window has two
context frames on each side and retains the center five frames; the last window
retains four. Failed batches get at most three attempts. Every generated frame
must expose finite luma statistics and at least a one-percent luma span.

These are corruption gates, not perceptual-quality metrics. Independent
windows reuse the seed, discard context and are joined without a cross-window
blend. The runner therefore does not prove seamless joins, full-video noise
continuity, identity preservation, correct text, absence of hallucination, or
temporal consistency beyond each local window.

## Memory and execution limits

The self-check reports a 2,412,675,072-byte host tensor plan below a 6 GiB
planning budget. That arithmetic is not an enforced or measured RSS, cgroup,
GTT, page-cache or swap limit. The runner uses host-side ffmpeg, FFV1 segments,
PNG intermediates and a CPU libx265 final encode. It makes no GPU-only,
direct-to-VRAM, zero-copy, multi-GPU, persistent-residency or universal ROCm
claim.

One observed run showed global SwapFree falling by about 2.46 GiB at 21:07:22,
before ComfyUI stopped at 21:08:46. At that time a resident ComfyUI process,
about 1.67 GB of PNG intermediates and a 71-thread x265 encode overlapped.
Runner and ComfyUI MemorySwapPeak were both zero. This is evidence of global
pressure during overlap, not evidence that teardown or any one component caused
the page-out. Causal attribution requires controlled A/B runs.

Monitor global MemAvailable and SwapFree as well as process and cgroup RSS/swap.
Treat upstream generation, SeedVR2 inference and final encoding as distinct
measurement phases and avoid unrelated concurrent workloads. This v0 begins
x265 only after SeedVR2 frame inference, but it neither stops nor unloads the
persistent ComfyUI server before encoding; it implements no performance or
resource-separation optimization.

A prompt timeout does not safely prove that a shared ComfyUI server stopped the
underlying job. Use a dedicated server and inspect its queue before cleanup or
retry.

## Privacy and security

- The final file and runner-owned temporary directory are private by default.
- Input and output scratch live under exact random owner-only run directories.
  Returned paths must stay inside that output directory, be uniquely named
  regular files owned by the current user, and must not be symlinks or hard
  links. Cleanup refuses to traverse outside the private run directory.
- Scratch frames created by ComfyUI are chmod 0600 after the API returns, but
  their initial file mode is controlled by ComfyUI until then.
- Source metadata and chapters are not copied. Audio content is copied and can
  itself contain personal or copyrighted material.
- HTTP error text and absolute output paths may appear in logs; redact logs
  before publishing them.
- Do not expose a ComfyUI instance with installed executable nodes to an
  untrusted network. This runner accepts loopback only.

## Evidence required before a claim

For every published result, record the input, output, runner and workflow
SHA-256 values; both model hashes; exact ComfyUI commit and dirty state; Python,
ffmpeg and platform versions; prompt seed; full ffprobe output; a complete
decode check; elapsed time; and global/process/cgroup memory observations.
Perceptual quality and window joins still require human A/B review at native
scale and normal playback speed.

No model weights, MiniMax H3 checkpoint, H3 authorization or generated media
is included by this component. Model terms are separate from the repository
license. Users remain responsible for obtaining every model from its official
publisher and for the licenses and rights of their own input and output media.
