# Third-party components and license boundaries

This file is an inventory, not legal advice. Verify every referenced license
at the pinned revision before a public release.

Original repository code and documentation currently use GPL-3.0, matching the
included ComfyUI-derived patch. The code owner must confirm that choice before
the first public push.

| Component | Used here | Upstream | Expected license boundary |
| --- | --- | --- | --- |
| ComfyUI | Exact patch against pinned source | https://github.com/comfyanonymous/ComfyUI | GPL-3.0 at the pinned project revision; the patch is distributed under compatible terms |
| MiniMax H3 | User-supplied model files only | https://huggingface.co/Comfy-Org/MiniMax-H3 | Model terms are separate; no weights, shards or authorization are redistributed |
| SeedVR2 | User-supplied official repacks | https://github.com/ByteDance-Seed/SeedVR | Upstream code/model terms remain separate; no weights are redistributed |
| ComfyUI SeedVR2 repacks | Expected filenames and hashes | https://huggingface.co/Comfy-Org/SeedVR2 | Model artifacts remain outside this repository |
| Bundled SeedVR2 API workflow | Repository-authored fixed graph using ComfyUI node contracts | `seedvr2/workflows/seedvr2-7b-1440p-api.json` | GPL-3.0-only with this repository; not represented as an official upstream template |
| PyTorch / ROCm | Runtime dependencies | https://pytorch.org and https://rocm.docs.amd.com | Installed separately under their own licenses |
| comfy-kitchen | Pinned runtime dependency | ComfyUI project distribution | Installed 0.2.27 wheel metadata declares Apache-2.0; verify the upstream license file before release |
| comfy-aimdo | Present in the observed ComfyUI environment | https://github.com/Comfy-Org/comfy-aimdo | Not vendored; exact runtime role/version must be pinned during clean reproduction |
| FFmpeg / x265 | External command-line tools | https://ffmpeg.org and https://x265.readthedocs.io | Not vendored; the user's installed build determines enabled codecs and license obligations |

The repository must not contain:

- MiniMax H3 source weights or derived rank shards;
- SeedVR2 weights;
- the private MiniMax authorization letter or applicant identity;
- generated media whose publication rights have not been checked;
- prebuilt ROCm/PyTorch native binaries.

See [`COPYRIGHT.md`](COPYRIGHT.md) for the working ownership statement. It must
be confirmed by the code owner before public release.
