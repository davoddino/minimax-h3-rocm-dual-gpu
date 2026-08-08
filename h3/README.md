# H3 dual-GPU research snapshot

This directory preserves the exact ComfyUI and native-source substrates that
produced the observed 124-frame KiloLab clip. It does **not** preserve a
complete runnable state: the exact quality canary is intentionally omitted
because it contains deployment-specific paths and controller assumptions. Its
hash and behavior-changing overrides are recorded in
`runtime-observation.json`. Nothing here is exposed as an installable ComfyUI
custom node yet.

## Contents

- `patches/comfyui-344b439-h3-dual-rocm-exact.patch` is the complete diff of
  the successful ComfyUI working tree against commit
  `344b43989e8c56b5bb4a66cf028c834192ab59dd`.
- `patch-manifest.json` records the resulting SHA-256 of every changed file.
- `model-manifest.json` records the exact model and derived-shard identities;
  none of those artifacts is included.
- `runtime-observation.json` records the omitted canary hash, the stock
  608x352/5-frame defaults and the 1344x768/124-frame runtime overrides.
- `reference/torch_kilo48/` freezes the native source corresponding to the
  installed DSO used by the run. It is a monolithic research backend, not the
  desired minimal H3 extension.
- `reference/sharder/` freezes the reviewed offline shard transform and its
  build-only helpers.

## Why the patch is squashed

The originating research tree accumulated a sequence of small, fail-closed
patches and static gates. A later audit found that eight runtime files on the
machine contained additional changes no longer reconstructible from that
historical patch stack. Publishing the old stack would therefore have produced
the wrong code.

The patch here was generated from the actual runtime working tree and verified
against all 19 final files. The historical series remains useful evidence in
the private research repository, but it is not the community installation
surface.

## Current blockers

1. rebuild `reference/torch_kilo48` cleanly and match or explain the DSO hash;
2. review whether to extract only `read_file_exact_many_` into a narrow
   `torch_h3_ais` extension;
3. consolidate the sharder helpers and remove the obsolete build-only runtime
   manifest flag;
4. replace the private `_unpublished` canary entry with a parameterized,
   registered and fail-closed interface;
5. run fresh 5-frame and 124-frame gates;
6. close the third-party license review.

Until then, use this directory for review and static reproduction only.
