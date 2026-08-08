# Frozen reference sources

These files preserve exact research inputs. They are not a supported package.

`torch_kilo48/` corresponds to the native source tree used to build the DSO
observed in the successful H3 run. The installed DSO itself is excluded. The
source includes the broader KILO48 PrivateUse1 allocator and operations because
the narrow AIS operation has not yet been extracted cleanly.
Its separate [`BUILD.md`](torch_kilo48/BUILD.md) records the exact package and
compiler pins; the frozen `pyproject.toml` is not a self-contained build spec.

`sharder/` contains the offline TP2 transform and three helper modules from the
originating research tree. Their current naming and manifest semantics still
say `build_only`; do not present them as a supported runtime preparation tool.

The hashes in `source-manifest.json` are the publication boundary. A future
cleanup may replace these sources with a smaller reviewed implementation, but
must keep this snapshot available as evidence or preserve it in a tagged
archive.
