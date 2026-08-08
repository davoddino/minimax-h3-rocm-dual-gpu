# Publishing checklist

The repository may be initialized and reviewed locally. Do not create a public
remote or announce a release until every blocking box is checked.

## Technical

- [x] Freeze exact ComfyUI working-tree diff from the successful host.
- [x] Verify all 19 patched files byte-for-byte against that host.
- [x] Freeze exact native source used to build the observed DSO.
- [x] Preserve timings, hashes, output contract and memory incident.
- [x] Package a fixed, loopback-only SeedVR2 reference runner.
- [ ] Rebuild the native extension from a clean environment.
- [ ] Replace the private H3 canary entry with a reviewed public interface.
- [ ] Re-run 5-frame and 124-frame H3 gates from the clean checkout.
- [ ] Re-run the packaged SeedVR2 runner end to end.
- [ ] Run a second-host reproduction if hardware is available.

## Legal and privacy

- [ ] Confirm repository license with the code owner.
- [ ] Verify the exact licenses of pinned ComfyUI and comfy-kitchen artifacts.
- [ ] Verify how upstream notices must be reproduced.
- [x] Exclude all model weights and derived shards.
- [x] Exclude the private authorization letter and applicant details.
- [ ] Review generated media rights before linking a sample.
- [ ] Run the final secret/path/IP/email scan on the Git index.

## Communication

- [ ] Replace `[REPO_URL]` and `[VIDEO_URL]` in the X draft.
- [ ] Say “tested once on 2x RX 7900 XTX,” not “works on every AMD GPU.”
- [ ] Say 1440p/QHD, not native 2K or 4K.
- [ ] Separate H3 generation time from SeedVR2/encoding time.
- [ ] Mention the global page-out incident and lack of scaling baseline.
- [ ] Link the evidence and optimization roadmap.
- [ ] Tag the first reproducible state only after all blocking gates pass.
