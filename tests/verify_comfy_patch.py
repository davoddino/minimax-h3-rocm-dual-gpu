#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 CavadaLabs SRL
"""Apply the frozen H3 patch in a disposable clone and verify all result hashes."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile


ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = ROOT / "h3" / "patch-manifest.json"

for name in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"):
    os.environ[name] = ""


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def command(*argv: str, cwd: Path | None = None) -> str:
    result = subprocess.run(
        argv,
        cwd=cwd,
        check=False,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    if result.returncode:
        detail = result.stderr.strip() or result.stdout.strip() or "command failed"
        raise RuntimeError(f"{argv[0]} exited {result.returncode}: {detail}")
    return result.stdout


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path, help="clean local ComfyUI checkout")
    args = parser.parse_args()

    source = args.checkout.resolve(strict=True)
    require((source / ".git").exists(), "checkout is not a Git working tree")
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    base = manifest["base_commit"]
    patch = ROOT / "h3" / manifest["patch"]["path"]

    head = command("git", "rev-parse", "HEAD", cwd=source).strip()
    require(head == base, f"ComfyUI HEAD drift: {head} != {base}")
    status = command(
        "git", "status", "--porcelain=v1", "--untracked-files=all", cwd=source
    )
    require(not status, "ComfyUI checkout must be completely clean")

    with tempfile.TemporaryDirectory(prefix="verify-comfy-h3-") as temporary:
        clone = Path(temporary) / "ComfyUI"
        command("git", "clone", "--quiet", "--no-checkout", "--local", str(source), str(clone))
        command("git", "checkout", "--quiet", "--detach", base, cwd=clone)
        command("git", "apply", "--check", "--index", str(patch), cwd=clone)
        command("git", "apply", "--index", str(patch), cwd=clone)
        command("git", "diff", "--check", cwd=clone)

        changed = set(
            filter(None, command("git", "diff", "--name-only", "HEAD", cwd=clone).splitlines())
        )
        expected = manifest["result_files"]
        require(changed == set(expected), "clean-applied path set differs from the manifest")
        mismatches = {
            relative: sha256(clone / relative)
            for relative, digest in expected.items()
            if sha256(clone / relative) != digest
        }
        require(not mismatches, f"clean-applied result hash drift: {mismatches}")

    print("PASS: patch clean-apply and 19 result hashes")


if __name__ == "__main__":
    main()
