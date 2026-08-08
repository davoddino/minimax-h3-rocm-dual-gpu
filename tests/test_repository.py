#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 CavadaLabs SRL
"""CPU-only publication checks for the frozen research repository."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[1]
LARGE_SUFFIXES = {".safetensors", ".gguf", ".ckpt", ".pt", ".pth", ".mp4", ".mov", ".mkv"}
PRIVATE_MARKERS = (
    "/home/" + "kilolab",
    "192" + ".168.",
    "BEGIN OPENSSH" + " PRIVATE KEY",
    "BEGIN RSA" + " PRIVATE KEY",
    "api@" + "minimax.io",
    "david.cavada" + "@",
)


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def load_json(relative: str) -> dict:
    path = ROOT / relative
    require(path.is_file() and not path.is_symlink(), f"missing regular JSON file: {relative}")
    return json.loads(path.read_text(encoding="utf-8"))


def verify_patch() -> None:
    manifest = load_json("h3/patch-manifest.json")
    patch_info = manifest["patch"]
    path = ROOT / "h3" / patch_info["path"]
    require(path.is_file() and not path.is_symlink(), "missing exact ComfyUI patch")
    require(path.stat().st_size == patch_info["bytes"], "exact patch size drift")
    require(sha256(path) == patch_info["sha256"], "exact patch SHA-256 drift")

    source = path.read_text(encoding="utf-8")
    changed = re.findall(r"^diff --git a/(\S+) b/(\S+)$", source, flags=re.MULTILINE)
    require(len(changed) == 19, f"expected 19 patched paths, found {len(changed)}")
    require(all(left == right for left, right in changed), "patch contains a rename")
    require(set(manifest["result_files"]) == {left for left, _ in changed},
            "patch/result manifest path mismatch")


def verify_reference_sources() -> None:
    manifest = load_json("h3/reference/source-manifest.json")
    base = ROOT / "h3" / "reference"
    for relative, expected in manifest["files"].items():
        path = base / relative
        require(path.is_file() and not path.is_symlink(), f"missing reference source: {relative}")
        require(sha256(path) == expected, f"reference source hash drift: {relative}")


def verify_model_boundary() -> None:
    manifest = load_json("h3/model-manifest.json")
    require(manifest["weights_included"] is False, "model manifest opened the weights boundary")
    listed = manifest["source_files"] + manifest["derived_tp2_files"]
    require(len(listed) == 7, "model manifest artifact count drift")
    require(all(item["bytes"] > 0 and re.fullmatch(r"[0-9a-f]{64}", item["sha256"])
                for item in listed), "invalid model identity")

    forbidden = [path for path in ROOT.rglob("*") if path.is_file() and path.suffix.lower() in LARGE_SUFFIXES]
    require(not forbidden, f"large model/media artifacts entered the repository: {forbidden}")


def verify_seedvr_bundle() -> None:
    manifest = load_json("seedvr2/manifest.json")
    require(
        manifest["status"] == "cpu-static-tested-not-runtime-revalidated",
        "SeedVR2 evidence status drift",
    )
    base = ROOT / "seedvr2"
    for label, item in manifest["packaged"].items():
        path = base / item["path"]
        require(path.is_file() and not path.is_symlink(), f"missing SeedVR2 {label}")
        require(path.stat().st_size == item["bytes"], f"SeedVR2 {label} size drift")
        require(sha256(path) == item["sha256"], f"SeedVR2 {label} hash drift")


def verify_json_and_python() -> None:
    for path in ROOT.rglob("*.json"):
        if ".git" not in path.parts:
            json.loads(path.read_text(encoding="utf-8"))
    for path in ROOT.rglob("*.py"):
        if ".git" not in path.parts:
            compile(path.read_text(encoding="utf-8"), str(path), "exec")


def verify_private_markers() -> None:
    text_suffixes = {".md", ".py", ".json", ".toml", ".cpp", ".h", ".hip", ".patch"}
    for path in ROOT.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in text_suffixes or ".git" in path.parts:
            continue
        text = path.read_text(encoding="utf-8", errors="strict")
        found = [marker for marker in PRIVATE_MARKERS if marker in text]
        require(not found, f"private marker in {path.relative_to(ROOT)}: {found}")


def main() -> None:
    verify_patch()
    verify_reference_sources()
    verify_model_boundary()
    verify_seedvr_bundle()
    verify_json_and_python()
    verify_private_markers()
    print("PASS: repository CPU/static bundle-integrity contract")


if __name__ == "__main__":
    main()
