#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 CavadaLabs SRL
"""Run the fixed SeedVR2 7B 1440p/QHD reference profile through local ComfyUI.

This v0 runner deliberately supports one input contract only:
1344x768, 124 frames, 24 fps and exactly one audio stream. The output is
2560x1440, 124 frames, 24 fps. It is a reproducible reference profile, not a
generic video upscaler.
"""

from __future__ import annotations

import argparse
import copy
from fractions import Fraction
import hashlib
import ipaddress
import json
import math
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid


INPUT_WIDTH = 1344
INPUT_HEIGHT = 768
OUTPUT_WIDTH = 2560
OUTPUT_HEIGHT = 1440
FRAME_COUNT = 124
FPS = 24
EXPECTED_DURATION_SECONDS = FRAME_COUNT / FPS
AV_DURATION_TOLERANCE_SECONDS = 0.05
WINDOW_FRAMES = 9  # SeedVR2 temporal contract: 4n+1.
CONTEXT_FRAMES = 2
CORE_FRAMES = WINDOW_FRAMES - 2 * CONTEXT_FRAMES
WARMUP_FRAMES = 5
WARMUP_WIDTH = 512
WARMUP_HEIGHT = 288
PREFLIGHT_CONSECUTIVE_PASSES = 2
PREFLIGHT_MAX_ATTEMPTS = 4
SEGMENT_MAX_ATTEMPTS = 3

# This is a static tensor-planning budget, not an RSS, cgroup, GTT or swap cap.
HOST_TENSOR_PLANNING_BUDGET_BYTES = 6 * 1024**3

DIFFUSION_NAME = "seedvr2_7b_fp16.safetensors"
DIFFUSION_BYTES = 16_480_583_960
DIFFUSION_SHA256 = "2742ca6fee63bc5cc1773f426dd4b07b78cad27f51c9ea5cd42b035e6b592252"
VAE_NAME = "seedvr2_ema_vae_fp16.safetensors"
VAE_BYTES = 501_324_814
VAE_SHA256 = "20678548f420d98d26f11442d3528f8b8c94e57ee046ef93dbb7633da8612ca1"

DEFAULT_WORKFLOW = (
    Path(__file__).resolve().parent
    / "workflows"
    / "seedvr2-7b-1440p-api.json"
)


class ImageIntegrityError(RuntimeError):
    """A generated frame batch failed the narrow structural integrity gate."""


class NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Refuse redirects so a loopback request cannot be redirected off-host."""

    def redirect_request(self, request, file_pointer, code, message, headers, new_url):
        return None


LOOPBACK_OPENER = urllib.request.build_opener(
    urllib.request.ProxyHandler({}),
    NoRedirectHandler(),
)


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def run(argv: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(argv, check=True, text=True, capture_output=True)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def ffprobe(path: Path) -> dict:
    result = run([
        "ffprobe", "-v", "error", "-count_frames", "-show_streams",
        "-show_format", "-of", "json", str(path),
    ])
    return json.loads(result.stdout)


def video_stream(probe: dict) -> dict:
    streams = [stream for stream in probe["streams"] if stream["codec_type"] == "video"]
    if len(streams) != 1:
        raise ValueError(f"expected exactly one video stream, got {len(streams)}")
    return streams[0]


def audio_stream(probe: dict) -> dict:
    streams = [stream for stream in probe["streams"] if stream["codec_type"] == "audio"]
    if len(streams) != 1:
        raise ValueError(f"expected exactly one audio stream, got {len(streams)}")
    return streams[0]


def stream_frames(stream: dict) -> int:
    value = stream.get("nb_read_frames") or stream.get("nb_frames")
    if value in (None, "N/A"):
        raise ValueError("ffprobe did not report an exact frame count")
    return int(value)


def stream_duration_seconds(stream: dict) -> float:
    value = stream.get("duration")
    if value not in (None, "N/A"):
        duration = float(value)
    else:
        ticks = stream.get("duration_ts")
        time_base = stream.get("time_base")
        if ticks in (None, "N/A") or time_base in (None, "N/A"):
            raise ValueError("ffprobe did not report an exact stream duration")
        duration = float(int(ticks) * Fraction(time_base))
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError(f"invalid stream duration: {duration}")
    return duration


def validate_input(path: Path) -> tuple[dict, dict]:
    probe = ffprobe(path)
    video = video_stream(probe)
    audio = audio_stream(probe)
    actual = (
        int(video["width"]),
        int(video["height"]),
        stream_frames(video),
        video["avg_frame_rate"],
    )
    expected = (INPUT_WIDTH, INPUT_HEIGHT, FRAME_COUNT, f"{FPS}/1")
    if actual != expected:
        raise ValueError(f"input video contract mismatch: got {actual}, expected {expected}")
    audio_duration = stream_duration_seconds(audio)
    if abs(audio_duration - EXPECTED_DURATION_SECONDS) > AV_DURATION_TOLERANCE_SECONDS:
        raise ValueError(
            "input audio duration must match the fixed video contract within "
            f"{AV_DURATION_TOLERANCE_SECONDS:.3f}s: got {audio_duration:.6f}s, "
            f"expected {EXPECTED_DURATION_SECONDS:.6f}s"
        )
    return video, audio


def window_plan() -> list[dict[str, int]]:
    plan = []
    for core_start in range(0, FRAME_COUNT, CORE_FRAMES):
        core_count = min(CORE_FRAMES, FRAME_COUNT - core_start)
        source_start = max(0, core_start - CONTEXT_FRAMES)
        source_end = min(FRAME_COUNT, core_start + core_count + CONTEXT_FRAMES)
        pad_before = max(0, CONTEXT_FRAMES - core_start)
        pad_after = WINDOW_FRAMES - pad_before - (source_end - source_start)
        plan.append({
            "core_start": core_start,
            "core_count": core_count,
            "source_start": source_start,
            "source_end": source_end,
            "pad_before": pad_before,
            "pad_after": pad_after,
        })
    return plan


def planned_host_tensor_bytes() -> int:
    target_f32 = WINDOW_FRAMES * OUTPUT_WIDTH * OUTPUT_HEIGHT * 3 * 4
    source_f32 = WINDOW_FRAMES * INPUT_WIDTH * INPUT_HEIGHT * 3 * 4
    target_u16 = WINDOW_FRAMES * OUTPUT_WIDTH * OUTPUT_HEIGHT * 3 * 2
    # Planning estimate: five target float tensors, two source tensors and one
    # 16-bit target batch. Allocators, model loading, page cache, ComfyUI and
    # the final encoder are outside this arithmetic.
    return 5 * target_f32 + 2 * source_f32 + target_u16


def load_workflow(path: Path) -> dict:
    workflow = json.loads(path.read_text(encoding="utf-8"))
    prompt = workflow.get("prompt", {})
    expected = {
        "1": "VAELoader",
        "2": "UNETLoader",
        "3": "LoadVideo",
        "4": "GetVideoComponents",
        "5": "ImageScale",
        "6": "SeedVR2Preprocess",
        "7": "VAEEncodeTiled",
        "8": "SeedVR2TemporalChunk",
        "9": "SeedVR2Conditioning",
        "10": "KSampler",
        "11": "SeedVR2TemporalMerge",
        "12": "VAEDecodeTiled",
        "13": "SeedVR2PostProcessing",
        "14": "SaveImageAdvanced",
    }
    actual = {node: prompt.get(node, {}).get("class_type") for node in expected}
    if actual != expected:
        raise ValueError(f"workflow node contract mismatch: {actual}")
    if prompt["1"]["inputs"]["vae_name"] != VAE_NAME:
        raise ValueError("workflow VAE drift")
    if prompt["2"]["inputs"] != {
        "unet_name": DIFFUSION_NAME,
        "weight_dtype": "default",
    }:
        raise ValueError("workflow diffusion-model drift")
    if prompt["5"]["inputs"] != {
        "image": ["4", 0],
        "upscale_method": "lanczos",
        "width": OUTPUT_WIDTH,
        "height": OUTPUT_HEIGHT,
        "crop": "center",
    }:
        raise ValueError("workflow target-size drift")
    tiled = {
        "tile_size": 512,
        "overlap": 128,
        "temporal_size": 64,
        "temporal_overlap": 8,
    }
    if {key: prompt["7"]["inputs"].get(key) for key in tiled} != tiled:
        raise ValueError("workflow VAE encode tiling drift")
    if prompt["8"]["inputs"].get("temporal_overlap") != 1:
        raise ValueError("workflow temporal overlap drift")
    if prompt["8"]["inputs"].get("chunking_mode") != "auto":
        raise ValueError("workflow native temporal chunking drift")
    if {key: prompt["12"]["inputs"].get(key) for key in tiled} != tiled:
        raise ValueError("workflow VAE decode tiling drift")
    if prompt["13"]["inputs"].get("color_correction_method") != "none":
        raise ValueError("workflow color-correction drift")
    sampler = prompt["10"]["inputs"]
    sampler_contract = (
        sampler["steps"],
        sampler["cfg"],
        sampler["sampler_name"],
        sampler["scheduler"],
        sampler["denoise"],
    )
    if sampler_contract != (1, 1.0, "euler", "simple", 1.0):
        raise ValueError("workflow one-step sampler drift")
    image_contract = {
        key: prompt["14"]["inputs"].get(key)
        for key in ("format", "format.bit_depth", "format.input_color_space")
    }
    if image_contract != {
        "format": "png",
        "format.bit_depth": "16-bit",
        "format.input_color_space": "sRGB",
    }:
        raise ValueError("workflow image-format drift")
    return workflow


def normalize_loopback_url(value: str) -> str:
    try:
        parsed = urllib.parse.urlsplit(value)
        port = parsed.port
    except ValueError as error:
        raise ValueError(f"invalid ComfyUI URL: {value!r}") from error
    if parsed.scheme != "http":
        raise ValueError("ComfyUI URL must use http on a loopback interface")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("ComfyUI URL must not contain credentials")
    if parsed.path not in ("", "/") or parsed.query or parsed.fragment:
        raise ValueError("ComfyUI URL must not contain a path, query or fragment")
    host = parsed.hostname
    if host is None:
        raise ValueError("ComfyUI URL has no host")
    host = host.lower()
    try:
        address = ipaddress.ip_address(host)
    except ValueError as error:
        raise ValueError("ComfyUI host must be a literal loopback IP") from error
    if not address.is_loopback:
        raise ValueError("ComfyUI host must be loopback-only")
    authority = f"[{address}]" if address.version == 6 else str(address)
    if port is not None:
        authority = f"{authority}:{port}"
    return f"http://{authority}"


def self_check(workflow_path: Path) -> None:
    workflow = load_workflow(workflow_path)
    plan = window_plan()
    owned = [
        frame
        for item in plan
        for frame in range(item["core_start"], item["core_start"] + item["core_count"])
    ]
    require(owned == list(range(FRAME_COUNT)), "window plan does not own every frame exactly once")
    require(WINDOW_FRAMES >= 5 and (WINDOW_FRAMES - 1) % 4 == 0, "invalid window size")
    require(WARMUP_FRAMES >= 5 and (WARMUP_FRAMES - 1) % 4 == 0, "invalid warmup size")
    require(CORE_FRAMES > 0, "window context consumes the whole window")
    for item in plan:
        source_count = item["source_end"] - item["source_start"]
        require(
            source_count + item["pad_before"] + item["pad_after"] == WINDOW_FRAMES,
            f"window length drift: {item}",
        )
        require(
            item["core_start"] - item["source_start"] + item["pad_before"]
            == CONTEXT_FRAMES,
            f"window core offset drift: {item}",
        )
    require(
        plan[0] == {
            "core_start": 0,
            "core_count": 5,
            "source_start": 0,
            "source_end": 7,
            "pad_before": 2,
            "pad_after": 0,
        },
        "first window contract drift",
    )
    require(
        plan[-1] == {
            "core_start": 120,
            "core_count": 4,
            "source_start": 118,
            "source_end": 124,
            "pad_before": 0,
            "pad_after": 3,
        },
        "last window contract drift",
    )
    planned = planned_host_tensor_bytes()
    require(
        planned < HOST_TENSOR_PLANNING_BUDGET_BYTES,
        "static tensor plan exceeds its planning budget",
    )
    require(
        workflow["prompt"]["3"]["inputs"]["file"] == "__SEGMENT_FILE__",
        "workflow input placeholder drift",
    )
    require(
        workflow["prompt"]["14"]["inputs"]["filename_prefix"] == "__OUTPUT_PREFIX__",
        "workflow output placeholder drift",
    )

    accepted_urls = {
        "http://127.0.0.1:8190": "http://127.0.0.1:8190",
        "http://[::1]:8190": "http://[::1]:8190",
    }
    for raw, normalized in accepted_urls.items():
        require(normalize_loopback_url(raw) == normalized, f"loopback URL rejected: {raw}")
    rejected_urls = (
        "https://127.0.0.1:8190",
        "http://0.0.0.0:8190",
        "http://203.0.113.20:8190",
        "http://example.com:8190",
        "http://localhost:8190",
        "http://user:pass@127.0.0.1:8190",
        "http://127.0.0.1:8190/api",
    )
    for raw in rejected_urls:
        try:
            normalize_loopback_url(raw)
        except ValueError:
            pass
        else:
            raise RuntimeError(f"unsafe ComfyUI URL accepted: {raw}")

    with tempfile.TemporaryDirectory(prefix="seedvr2-self-check-") as temporary:
        temporary_root = Path(temporary)
        output_root = temporary_root / "output"
        output_root.mkdir(mode=0o700)
        safe_dir = private_run_directory(
            output_root,
            "seedvr2-qhd-" + "0" * 32,
            create=True,
        )
        safe_file = safe_dir / "frame_00001_.png"
        safe_file.write_bytes(b"self-check")
        safe_result = {
            "outputs": {
                "14": {
                    "images": [
                        {
                            "type": "output",
                            "subfolder": safe_dir.name,
                            "filename": safe_file.name,
                        }
                    ]
                }
            }
        }
        require(
            output_images(safe_result, safe_dir, "frame", 1) == [safe_file],
            "safe ComfyUI output path rejected",
        )
        escaped_file = temporary_root / "escape.png"
        escaped_file.write_bytes(b"outside")
        escaped_result = {
            "outputs": {
                "14": {
                    "images": [
                        {"type": "output", "subfolder": "..", "filename": "escape.png"}
                    ]
                }
            }
        }
        try:
            output_images(escaped_result, safe_dir, "frame", 1)
        except RuntimeError:
            pass
        else:
            raise RuntimeError("ComfyUI output path traversal was accepted")

        linked_file = safe_dir / "frame_link.png"
        linked_file.symlink_to(escaped_file)
        linked_result = {
            "outputs": {
                "14": {
                    "images": [
                        {
                            "type": "output",
                            "subfolder": safe_dir.name,
                            "filename": linked_file.name,
                        }
                    ]
                }
            }
        }
        try:
            output_images(linked_result, safe_dir, "frame", 1)
        except RuntimeError:
            pass
        else:
            raise RuntimeError("symlinked ComfyUI output was accepted")
        remove_private_run_directory(safe_dir, output_root)
        require(not safe_dir.exists(), "private run directory cleanup failed")
        require(escaped_file.is_file(), "private cleanup removed an outside file")

    print(json.dumps({
        "status": "pass",
        "profile": "1344x768-124f-24fps-to-2560x1440",
        "duration_seconds": FRAME_COUNT / FPS,
        "windows": len(plan),
        "window_frames": WINDOW_FRAMES,
        "warmup_frames": WARMUP_FRAMES,
        "warmup_size": [WARMUP_WIDTH, WARMUP_HEIGHT],
        "core_frames": CORE_FRAMES,
        "real_frame_overlap": WINDOW_FRAMES - CORE_FRAMES,
        "planned_host_tensor_bytes": planned,
        "host_tensor_planning_budget_bytes": HOST_TENSOR_PLANNING_BUDGET_BYTES,
        "host_budget_is_runtime_limit": False,
        "loopback_only": True,
    }, sort_keys=True))


def http_json(url: str, payload: dict | None = None, timeout: float = 30) -> dict:
    data = None if payload is None else json.dumps(payload).encode()
    request = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"} if data else {},
    )
    try:
        with LOOPBACK_OPENER.open(request, timeout=timeout) as response:
            return json.load(response)
    except urllib.error.HTTPError as error:
        detail = error.read().decode(errors="replace")
        raise RuntimeError(f"ComfyUI HTTP {error.code}: {detail}") from error


def wait_for_prompt(base_url: str, prompt_id: str, timeout: float) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        history = http_json(f"{base_url}/history/{prompt_id}")
        if prompt_id in history:
            result = history[prompt_id]
            status = result.get("status", {}).get("status_str")
            if status != "success":
                raise RuntimeError(
                    f"ComfyUI prompt {prompt_id} ended with status {status}: "
                    f"{result.get('status')}"
                )
            return result
        time.sleep(2)
    raise TimeoutError(f"ComfyUI prompt {prompt_id} exceeded {timeout:.0f}s")


def create_segment(
    source: Path,
    target: Path,
    item: dict[str, int],
    frame_count: int = WINDOW_FRAMES,
) -> None:
    vf = (
        f"trim=start_frame={item['source_start']}:end_frame={item['source_end']},"
        f"setpts=PTS-STARTPTS,tpad=start_mode=clone:start={item['pad_before']}:"
        f"stop_mode=clone:stop={item['pad_after']}"
    )
    run([
        "ffmpeg", "-v", "error", "-nostdin", "-n", "-i", str(source),
        "-map", "0:v:0", "-vf", vf, "-frames:v", str(frame_count),
        "-an", "-r", str(FPS), "-fps_mode", "cfr", "-c:v", "ffv1",
        "-level", "3", "-pix_fmt", "yuv420p", str(target),
    ])
    target.chmod(0o600)
    segment_video = video_stream(ffprobe(target))
    actual = (
        int(segment_video["width"]),
        int(segment_video["height"]),
        stream_frames(segment_video),
        segment_video["avg_frame_rate"],
    )
    expected = (INPUT_WIDTH, INPUT_HEIGHT, frame_count, f"{FPS}/1")
    if actual != expected:
        raise RuntimeError(f"segment contract mismatch: got {actual}, expected {expected}")


RUN_DIRECTORY_PATTERN = re.compile(r"seedvr2-qhd-[0-9a-f]{32}")
OUTPUT_FILENAME_PATTERN = re.compile(r"[A-Za-z0-9_.-]+\.png")


def private_run_directory(root: Path, name: str, create: bool = False) -> Path:
    if RUN_DIRECTORY_PATTERN.fullmatch(name) is None:
        raise ValueError(f"invalid private run-directory name: {name!r}")
    root_info = os.lstat(root)
    if not stat.S_ISDIR(root_info.st_mode) or stat.S_ISLNK(root_info.st_mode):
        raise RuntimeError(f"run root must be a real directory: {root}")
    if root_info.st_uid != os.getuid():
        raise RuntimeError(f"run root must be owned by the current user: {root}")
    path = root / name
    if create:
        path.mkdir(mode=0o700, exist_ok=False)
    info = os.lstat(path)
    if not stat.S_ISDIR(info.st_mode) or stat.S_ISLNK(info.st_mode):
        raise RuntimeError(f"private run path must be a real directory: {path}")
    if info.st_uid != os.getuid() or stat.S_IMODE(info.st_mode) & 0o077:
        raise RuntimeError(f"private run directory ownership/mode is unsafe: {path}")
    return path


def remove_private_run_directory(path: Path, root: Path) -> None:
    try:
        private_run_directory(root, path.name)
    except FileNotFoundError:
        return
    if path.parent != root:
        raise RuntimeError(f"refusing cleanup outside the run root: {path}")
    shutil.rmtree(path)


def output_images(
    result: dict,
    run_directory: Path,
    expected_prefix: str,
    expected_frames: int = WINDOW_FRAMES,
) -> list[Path]:
    entries = result.get("outputs", {}).get("14", {}).get("images", [])
    if len(entries) != expected_frames:
        raise RuntimeError(
            f"SaveImageAdvanced returned {len(entries)} frames, expected {expected_frames}"
        )
    if re.fullmatch(r"[a-z0-9][a-z0-9-]{0,95}", expected_prefix) is None:
        raise ValueError(f"invalid expected output prefix: {expected_prefix!r}")
    private_run_directory(run_directory.parent, run_directory.name)
    paths = []
    identities = set()
    for entry in entries:
        if entry.get("type") != "output":
            raise RuntimeError(f"unexpected SaveImageAdvanced output type: {entry}")
        if entry.get("subfolder") != run_directory.name:
            raise RuntimeError(f"output escaped the private run directory: {entry}")
        filename = entry.get("filename")
        if (not isinstance(filename, str)
                or OUTPUT_FILENAME_PATTERN.fullmatch(filename) is None
                or not filename.startswith(expected_prefix)):
            raise RuntimeError(f"unexpected SaveImageAdvanced filename: {entry}")
        path = run_directory / filename
        info = os.lstat(path)
        if (not stat.S_ISREG(info.st_mode) or stat.S_ISLNK(info.st_mode)
                or info.st_uid != os.getuid() or info.st_nlink != 1):
            raise RuntimeError(f"unsafe SaveImageAdvanced result: {path}")
        identity = (info.st_dev, info.st_ino)
        if identity in identities:
            raise RuntimeError(f"duplicate SaveImageAdvanced result inode: {path}")
        identities.add(identity)
        paths.append(path)
    return paths


def submit_segment(
    workflow: dict,
    segment_reference: str,
    prefix: str,
    seed: int,
    base_url: str,
    output_run_directory: Path,
    timeout: float,
    expected_frames: int = WINDOW_FRAMES,
    target_size: tuple[int, int] | None = None,
) -> list[Path]:
    segment_parts = Path(segment_reference).parts
    if (len(segment_parts) != 2
            or RUN_DIRECTORY_PATTERN.fullmatch(segment_parts[0]) is None
            or Path(segment_reference).is_absolute()
            or any(part in ("", ".", "..") for part in segment_parts)):
        raise ValueError(f"invalid private input reference: {segment_reference!r}")
    prefix_parts = Path(prefix).parts
    if (len(prefix_parts) != 2
            or prefix_parts[0] != output_run_directory.name
            or Path(prefix).is_absolute()):
        raise ValueError(f"invalid private output prefix: {prefix!r}")
    prompt = copy.deepcopy(workflow)
    prompt["prompt"]["3"]["inputs"]["file"] = segment_reference
    if target_size is not None:
        prompt["prompt"]["5"]["inputs"].update(
            width=target_size[0],
            height=target_size[1],
        )
    prompt["prompt"]["10"]["inputs"]["seed"] = seed
    prompt["prompt"]["14"]["inputs"]["filename_prefix"] = prefix
    prompt["client_id"] = prefix.split("/", 1)[0].removeprefix("seedvr2-qhd-")
    response = http_json(f"{base_url}/prompt", prompt)
    prompt_id = response.get("prompt_id")
    if not prompt_id:
        raise RuntimeError(f"ComfyUI did not return prompt_id: {response}")
    result = wait_for_prompt(base_url, prompt_id, timeout)
    return output_images(result, output_run_directory, prefix_parts[1], expected_frames)


def validate_image_batch(images: list[Path], label: str) -> dict[str, float]:
    spans = []
    averages = []
    for path in images:
        path.chmod(0o600)
        result = run([
            "ffmpeg", "-hide_banner", "-loglevel", "info", "-i", str(path),
            "-vf", "signalstats,metadata=print", "-frames:v", "1", "-f", "null", "-",
        ])
        values = {
            key: float(value)
            for key, value in re.findall(
                r"lavfi\.signalstats\.(YMIN|YMAX|YAVG|YBITDEPTH)=([0-9.eE+-]+)",
                result.stderr,
            )
        }
        if set(values) != {"YMIN", "YMAX", "YAVG", "YBITDEPTH"}:
            raise ImageIntegrityError(f"missing luma integrity metadata for {path}")
        if not all(math.isfinite(value) for value in values.values()):
            raise ImageIntegrityError(
                f"non-finite luma integrity metadata for {path}: {values}"
            )
        full_scale = (1 << int(values["YBITDEPTH"])) - 1
        span = (values["YMAX"] - values["YMIN"]) / full_scale
        average = values["YAVG"] / full_scale
        if span < 0.01:
            raise ImageIntegrityError(
                f"constant/near-constant output rejected for {path}: {values}"
            )
        spans.append(span)
        averages.append(average)
    summary = {
        "min_luma_span_ratio": min(spans),
        "min_luma_average_ratio": min(averages),
        "max_luma_average_ratio": max(averages),
    }
    print(
        json.dumps({"event": "image_batch_valid", "label": label, **summary}, sort_keys=True),
        flush=True,
    )
    return summary


def validate_models(comfy_root: Path) -> None:
    expected = (
        (
            comfy_root / "models" / "diffusion_models" / DIFFUSION_NAME,
            DIFFUSION_BYTES,
            DIFFUSION_SHA256,
        ),
        (
            comfy_root / "models" / "vae" / VAE_NAME,
            VAE_BYTES,
            VAE_SHA256,
        ),
    )
    for path, size, digest in expected:
        if not path.is_file() or path.stat().st_size != size:
            raise ValueError(f"model contract mismatch: {path} must be {size} bytes")
        actual_digest = sha256_file(path)
        if actual_digest != digest:
            raise ValueError(
                f"model hash mismatch for {path.name}: {actual_digest} != {digest}"
            )


def encode_final(frames_dir: Path, source: Path, partial: Path) -> None:
    run([
        "ffmpeg", "-v", "error", "-nostdin", "-n", "-framerate", str(FPS),
        "-start_number", "0", "-i", str(frames_dir / "frame-%06d.png"),
        "-i", str(source), "-map", "0:v:0", "-map", "1:a:0",
        "-map_metadata", "-1", "-map_chapters", "-1",
        "-frames:v", str(FRAME_COUNT), "-fps_mode", "cfr",
        "-vf",
        (
            "zscale=matrixin=gbr:transferin=iec61966-2-1:primariesin=bt709:rangein=full:"
            "matrix=bt709:transfer=bt709:primaries=bt709:range=limited:"
            "dither=error_diffusion,format=yuv420p10le"
        ),
        "-c:v", "libx265", "-preset", "slow", "-crf", "12",
        "-x265-params", "colorprim=bt709:transfer=bt709:colormatrix=bt709:range=limited",
        "-pix_fmt", "yuv420p10le", "-tag:v", "hvc1", "-c:a", "copy",
        "-t", f"{EXPECTED_DURATION_SECONDS:.9f}",
        "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709",
        "-color_range", "tv", "-movflags", "+faststart", str(partial),
    ])


def validate_output(path: Path, input_audio: dict) -> dict:
    probe = ffprobe(path)
    video = video_stream(probe)
    audio = audio_stream(probe)
    actual = (
        int(video["width"]),
        int(video["height"]),
        stream_frames(video),
        video["avg_frame_rate"],
    )
    expected = (OUTPUT_WIDTH, OUTPUT_HEIGHT, FRAME_COUNT, f"{FPS}/1")
    if actual != expected:
        raise RuntimeError(f"output video contract mismatch: got {actual}, expected {expected}")
    if (video.get("codec_name"), video.get("pix_fmt")) != ("hevc", "yuv420p10le"):
        raise RuntimeError(
            "output codec contract mismatch: got "
            f"{(video.get('codec_name'), video.get('pix_fmt'))}"
        )
    if video.get("profile") != "Main 10":
        raise RuntimeError(f"output HEVC profile contract mismatch: {video.get('profile')}")
    if video.get("codec_tag_string") != "hvc1":
        raise RuntimeError(f"output HEVC tag contract mismatch: {video.get('codec_tag_string')}")
    color = (
        video.get("color_space"),
        video.get("color_transfer"),
        video.get("color_primaries"),
    )
    if color != ("bt709", "bt709", "bt709"):
        raise RuntimeError(f"output color contract mismatch: got {color}")
    if video.get("color_range") != "tv":
        raise RuntimeError(f"output color-range contract mismatch: {video.get('color_range')}")
    for key in ("codec_name", "sample_rate", "channels"):
        if str(audio.get(key)) != str(input_audio.get(key)):
            raise RuntimeError(
                f"output audio {key} drift: {audio.get(key)} != {input_audio.get(key)}"
            )
    durations = {
        "video": stream_duration_seconds(video),
        "audio": stream_duration_seconds(audio),
        "container": float(probe.get("format", {}).get("duration", "nan")),
    }
    for label, duration in durations.items():
        if (not math.isfinite(duration)
                or abs(duration - EXPECTED_DURATION_SECONDS)
                > AV_DURATION_TOLERANCE_SECONDS):
            raise RuntimeError(
                f"output {label} duration drift: got {duration:.6f}s, "
                f"expected {EXPECTED_DURATION_SECONDS:.6f}s"
            )
    return {
        "video": actual,
        "duration_seconds": durations,
        "audio": {
            key: audio.get(key)
            for key in ("codec_name", "sample_rate", "channels")
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", nargs="?", type=Path)
    parser.add_argument("output", nargs="?", type=Path)
    parser.add_argument("--workflow", type=Path, default=DEFAULT_WORKFLOW)
    parser.add_argument(
        "--comfy-root",
        type=Path,
        help="same-host ComfyUI root containing input/, output/ and models/",
    )
    parser.add_argument("--comfy-url", default="http://127.0.0.1:8190")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--prompt-timeout", type=float, default=7200)
    parser.add_argument("--self-check", action="store_true")
    args = parser.parse_args()

    workflow_path = args.workflow.resolve(strict=True)
    if args.self_check:
        self_check(workflow_path)
        return 0
    if args.input is None or args.output is None:
        parser.error("input and output are required unless --self-check is used")
    if args.comfy_root is None:
        parser.error("--comfy-root is required for a real run")

    source = args.input.resolve(strict=True)
    output = args.output.absolute()
    if output.suffix.lower() != ".mp4":
        raise ValueError("output must use the .mp4 suffix")
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"refusing to overwrite {output}")
    if not output.parent.is_dir():
        raise FileNotFoundError(f"output parent does not exist: {output.parent}")

    comfy_root = args.comfy_root.resolve(strict=True)
    comfy_input = comfy_root / "input"
    comfy_output = comfy_root / "output"
    if not comfy_input.is_dir() or not comfy_output.is_dir():
        raise FileNotFoundError("ComfyUI root must contain input/ and output/ directories")
    base_url = normalize_loopback_url(args.comfy_url)
    workflow = load_workflow(workflow_path)
    validate_models(comfy_root)
    _, input_audio = validate_input(source)
    http_json(f"{base_url}/system_stats")

    run_id = uuid.uuid4().hex
    run_name = f"seedvr2-qhd-{run_id}"
    assembly = Path(
        tempfile.mkdtemp(prefix=f".{output.stem}.seedvr2-", dir=output.parent)
    )
    assembly.chmod(0o700)
    frames_dir = assembly / "frames"
    frames_dir.mkdir(mode=0o700)
    partial = assembly / "final.partial.mp4"

    try:
        input_run_directory = private_run_directory(comfy_input, run_name, create=True)
    except BaseException:
        shutil.rmtree(assembly)
        raise
    try:
        output_run_directory = private_run_directory(comfy_output, run_name, create=True)
    except BaseException:
        remove_private_run_directory(input_run_directory, comfy_input)
        shutil.rmtree(assembly)
        raise
    try:
        # Prime the persistent ComfyUI process with a small native job so model
        # loading does not coincide with the larger production frame tensors.
        # This does not prove that every ComfyUI configuration keeps weights resident.
        warmup = input_run_directory / "warmup.mkv"
        create_segment(
            source,
            warmup,
            {
                "source_start": 0,
                "source_end": WARMUP_FRAMES,
                "pad_before": 0,
                "pad_after": 0,
            },
            WARMUP_FRAMES,
        )
        warmup_images = submit_segment(
            workflow,
            f"{input_run_directory.name}/{warmup.name}",
            f"{output_run_directory.name}/warmup",
            args.seed,
            base_url,
            output_run_directory,
            args.prompt_timeout,
            WARMUP_FRAMES,
            (WARMUP_WIDTH, WARMUP_HEIGHT),
        )
        validate_image_batch(warmup_images, "warmup")
        for image in warmup_images:
            image.unlink()
        warmup.unlink()

        # An invalid first large-shape batch was observed on the originating
        # stack. These repeated integrity passes are a defensive gate; they do
        # not identify page faults, mappings or any other mechanism as the cause.
        preflight_item = window_plan()[0]
        preflight_passes = 0
        for attempt in range(PREFLIGHT_MAX_ATTEMPTS):
            segment = input_run_directory / f"preflight-{attempt:02d}.mkv"
            create_segment(source, segment, preflight_item)
            images = submit_segment(
                workflow,
                f"{input_run_directory.name}/{segment.name}",
                f"{output_run_directory.name}/preflight-{attempt:02d}",
                args.seed,
                base_url,
                output_run_directory,
                args.prompt_timeout,
            )
            generated.extend(images)
            try:
                validate_image_batch(images, f"preflight-{attempt:02d}")
            except ImageIntegrityError as error:
                preflight_passes = 0
                print(json.dumps({
                    "event": "image_batch_rejected",
                    "label": f"preflight-{attempt:02d}",
                    "error": str(error),
                }, sort_keys=True), flush=True)
            else:
                preflight_passes += 1
            finally:
                for image in images:
                    image.unlink(missing_ok=True)
                segment.unlink(missing_ok=True)
            if preflight_passes == PREFLIGHT_CONSECUTIVE_PASSES:
                break
        if preflight_passes != PREFLIGHT_CONSECUTIVE_PASSES:
            raise ImageIntegrityError(
                "full-size preflight did not produce two consecutive valid batches"
            )

        for index, item in enumerate(window_plan()):
            images = None
            for attempt in range(SEGMENT_MAX_ATTEMPTS):
                segment = (
                    input_run_directory
                    / f"segment-{index:03d}-{attempt:02d}.mkv"
                )
                create_segment(source, segment, item)
                attempt_images = submit_segment(
                    workflow,
                    f"{input_run_directory.name}/{segment.name}",
                    f"{output_run_directory.name}/segment-{index:03d}-{attempt:02d}",
                    args.seed,
                    base_url,
                    output_run_directory,
                    args.prompt_timeout,
                )
                segment.unlink()
                try:
                    validate_image_batch(
                        attempt_images,
                        f"segment-{index:03d}-{attempt:02d}",
                    )
                except ImageIntegrityError as error:
                    print(json.dumps({
                        "event": "image_batch_rejected",
                        "label": f"segment-{index:03d}-{attempt:02d}",
                        "error": str(error),
                    }, sort_keys=True), flush=True)
                    for image in attempt_images:
                        image.unlink(missing_ok=True)
                    if attempt + 1 == SEGMENT_MAX_ATTEMPTS:
                        raise
                else:
                    images = attempt_images
                    break
            if images is None:
                raise ImageIntegrityError(f"segment {index} exhausted integrity retries")

            # Windows overlap by two real frames on each side. Only the center
            # core is retained. There is no cross-window blend and no no-seam claim.
            keep = images[CONTEXT_FRAMES:CONTEXT_FRAMES + item["core_count"]]
            for offset, image in enumerate(keep):
                target = frames_dir / f"frame-{item['core_start'] + offset:06d}.png"
                shutil.copyfile(image, target)
            for image in images:
                image.unlink()

        assembled = sorted(frames_dir.glob("frame-*.png"))
        if len(assembled) != FRAME_COUNT:
            raise RuntimeError(f"assembled {len(assembled)} frames, expected {FRAME_COUNT}")
        encode_final(frames_dir, source, partial)
        result = validate_output(partial, input_audio)
        partial.chmod(0o600)
        os.link(partial, output)  # Same-filesystem, atomic, no-overwrite publication.
        partial.unlink()
        print(json.dumps({
            "status": "pass",
            "output": str(output),
            "output_mode": "0600",
            **result,
        }, sort_keys=True))
        return 0
    finally:
        remove_private_run_directory(input_run_directory, comfy_input)
        remove_private_run_directory(output_run_directory, comfy_output)
        shutil.rmtree(assembly, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
