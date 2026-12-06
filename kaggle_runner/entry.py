#!/usr/bin/env python3
"""Headless Kaggle T4 x2 script runner for Auto Dub Studio."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO_URL = "https://github.com/r23893325-commits/auto-dub-studio.git"
REPO_DIR = Path("/tmp/auto-dub-studio")
INPUT_ROOT = Path("/kaggle/input")
WORKING_ROOT = Path("/kaggle/working")
OUT_MP4 = WORKING_ROOT / "final_dubbed.mp4"
OUT_REPORT = WORKING_ROOT / "sync_report.txt"
WORK_DIR = WORKING_ROOT / "work"


def run(cmd: list[str], *, cwd: Path | None = None) -> None:
    print(f"+ {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=str(cwd) if cwd else None, check=True)


def find_inputs() -> tuple[Path, Path]:
    """Auto-detect plan.json and matching .mp4 under /kaggle/input/."""
    if not INPUT_ROOT.is_dir():
        raise FileNotFoundError(f"Kaggle input directory missing: {INPUT_ROOT}")

    plan_candidates = sorted(INPUT_ROOT.rglob("plan.json"))
    if not plan_candidates:
        plan_candidates = [
            p
            for p in sorted(INPUT_ROOT.rglob("*.json"))
            if p.name != "dataset-metadata.json"
        ]
    if not plan_candidates:
        raise FileNotFoundError(f"No plan.json found under {INPUT_ROOT}")

    plan_path = plan_candidates[0]
    plan_data = json.loads(plan_path.read_text(encoding="utf-8"))
    preferred_name = plan_data.get("input_video")

    mp4_candidates = sorted(INPUT_ROOT.rglob("*.mp4"))
    if not mp4_candidates:
        raise FileNotFoundError(f"No .mp4 video found under {INPUT_ROOT}")

    video_path = mp4_candidates[0]
    if preferred_name:
        for cand in mp4_candidates:
            if cand.name == Path(str(preferred_name)).name:
                video_path = cand
                break

    return video_path, plan_path


def main() -> int:
    # Keep heavyweight caches in /tmp so /kaggle/working stays strictly within output limits.
    os.environ.setdefault("HF_HOME", "/tmp/hf_cache")
    os.environ.setdefault("TORCH_HOME", "/tmp/torch_cache")
    os.environ.setdefault("XDG_CACHE_HOME", "/tmp/xdg_cache")
    os.environ.setdefault("PIP_CACHE_DIR", "/tmp/pip_cache")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    WORKING_ROOT.mkdir(parents=True, exist_ok=True)

    print("[Kaggle Entry] Installing system audio/video tools (sox, ffmpeg)...", flush=True)
    run(["apt-get", "update", "-qq"])
    run(["apt-get", "install", "-y", "-qq", "sox", "libsox-fmt-all", "ffmpeg"])

    if REPO_DIR.exists():
        shutil.rmtree(REPO_DIR)
    print(f"[Kaggle Entry] Cloning {REPO_URL} -> {REPO_DIR}", flush=True)
    run(["git", "clone", "--depth", "1", REPO_URL, str(REPO_DIR)])

    print("[Kaggle Entry] Installing Python requirements...", flush=True)
    run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-q",
            "--no-cache-dir",
            "-r",
            str(REPO_DIR / "requirements.txt"),
        ]
    )

    video_path, plan_path = find_inputs()
    print(f"[Kaggle Entry] Detected video : {video_path}", flush=True)
    print(f"[Kaggle Entry] Detected plan  : {plan_path}", flush=True)

    cmd = [
        sys.executable,
        str(REPO_DIR / "run_pipeline.py"),
        "--video",
        str(video_path),
        "--plan",
        str(plan_path),
        "--out",
        str(OUT_MP4),
        "--work-dir",
        str(WORK_DIR),
    ]
    run(cmd, cwd=REPO_DIR)

    if not OUT_MP4.is_file() or OUT_MP4.stat().st_size == 0:
        raise RuntimeError(f"Expected output video missing or empty: {OUT_MP4}")
    if not OUT_REPORT.is_file() or OUT_REPORT.stat().st_size == 0:
        raise RuntimeError(f"Expected sync report missing or empty: {OUT_REPORT}")

    # Remove intermediate work files so kaggle kernels output downloads only final artifacts.
    if WORK_DIR.exists():
        shutil.rmtree(WORK_DIR, ignore_errors=True)

    print("\n" + OUT_REPORT.read_text(encoding="utf-8"), flush=True)
    print(f"[Kaggle Entry] Success -> {OUT_MP4} ({OUT_MP4.stat().st_size / (1024 * 1024):.2f} MB)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
