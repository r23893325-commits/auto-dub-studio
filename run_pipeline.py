#!/usr/bin/env python3
"""CLI entrypoint orchestrating all 7 sequential Auto Dub Studio stages."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from engine.audio_utils import cleanup_vram
from engine.bgm_engine import generate_bgm_track
from engine.lipsync import apply_segment_lipsync
from engine.master_mix import master_mix_and_mux
from engine.mute import prepare_muted_video
from engine.sfx_aligner import align_plan_to_waveform
from engine.sfx_engine import generate_sfx_tracks
from engine.tts_qwen import generate_tts_tracks


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Auto Dub Studio - Headless 7-Stage Dubbing Pipeline")
    parser.add_argument("--video", required=True, help="Path to input .mp4 video")
    parser.add_argument("--plan", required=True, help="Path to plan.json")
    parser.add_argument(
        "--out",
        default="/kaggle/working/final_dubbed.mp4",
        help="Output dubbed .mp4 path (default: /kaggle/working/final_dubbed.mp4)",
    )
    parser.add_argument(
        "--work-dir",
        default=None,
        help="Optional working directory (default: <out_dir>/work)",
    )
    parser.add_argument(
        "--no-lipsync",
        action="store_true",
        help="Skip Stage 6 visual lip-sync even if enable_visual_lipsync is true",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    t0 = time.time()

    repo_root = Path(__file__).resolve().parent
    video_path = Path(args.video).resolve()
    plan_path = Path(args.plan).resolve()
    out_path = Path(args.out).resolve()
    work_dir = Path(args.work_dir).resolve() if args.work_dir else (out_path.parent / "work")
    work_dir.mkdir(parents=True, exist_ok=True)

    if not video_path.is_file():
        raise FileNotFoundError(f"Video file not found: {video_path}")
    if not plan_path.is_file():
        raise FileNotFoundError(f"Plan file not found: {plan_path}")

    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    print(f"=== Auto Dub Studio: project='{plan.get('project_name', video_path.stem)}' ===")

    # Stage 1: Mute & extract temporary analysis WAV
    muted_video, orig_analysis_wav, video_duration = prepare_muted_video(video_path, work_dir)
    cleanup_vram()

    # Stage 2: Waveform alignment (<=10ms)
    aligned_plan, aligned_plan_path = align_plan_to_waveform(plan, orig_analysis_wav, work_dir)
    cleanup_vram()

    # Stage 3: Qwen3-TTS narration & vocal SFX
    vo_paths, vocal_sfx_paths = generate_tts_tracks(aligned_plan, work_dir, repo_root)
    cleanup_vram()

    # Stage 4: 3-Layer SFX + duration lock + optional MMAudio foley bed
    sfx_ready_paths, foley_bed_path = generate_sfx_tracks(
        aligned_plan,
        vocal_sfx_paths,
        muted_video,
        video_duration,
        work_dir,
        repo_root,
    )
    aligned_plan_path.write_text(json.dumps(aligned_plan, indent=2), encoding="utf-8")
    cleanup_vram()

    # Stage 5: Instrumental BGM (ACE-Step 1.5 -> MusicGen fallback)
    bgm_raw_path = generate_bgm_track(aligned_plan, video_duration, work_dir)
    cleanup_vram()

    # Stage 6: Segment-only visual lip-sync
    video_for_mux, _modified = apply_segment_lipsync(
        aligned_plan,
        muted_video,
        vo_paths,
        video_duration,
        work_dir,
        no_lipsync=args.no_lipsync,
    )
    cleanup_vram()

    # Stage 7: Master mix (-14 LUFS), mux, sync_report.txt, delete orig_analysis.wav
    final_mp4, sync_report = master_mix_and_mux(
        aligned_plan,
        video_for_mux,
        vo_paths,
        sfx_ready_paths,
        bgm_raw_path,
        foley_bed_path,
        orig_analysis_wav,
        video_duration,
        work_dir,
        out_path,
    )
    cleanup_vram()

    elapsed = time.time() - t0
    print(f"=== Completed in {elapsed:.1f}s ===")
    print(f"Final Video : {final_mp4}")
    print(f"Sync Report : {sync_report}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
