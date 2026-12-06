"""Stage 6: Segment-only visual lip-sync (MuseTalk / LatentSync) with clean subclip splice."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Optional

from engine.audio_utils import cleanup_vram, get_duration, probe_media, run_cmd

MUSETALK_REPO = "https://github.com/TMElyralab/MuseTalk.git"
LATENTSYNC_REPO = "https://github.com/bytedance/LatentSync.git"


def _third_party_cache_dir() -> Path:
    if Path("/tmp").is_dir() and os.access("/tmp", os.W_OK):
        return Path("/tmp/auto_dub_third_party")
    return Path.cwd() / "third_party"


def _get_video_dimensions(video_path: Path) -> tuple[int, int]:
    meta = probe_media(video_path)
    for stream in meta.get("streams", []):
        if stream.get("codec_type") == "video":
            return int(stream.get("width", 1280)), int(stream.get("height", 720))
    return 1280, 720


def _try_musetalk_subclip(sub_video: Path, vo_wav: Path, out_dir: Path) -> Optional[Path]:
    """Run MuseTalk v1.5 in an isolated subprocess if repo + weights are available."""
    tp_dir = _third_party_cache_dir()
    repo_dir = tp_dir / "MuseTalk"
    venv_dir = tp_dir / "venv_musetalk"

    unet_v15 = repo_dir / "models" / "musetalkV15" / "unet.pth"
    unet_cfg = repo_dir / "models" / "musetalkV15" / "musetalk.json"
    if not (repo_dir.is_dir() and unet_v15.is_file() and unet_cfg.is_file()):
        return None

    venv_py = venv_dir / "bin" / "python"
    py_exe = str(venv_py) if venv_py.is_file() else sys.executable

    cfg_yaml = out_dir / "musetalk_infer.yaml"
    cfg_yaml.write_text(
        f"task_0:\n"
        f"  video_path: {str(sub_video)!r}\n"
        f"  audio_path: {str(vo_wav)!r}\n"
        f"  batch_size: 4\n",
        encoding="utf-8",
    )
    res_dir = out_dir / "musetalk_res"
    res_dir.mkdir(parents=True, exist_ok=True)

    proc = subprocess.run(
        [
            py_exe,
            "-m",
            "scripts.inference",
            "--inference_config",
            str(cfg_yaml),
            "--result_dir",
            str(res_dir),
            "--unet_model_path",
            str(unet_v15),
            "--unet_config",
            str(unet_cfg),
            "--version",
            "v15",
            "--bbox_shift",
            "0",
            "--ffmpeg_path",
            "/usr/bin/ffmpeg",
        ],
        cwd=str(repo_dir),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"MuseTalk failed: {proc.stderr[-1000:]}")

    outputs = sorted(res_dir.rglob("*.mp4"), key=lambda p: p.stat().st_mtime)
    return outputs[-1] if outputs else None


def _ensure_latentsync_ready() -> tuple[Path, str]:
    """Provision LatentSync 1.5 repo, isolated venv, and checkpoints if absent."""
    from huggingface_hub import hf_hub_download

    tp_dir = _third_party_cache_dir()
    tp_dir.mkdir(parents=True, exist_ok=True)
    repo_dir = tp_dir / "LatentSync"
    venv_dir = tp_dir / "venv_latentsync"
    ckpt_dir = repo_dir / "checkpoints"

    if not repo_dir.is_dir():
        print(f"[Stage 6] Cloning LatentSync -> {repo_dir}")
        run_cmd(["git", "clone", "--depth", "1", LATENTSYNC_REPO, str(repo_dir)])

    venv_py = venv_dir / "bin" / "python"
    if not venv_py.is_file():
        print(f"[Stage 6] Creating isolated LatentSync venv -> {venv_dir}")
        run_cmd([sys.executable, "-m", "venv", "--system-site-packages", str(venv_dir)])
        run_cmd(
            [
                str(venv_py),
                "-m",
                "pip",
                "install",
                "-q",
                "--no-cache-dir",
                "omegaconf",
                "opencv-python-headless",
                "insightface",
                "onnxruntime-gpu",
                "mediapipe",
                "kornia",
                "face-alignment",
                "decord",
            ],
            check=False,
        )

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    if not (ckpt_dir / "latentsync_unet.pt").is_file():
        hf_hub_download("ByteDance/LatentSync-1.5", "latentsync_unet.pt", local_dir=str(ckpt_dir))
    if not (ckpt_dir / "whisper" / "tiny.pt").is_file():
        hf_hub_download("ByteDance/LatentSync-1.5", "whisper/tiny.pt", local_dir=str(ckpt_dir))

    return repo_dir, str(venv_py)


def _try_latentsync_subclip(sub_video: Path, vo_wav: Path, out_dir: Path) -> Optional[Path]:
    """Run LatentSync v1.5 (256px T4-safe) in an isolated subprocess."""
    repo_dir, py_exe = _ensure_latentsync_ready()
    ckpt = repo_dir / "checkpoints" / "latentsync_unet.pt"
    cfg = repo_dir / "configs" / "unet" / "second_stage.yaml"
    if not (ckpt.is_file() and cfg.is_file()):
        return None

    out_mp4 = out_dir / "latentsync_out.mp4"

    proc = subprocess.run(
        [
            py_exe,
            "-m",
            "scripts.inference",
            "--unet_config_path",
            str(cfg),
            "--inference_ckpt_path",
            str(ckpt),
            "--inference_steps",
            "20",
            "--guidance_scale",
            "1.5",
            "--video_path",
            str(sub_video),
            "--audio_path",
            str(vo_wav),
            "--video_out_path",
            str(out_mp4),
        ],
        cwd=str(repo_dir),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"LatentSync failed: {proc.stderr[-1000:]}")
    return out_mp4 if out_mp4.is_file() else None


def _splice_lipsync_segments(
    base_video: Path,
    segments: list[tuple[float, float, Path]],
    out_video: Path,
) -> Path:
    """Overlay lip-synced subclips onto base_video strictly within their [start, end] windows."""
    width, height = _get_video_dimensions(base_video)
    inputs: list[str] = ["-i", str(base_video)]
    filters: list[str] = []
    cur_label = "[0:v]"

    for idx, (seg_start, seg_end, clip_path) in enumerate(segments, start=1):
        inputs.extend(["-i", str(clip_path)])
        lip_lbl = f"[lip{idx}]"
        out_lbl = f"[v{idx}]" if idx < len(segments) else "[vout]"
        filters.append(
            f"[{idx}:v]scale={width}:{height}:flags=bicubic,"
            f"setpts=PTS-STARTPTS+{seg_start:.6f}/TB{lip_lbl}"
        )
        filters.append(
            f"{cur_label}{lip_lbl}overlay=enable='between(t,{seg_start:.6f},{seg_end:.6f})':eof_action=pass{out_lbl}"
        )
        cur_label = out_lbl

    run_cmd(
        [
            "ffmpeg",
            "-y",
            *inputs,
            "-filter_complex",
            ";".join(filters),
            "-map",
            "[vout]",
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            str(out_video),
        ]
    )
    return out_video


def apply_segment_lipsync(
    aligned_plan: dict,
    muted_video_path: str | Path,
    vo_paths: dict[str, Path],
    video_duration: float,
    work_dir: str | Path,
    *,
    no_lipsync: bool = False,
) -> tuple[Path, bool]:
    """Run visual lip-sync ONLY on narration segments with lip_sync == true.

    Returns (video_path_for_mux, video_was_modified). Falls back cleanly to muted_video_path.
    """
    muted_p = Path(muted_video_path).resolve()
    if no_lipsync or not aligned_plan.get("enable_visual_lipsync", False):
        print("[Stage 6] Visual lip-sync disabled (--no-lipsync or plan flag); skipping.")
        return muted_p, False

    lip_items = [item for item in aligned_plan.get("narration", []) if item.get("lip_sync")]
    if not lip_items:
        print("[Stage 6] No narration items marked lip_sync=true; skipping.")
        return muted_p, False

    lip_dir = Path(work_dir).resolve() / "lipsync"
    lip_dir.mkdir(parents=True, exist_ok=True)
    processed_segments: list[tuple[float, float, Path]] = []

    try:
        for item in lip_items:
            line_id = str(item["id"])
            vo_wav = vo_paths.get(line_id)
            if vo_wav is None or not vo_wav.is_file():
                continue

            seg_start = max(0.0, float(item.get("exact_start_ms", round(float(item["start"]) * 1000.0))) / 1000.0)
            vo_dur = get_duration(vo_wav)
            seg_end = min(video_duration, seg_start + vo_dur)
            seg_dur = seg_end - seg_start
            if seg_dur < 0.12:
                continue

            seg_dir = lip_dir / line_id
            seg_dir.mkdir(parents=True, exist_ok=True)
            sub_clip = seg_dir / f"{line_id}_subclip.mp4"

            run_cmd(
                [
                    "ffmpeg",
                    "-y",
                    "-ss",
                    f"{seg_start:.6f}",
                    "-i",
                    str(muted_p),
                    "-t",
                    f"{seg_dur:.6f}",
                    "-r",
                    "25",
                    "-c:v",
                    "libx264",
                    "-preset",
                    "fast",
                    "-crf",
                    "16",
                    "-pix_fmt",
                    "yuv420p",
                    "-an",
                    str(sub_clip),
                ]
            )

            synced_clip = None
            try:
                synced_clip = _try_musetalk_subclip(sub_clip, vo_wav, seg_dir)
            except Exception as mt_exc:
                print(f"[Stage 6] MuseTalk failed on {line_id} ({mt_exc}); trying LatentSync...")

            if synced_clip is None:
                try:
                    synced_clip = _try_latentsync_subclip(sub_clip, vo_wav, seg_dir)
                except Exception as ls_exc:
                    print(f"[Stage 6] LatentSync failed on {line_id} ({ls_exc}).")

            if synced_clip is not None and synced_clip.is_file():
                processed_segments.append((seg_start, seg_end, synced_clip))
                print(f"[Stage 6] Lip-synced segment {line_id} [{seg_start:.2f}s - {seg_end:.2f}s]")

        if not processed_segments:
            print(
                "[Stage 6] MuseTalk/LatentSync weights not provisioned or unavailable; "
                "falling back cleanly to timing-only sync (original frames untouched)."
            )
            return muted_p, False

        lipsynced_video = Path(work_dir).resolve() / "lipsynced.mp4"
        _splice_lipsync_segments(muted_p, processed_segments, lipsynced_video)
        print(f"[Stage 6] Spliced {len(processed_segments)} lip-synced segment(s) -> {lipsynced_video}")
        return lipsynced_video, True
    except Exception as exc:
        print(f"[Stage 6] Visual lip-sync failed ({exc}); falling back to timing-only sync.")
        return muted_p, False
    finally:
        cleanup_vram()
