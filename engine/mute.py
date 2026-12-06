"""Stage 1: Extract temporary 48kHz analysis WAV and strip 100% of original audio."""

from __future__ import annotations

from pathlib import Path

from engine.audio_utils import (
    TARGET_SR,
    count_audio_streams,
    create_silent_wav,
    get_duration,
    has_audio_stream,
    run_cmd,
)


def prepare_muted_video(video_path: str | Path, work_dir: str | Path) -> tuple[Path, Path, float]:
    """Extract orig_analysis.wav before muting, strip audio via -c:v copy -an, and verify 0 audio streams.

    Returns (muted_video_path, orig_analysis_wav_path, video_duration_sec).
    """
    src_video = Path(video_path).resolve()
    if not src_video.is_file():
        raise FileNotFoundError(f"Input video not found: {src_video}")

    work = Path(work_dir).resolve()
    work.mkdir(parents=True, exist_ok=True)

    orig_analysis_wav = work / "orig_analysis.wav"
    muted_video = work / "muted.mp4"

    orig_duration = get_duration(src_video)

    if has_audio_stream(src_video):
        print(f"[Stage 1] Extracting 48kHz analysis WAV -> {orig_analysis_wav}")
        run_cmd(
            [
                "ffmpeg",
                "-y",
                "-i",
                str(src_video),
                "-vn",
                "-acodec",
                "pcm_s16le",
                "-ar",
                str(TARGET_SR),
                "-ac",
                "2",
                str(orig_analysis_wav),
            ]
        )
    else:
        print("[Stage 1] Warning: input video has 0 audio streams; creating silent analysis WAV.")
        create_silent_wav(orig_analysis_wav, orig_duration, sr=TARGET_SR, channels=2)

    print(f"[Stage 1] Stripping 100% original audio (-c:v copy -an) -> {muted_video}")
    run_cmd(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(src_video),
            "-c:v",
            "copy",
            "-an",
            str(muted_video),
        ]
    )

    remaining_audio = count_audio_streams(muted_video)
    if remaining_audio != 0:
        raise RuntimeError(f"Muted video verification failed: expected 0 audio streams, found {remaining_audio}")

    video_duration = get_duration(muted_video)
    if video_duration <= 0.0:
        video_duration = orig_duration

    print(f"[Stage 1] Verified 0 audio streams in {muted_video.name}; duration = {video_duration:.3f}s")
    return muted_video, orig_analysis_wav, video_duration
