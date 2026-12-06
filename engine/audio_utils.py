"""Shared FFmpeg, waveform, silence-trimming, and VRAM utilities."""

from __future__ import annotations

import gc
import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Iterable, Optional, Sequence

TARGET_SR = 48000


def run_cmd(
    cmd: Sequence[str],
    *,
    check: bool = True,
    env: Optional[dict[str, str]] = None,
    cwd: Optional[str | Path] = None,
) -> subprocess.CompletedProcess[str]:
    """Execute a subprocess command and raise a descriptive error on failure."""
    merged_env = os.environ.copy()
    if env:
        merged_env.update(env)
    proc = subprocess.run(
        list(cmd),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=merged_env,
        cwd=str(cwd) if cwd is not None else None,
    )
    if check and proc.returncode != 0:
        stderr_tail = (proc.stderr or "").strip()[-2000:]
        stdout_tail = (proc.stdout or "").strip()[-1000:]
        raise RuntimeError(
            f"Command failed (exit {proc.returncode}): {' '.join(cmd)}\n"
            f"STDOUT:\n{stdout_tail}\nSTDERR:\n{stderr_tail}"
        )
    return proc


def probe_media(path: str | Path) -> dict:
    """Return parsed ffprobe JSON metadata for format and streams."""
    proc = run_cmd(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration:stream=index,codec_type,codec_name,width,height,r_frame_rate,sample_rate,channels",
            "-of",
            "json",
            str(path),
        ]
    )
    return json.loads(proc.stdout or "{}")


def get_duration(path: str | Path) -> float:
    """Get exact media duration in seconds using ffprobe with soundfile fallback."""
    try:
        meta = probe_media(path)
        dur = meta.get("format", {}).get("duration")
        if dur is not None:
            return float(dur)
    except Exception:
        pass
    import soundfile as sf

    info = sf.info(str(path))
    return float(info.duration)


def has_audio_stream(path: str | Path) -> bool:
    """Return True if the media container has at least one audio stream."""
    proc = run_cmd(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "a",
            "-show_entries",
            "stream=index",
            "-of",
            "csv=p=0",
            str(path),
        ]
    )
    return bool(proc.stdout.strip())


def count_audio_streams(path: str | Path) -> int:
    """Return the exact number of audio streams in a media file."""
    proc = run_cmd(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "a",
            "-show_entries",
            "stream=index",
            "-of",
            "csv=p=0",
            str(path),
        ]
    )
    lines = [line for line in proc.stdout.splitlines() if line.strip()]
    return len(lines)


def cleanup_vram() -> None:
    """Force garbage collection and release cached CUDA VRAM."""
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
    except ImportError:
        pass


def ensure_wav_48k(
    src_path: str | Path,
    dst_path: str | Path,
    *,
    channels: int = 2,
    sample_rate: int = TARGET_SR,
) -> Path:
    """Convert any audio file to uncompressed PCM 16-bit WAV at target sample rate."""
    src = Path(src_path)
    dst = Path(dst_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    run_cmd(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(src),
            "-vn",
            "-ar",
            str(sample_rate),
            "-ac",
            str(channels),
            "-acodec",
            "pcm_s16le",
            str(dst),
        ]
    )
    return dst


def hard_trim_leading_silence(
    in_path: str | Path,
    out_path: str | Path,
    *,
    threshold_db: float = -45.0,
    target_sr: int = TARGET_SR,
    channels: Optional[int] = None,
    trim_tail: bool = True,
    tail_threshold_db: float = -55.0,
    pre_roll_ms: float = 20.0,
    fade_in_ms: float = 15.0,
    post_roll_ms: float = 25.0,
) -> tuple[int, float]:
    """Resample to target_sr first, trim silence with pre/post-roll, and apply a gentle fade-in.

    Keeps pre_roll_ms before the first sample above threshold_db (clamped to index 0) and applies
    a quarter-sine fade_in_ms ramp to prevent starting clicks/pops. Returns
    (trimmed_leading_samples, final_duration_sec).
    """
    import numpy as np
    import soundfile as sf

    in_p = Path(in_path)
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    info = sf.info(str(in_p))
    need_convert = (
        info.samplerate != target_sr
        or (channels is not None and info.channels != channels)
        or in_p.suffix.lower() != ".wav"
    )
    tmp_48k = out_p.with_suffix(".pretrim.wav")
    if need_convert:
        target_ch = channels if channels is not None else min(max(info.channels, 1), 2)
        ensure_wav_48k(in_p, tmp_48k, channels=target_ch, sample_rate=target_sr)
        read_path = tmp_48k
    else:
        read_path = in_p

    try:
        audio, sr = sf.read(str(read_path), dtype="float32", always_2d=True)
        if channels is not None and audio.shape[1] != channels:
            if channels == 2 and audio.shape[1] == 1:
                audio = np.repeat(audio, 2, axis=1)
            elif channels == 1 and audio.shape[1] > 1:
                audio = np.mean(audio, axis=1, keepdims=True)
            else:
                audio = audio[:, :channels]

        if audio.shape[0] == 0:
            sf.write(str(out_p), audio, sr, subtype="PCM_16")
            return 0, 0.0

        envelope = np.max(np.abs(audio), axis=1)
        peak = float(np.max(envelope))
        if peak <= 1e-7:
            sf.write(str(out_p), audio, sr, subtype="PCM_16")
            return 0, float(audio.shape[0] / sr)

        abs_thresh = 10.0 ** (threshold_db / 20.0)
        # Guard unusually quiet clips so they are not trimmed to zero samples.
        thresh = abs_thresh if peak >= abs_thresh * 2.0 else max(1e-6, peak * abs_thresh)

        above = np.flatnonzero(envelope > thresh)
        first_hit = int(above[0]) if above.size > 0 else 0
        pre_roll_samples = max(0, int(round((pre_roll_ms / 1000.0) * sr)))
        start_idx = max(0, first_hit - pre_roll_samples)

        end_idx = audio.shape[0]
        if trim_tail and above.size > 0:
            tail_abs = 10.0 ** (tail_threshold_db / 20.0)
            tail_thresh = tail_abs if peak >= tail_abs * 2.0 else max(1e-6, peak * tail_abs)
            above_tail = np.flatnonzero(envelope > tail_thresh)
            if above_tail.size > 0:
                guard = max(0, int(round((post_roll_ms / 1000.0) * sr)))
                end_idx = min(audio.shape[0], int(above_tail[-1]) + 1 + guard)

        if end_idx <= start_idx:
            end_idx = audio.shape[0]

        trimmed = audio[start_idx:end_idx].copy()
        if trimmed.shape[0] == 0:
            trimmed = audio[start_idx:].copy()

        fade_samples = min(trimmed.shape[0], max(0, int(round((fade_in_ms / 1000.0) * sr))))
        if fade_samples > 1:
            ramp = np.sin(np.linspace(0.0, 0.5 * np.pi, fade_samples, dtype=np.float32))
            trimmed[:fade_samples] *= ramp[:, None]

        sf.write(str(out_p), trimmed, sr, subtype="PCM_16")
        return start_idx, float(trimmed.shape[0] / sr)
    finally:
        if tmp_48k.exists():
            tmp_48k.unlink(missing_ok=True)


def _atempo_chain(factor: float) -> str:
    """Build an FFmpeg atempo filter chain supporting any positive speed factor."""
    stages: list[str] = []
    remaining = float(factor)
    while remaining > 2.0:
        stages.append("atempo=2.0")
        remaining /= 2.0
    while remaining < 0.5:
        stages.append("atempo=0.5")
        remaining /= 0.5
    stages.append(f"atempo={remaining:.6f}")
    return ",".join(stages)


def apply_atempo(
    in_path: str | Path,
    out_path: str | Path,
    factor: float,
    *,
    target_sr: int = TARGET_SR,
    channels: Optional[int] = None,
) -> Path:
    """Time-scale an audio file via FFmpeg atempo while preserving pitch."""
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    if abs(factor - 1.0) < 1e-4:
        if Path(in_path).resolve() != out_p.resolve():
            shutil.copy2(in_path, out_p)
        return out_p

    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(in_path),
        "-af",
        _atempo_chain(factor),
        "-ar",
        str(target_sr),
    ]
    if channels is not None:
        cmd.extend(["-ac", str(channels)])
    cmd.extend(["-acodec", "pcm_s16le", str(out_p)])
    run_cmd(cmd)
    return out_p


def resolve_vault_wav(repo_root: str | Path, vault_key: Optional[str]) -> Optional[Path]:
    """Return path to sfx_vault/<vault_key>.wav if present, else None."""
    if not vault_key:
        return None
    key = str(vault_key).strip()
    if not key:
        return None
    candidate = Path(repo_root) / "sfx_vault" / (key if key.endswith(".wav") else f"{key}.wav")
    return candidate if candidate.is_file() else None


def find_first_sample_above(
    samples: "object",
    sr: int,
    *,
    threshold_db: float = -45.0,
) -> int:
    """Return first sample index exceeding threshold_db (safe relative fallback for quiet signals)."""
    import numpy as np

    arr = np.asarray(samples, dtype=np.float32)
    if arr.ndim > 1:
        env = np.max(np.abs(arr), axis=1)
    else:
        env = np.abs(arr)
    if env.size == 0:
        return 0
    peak = float(np.max(env))
    if peak <= 1e-7:
        return 0
    abs_thresh = 10.0 ** (threshold_db / 20.0)
    thresh = abs_thresh if peak >= abs_thresh * 2.0 else max(1e-6, peak * abs_thresh)
    hits = np.flatnonzero(env > thresh)
    return int(hits[0]) if hits.size > 0 else 0


def create_silent_wav(out_path: str | Path, duration_sec: float, *, sr: int = TARGET_SR, channels: int = 2) -> Path:
    """Create a silent PCM WAV file of exact duration_sec."""
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    ch_layout = "stereo" if channels == 2 else "mono"
    run_cmd(
        [
            "ffmpeg",
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"anullsrc=r={sr}:cl={ch_layout}",
            "-t",
            f"{max(0.05, duration_sec):.6f}",
            "-acodec",
            "pcm_s16le",
            str(out_p),
        ]
    )
    return out_p


def iter_batched(items: Sequence, batch_size: int) -> Iterable[Sequence]:
    """Yield consecutive slices of size batch_size."""
    for idx in range(0, len(items), batch_size):
        yield items[idx : idx + batch_size]
