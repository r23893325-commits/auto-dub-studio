"""Stage 4: Hybrid 3-layer SFX generator + duration lock + isolated MMAudio foley bed."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfilt

from engine.audio_utils import (
    TARGET_SR,
    apply_atempo,
    cleanup_vram,
    ensure_wav_48k,
    get_duration,
    hard_trim_leading_silence,
    resolve_vault_wav,
    run_cmd,
)

AUDIOLDM2_MODEL = "cvssp/audioldm2"
MMAUDIO_REPO = "https://github.com/hkchengrex/MMAudio.git"


def _procedural_sfx_fallback(prompt: str, duration_sec: float, out_path: Path) -> None:
    """Synthesize crisp, keyword-aware procedural 48kHz stereo SFX when AudioLDM2 is unavailable."""
    sr = TARGET_SR
    dur = max(0.25, float(duration_sec))
    n = int(round(dur * sr))
    t = np.linspace(0.0, dur, n, endpoint=False, dtype=np.float64)
    rng = np.random.default_rng(abs(hash(prompt)) % (2**32))
    p = prompt.lower()

    if any(k in p for k in ("pop", "boing", "spring")):
        f0 = 260.0 if "boing" in p else 380.0
        freq = f0 + 340.0 * np.exp(-t * 14.0) + (90.0 * np.sin(2.0 * np.pi * 16.0 * t) if "boing" in p else 0.0)
        phase = 2.0 * np.pi * np.cumsum(freq) / sr
        sig = np.sin(phase) * np.exp(-t * (4.5 if "boing" in p else 11.0))
        sig += 0.25 * np.sin(2.0 * phase) * np.exp(-t * 16.0)
    elif any(k in p for k in ("thud", "boom", "slap", "knock", "tap")):
        f_start = 160.0 if "boom" in p or "thud" in p else 280.0
        f_end = 42.0 if "boom" in p or "thud" in p else 110.0
        freq = f_end + (f_start - f_end) * np.exp(-t * 22.0)
        phase = 2.0 * np.pi * np.cumsum(freq) / sr
        body = np.sin(phase) * np.exp(-t * (4.0 if "boom" in p else 10.0))
        noise = rng.normal(0.0, 1.0, n)
        sos = butter(3, [120.0 / (0.5 * sr), 2200.0 / (0.5 * sr)], btype="bandpass", output="sos")
        transient = sosfilt(sos, noise) * np.exp(-t * 28.0)
        sig = 0.8 * body + 0.45 * transient
    elif any(k in p for k in ("whistle", "slide")):
        freq = 620.0 + 750.0 * np.sin(np.pi * np.clip(t / dur, 0.0, 1.0))
        phase = 2.0 * np.pi * np.cumsum(freq) / sr
        sig = np.sin(phase) * np.minimum(1.0, t / 0.02) * np.minimum(1.0, (dur - t) / 0.03)
    elif any(k in p for k in ("whoosh", "swoosh", "zip", "slide")):
        noise = rng.normal(0.0, 1.0, n)
        sos = butter(3, [350.0 / (0.5 * sr), 4200.0 / (0.5 * sr)], btype="bandpass", output="sos")
        env = np.sin(np.pi * np.clip(t / dur, 0.0, 1.0)) ** 1.4
        sig = sosfilt(sos, noise) * env
    elif any(k in p for k in ("sparkle", "magic", "chime", "gong", "snap")):
        freqs = [1046.5, 1318.5, 1567.98, 2093.0] if "gong" not in p else [130.8, 196.0, 277.2, 392.0]
        sig = np.zeros(n, dtype=np.float64)
        for idx, f in enumerate(freqs):
            delay_s = int(idx * 0.035 * sr) if "gong" not in p else 0
            if delay_s < n:
                tt = t[: n - delay_s]
                decay = 5.5 if "gong" not in p else 1.4
                sig[delay_s:] += 0.3 * np.sin(2.0 * np.pi * f * tt) * np.exp(-tt * decay)
    elif any(k in p for k in ("fail", "horn", "sad")):
        freq = 293.66 * np.exp(-t * 0.35)
        phase = 2.0 * np.pi * np.cumsum(freq) / sr
        saw = 2.0 * (phase / (2.0 * np.pi) - np.floor(0.5 + phase / (2.0 * np.pi)))
        sos = butter(3, 1400.0 / (0.5 * sr), btype="lowpass", output="sos")
        sig = sosfilt(sos, saw) * np.minimum(1.0, t / 0.03) * np.exp(-t * 0.9)
    else:
        noise = rng.normal(0.0, 1.0, n)
        sos = butter(3, [250.0 / (0.5 * sr), 3200.0 / (0.5 * sr)], btype="bandpass", output="sos")
        sig = (0.5 * np.sin(2.0 * np.pi * 440.0 * t) + 0.5 * sosfilt(sos, noise)) * np.exp(-t * 4.0)

    peak = float(np.max(np.abs(sig)))
    if peak > 1e-8:
        sig = 0.85 * sig / peak
    stereo = np.stack([sig, sig], axis=1).astype(np.float32)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_path), stereo, sr, subtype="PCM_16")


def _load_audioldm2():
    """Load cvssp/audioldm2 in float16 on CUDA."""
    import torch
    from diffusers import AudioLDM2Pipeline

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    print(f"[Stage 4] Loading {AUDIOLDM2_MODEL} ({dtype} on {device})...")
    pipe = AudioLDM2Pipeline.from_pretrained(AUDIOLDM2_MODEL, torch_dtype=dtype)
    return pipe.to(device)


def _apply_studio_sfx_polish(
    in_wav: Path,
    dst_wav: Path,
    final_dur: float,
    *,
    trim_to_dur: bool = False,
) -> float:
    """Apply smooth qsin fade-in/out, 60Hz highpass, and soft limiter polish via FFmpeg."""
    dur = max(0.05, float(final_dur))
    fade_in_d = min(0.015, dur * 0.25)
    fade_out_d = min(0.25, max(0.10, dur * 0.25))
    if fade_out_d > dur * 0.45:
        fade_out_d = max(0.02, dur * 0.45)
    fade_out_st = max(0.0, dur - fade_out_d)

    af_chain = (
        f"highpass=f=60,"
        f"alimiter=limit=0.92,"
        f"afade=t=in:st=0:d={fade_in_d:.6f}:curve=qsin,"
        f"afade=t=out:st={fade_out_st:.6f}:d={fade_out_d:.6f}:curve=qsin"
    )
    cmd = ["ffmpeg", "-y", "-i", str(in_wav)]
    if trim_to_dur:
        cmd.extend(["-t", f"{dur:.6f}"])
    cmd.extend(
        [
            "-af",
            af_chain,
            "-ar",
            str(TARGET_SR),
            "-ac",
            "2",
            "-acodec",
            "pcm_s16le",
            str(dst_wav),
        ]
    )
    run_cmd(cmd)
    return get_duration(dst_wav)


def _process_vault_sfx(
    src_wav: Path,
    dst_wav: Path,
    cue: dict,
    tmp_dir: Path,
    cue_id: str,
) -> tuple[float, float]:
    """Keep natural 1.0x speed/pitch, 20ms pre-roll, 120ms tail post-roll, safety cap, and studio fades."""
    trimmed_wav = tmp_dir / f"{cue_id}_vault_trim.wav"
    _, cur_dur = hard_trim_leading_silence(
        src_wav,
        trimmed_wav,
        threshold_db=-45.0,
        target_sr=TARGET_SR,
        channels=2,
        trim_tail=True,
        tail_threshold_db=-42.0,
        pre_roll_ms=20.0,
        fade_in_ms=15.0,
        post_roll_ms=120.0,
    )

    max_dur_val = float(cue["max_dur"]) if cue.get("max_dur") is not None else 2.8
    dur_val = float(cue["dur"]) if cue.get("dur") is not None else 1.8
    cap_dur = max(max_dur_val, dur_val, 1.5)

    exceeds_cap = cur_dur > cap_dur
    final_dur = cap_dur if exceeds_cap else cur_dur
    actual_dur = _apply_studio_sfx_polish(trimmed_wav, dst_wav, final_dur, trim_to_dur=exceeds_cap)
    return actual_dur, cap_dur


def _lock_sfx_duration(
    src_wav: Path,
    dst_wav: Path,
    target_dur_sec: Optional[float],
    tmp_dir: Path,
    cue_id: str,
) -> float:
    """Trim silence with 20ms pre-roll + 120ms post-roll, fit duration cleanly, and apply studio fades."""
    trimmed_wav = tmp_dir / f"{cue_id}_leadtrim.wav"
    _, cur_dur = hard_trim_leading_silence(
        src_wav,
        trimmed_wav,
        threshold_db=-45.0,
        target_sr=TARGET_SR,
        channels=2,
        trim_tail=True,
        tail_threshold_db=-42.0,
        pre_roll_ms=20.0,
        fade_in_ms=15.0,
        post_roll_ms=120.0,
    )

    if target_dur_sec is None or target_dur_sec <= 0.05:
        return _apply_studio_sfx_polish(trimmed_wav, dst_wav, cur_dur, trim_to_dur=False)

    tempo_factor = cur_dur / target_dur_sec if target_dur_sec > 0 else 1.0
    working_wav = trimmed_wav

    if 0.75 <= tempo_factor <= 1.35 and abs(tempo_factor - 1.0) > 0.01:
        stretched_wav = tmp_dir / f"{cue_id}_stretched.wav"
        apply_atempo(trimmed_wav, stretched_wav, tempo_factor, target_sr=TARGET_SR, channels=2)
        retrimmed_wav = tmp_dir / f"{cue_id}_retrim.wav"
        _, cur_dur = hard_trim_leading_silence(
            stretched_wav,
            retrimmed_wav,
            threshold_db=-45.0,
            target_sr=TARGET_SR,
            channels=2,
            trim_tail=True,
            tail_threshold_db=-42.0,
            pre_roll_ms=20.0,
            fade_in_ms=15.0,
            post_roll_ms=120.0,
        )
        working_wav = retrimmed_wav

    exceeds_target = cur_dur > target_dur_sec
    clip_dur = target_dur_sec if exceeds_target else cur_dur
    return _apply_studio_sfx_polish(working_wav, dst_wav, clip_dur, trim_to_dur=exceeds_target)


def _third_party_cache_dir() -> Path:
    if Path("/tmp").is_dir() and os.access("/tmp", os.W_OK):
        return Path("/tmp/auto_dub_third_party")
    return Path.cwd() / "third_party"


def _run_mmaudio_foley_subprocess(
    muted_video_path: Path,
    foley_cfg: dict,
    video_duration: float,
    work_dir: Path,
) -> Optional[Path]:
    """Run MMAudio (large_44k_v2) in an isolated subprocess; return foley_bed.wav or None."""
    if not foley_cfg.get("enabled", False):
        return None

    foley_dir = work_dir / "foley_chunks"
    foley_dir.mkdir(parents=True, exist_ok=True)
    foley_out = work_dir / "foley_bed.wav"

    tp_dir = _third_party_cache_dir()
    tp_dir.mkdir(parents=True, exist_ok=True)
    repo_dir = tp_dir / "MMAudio"
    venv_dir = tp_dir / "venv_mmaudio"

    try:
        if not (repo_dir / "demo.py").is_file():
            print(f"[Stage 4] Cloning MMAudio -> {repo_dir}")
            run_cmd(["git", "clone", "--depth", "1", MMAUDIO_REPO, str(repo_dir)])

        venv_py = venv_dir / "bin" / "python"
        if not venv_py.is_file():
            print(f"[Stage 4] Creating isolated MMAudio venv -> {venv_dir}")
            run_cmd([sys.executable, "-m", "venv", "--system-site-packages", str(venv_dir)])
            run_cmd(
                [
                    str(venv_py),
                    "-m",
                    "pip",
                    "install",
                    "-q",
                    "--no-cache-dir",
                    "open_clip_torch",
                    "torchdiffeq",
                    "tensordict",
                    "av",
                    "colorlog",
                    "ftfy",
                    "regex",
                    "timm",
                    "einops",
                ],
                check=False,
            )
            run_cmd([str(venv_py), "-m", "pip", "install", "-q", "--no-cache-dir", "--no-deps", "-e", str(repo_dir)])

        prompt = str(foley_cfg.get("prompt", "subtle realistic room foley"))
        neg_prompt = str(foley_cfg.get("negative_prompt", "music, singing, speech, talking, vocals"))
        variant = str(foley_cfg.get("model", "large_44k_v2")).replace("mmaudio_", "")
        if variant not in {"small_16k", "small_44k", "medium_44k", "large_44k", "large_44k_v2"}:
            variant = "large_44k_v2"

        # Process in <=12s chunks so MMAudio stays near its 8-12s training horizon and <8GB VRAM.
        chunk_len = 12.0
        overlap = 1.0
        chunks: list[tuple[float, float]] = []
        if video_duration <= 14.0:
            chunks.append((0.0, video_duration))
        else:
            t = 0.0
            while t < video_duration - 0.1:
                end = min(video_duration, t + chunk_len)
                chunks.append((t, end - t))
                if end >= video_duration:
                    break
                t += chunk_len - overlap

        rendered_chunks: list[Path] = []
        for idx, (start_s, dur_s) in enumerate(chunks):
            sub_vid = foley_dir / f"seg_{idx:02d}.mp4"
            seg_out_dir = foley_dir / f"out_{idx:02d}"
            seg_out_dir.mkdir(parents=True, exist_ok=True)
            run_cmd(
                [
                    "ffmpeg",
                    "-y",
                    "-ss",
                    f"{start_s:.4f}",
                    "-i",
                    str(muted_video_path),
                    "-t",
                    f"{dur_s:.4f}",
                    "-c:v",
                    "libx264",
                    "-preset",
                    "ultrafast",
                    "-an",
                    str(sub_vid),
                ]
            )
            proc = subprocess.run(
                [
                    str(venv_py),
                    str(repo_dir / "demo.py"),
                    "--variant",
                    variant,
                    "--video",
                    str(sub_vid),
                    "--duration",
                    f"{dur_s:.3f}",
                    "--prompt",
                    prompt,
                    "--negative_prompt",
                    neg_prompt,
                    "--skip_video_composite",
                    "--output",
                    str(seg_out_dir),
                ],
                cwd=str(repo_dir),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            if proc.returncode != 0:
                raise RuntimeError(f"MMAudio failed on chunk {idx}: {proc.stderr[-1200:]}")

            audio_files = sorted(
                list(seg_out_dir.glob("*.flac")) + list(seg_out_dir.glob("*.wav")),
                key=lambda p: p.stat().st_mtime,
            )
            if not audio_files:
                raise RuntimeError(f"MMAudio produced no audio in {seg_out_dir}")
            wav_chunk = foley_dir / f"chunk_{idx:02d}.wav"
            ensure_wav_48k(audio_files[-1], wav_chunk, channels=2)
            rendered_chunks.append(wav_chunk)

        if len(rendered_chunks) == 1:
            run_cmd(
                [
                    "ffmpeg",
                    "-y",
                    "-i",
                    str(rendered_chunks[0]),
                    "-t",
                    f"{video_duration:.6f}",
                    "-ar",
                    str(TARGET_SR),
                    "-ac",
                    "2",
                    "-acodec",
                    "pcm_s16le",
                    str(foley_out),
                ]
            )
        else:
            inputs: list[str] = []
            for p in rendered_chunks:
                inputs.extend(["-i", str(p)])
            filter_parts: list[str] = []
            cur_label = "[0:a]"
            for i in range(1, len(rendered_chunks)):
                nxt = f"[{i}:a]"
                out_lbl = f"[cf{i}]" if i < len(rendered_chunks) - 1 else "[cf_all]"
                filter_parts.append(f"{cur_label}{nxt}acrossfade=d={overlap:.2f}:c1=tri:c2=tri{out_lbl}")
                cur_label = out_lbl
            filter_parts.append(f"{cur_label}apad,atrim=0:{video_duration:.6f}[out]")
            run_cmd(
                [
                    "ffmpeg",
                    "-y",
                    *inputs,
                    "-filter_complex",
                    ";".join(filter_parts),
                    "-map",
                    "[out]",
                    "-ar",
                    str(TARGET_SR),
                    "-ac",
                    "2",
                    "-acodec",
                    "pcm_s16le",
                    str(foley_out),
                ]
            )

        print(f"[Stage 4] MMAudio foley bed ready -> {foley_out}")
        return foley_out
    except Exception as exc:
        print(f"[Stage 4] MMAudio foley bed skipped gracefully ({exc})")
        return None


def generate_sfx_tracks(
    aligned_plan: dict,
    vocal_sfx_paths: dict[str, Path],
    muted_video_path: str | Path,
    video_duration: float,
    work_dir: str | Path,
    repo_root: str | Path,
) -> tuple[dict[str, Path], Optional[Path]]:
    """Build all SFX cues (Vault -> Qwen Vocal -> AudioLDM2/Procedural) + optional MMAudio bed.

    Updates aligned_plan cue exact_end_ms where previously None and returns (sfx_ready_paths, foley_bed_path).
    """
    work = Path(work_dir).resolve()
    repo = Path(repo_root).resolve()
    raw_dir = work / "sfx_raw"
    tmp_dir = work / "sfx_tmp"
    ready_dir = work / "sfx_ready"
    raw_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    ready_dir.mkdir(parents=True, exist_ok=True)

    cues = aligned_plan.get("sfx_cues", [])
    discrete_needed: list[dict] = []
    source_paths: dict[str, Path] = {}

    for cue in cues:
        cue_id = str(cue["id"])
        vault_wav = resolve_vault_wav(repo, cue.get("vault_key"))
        if vault_wav is not None:
            raw_copy = raw_dir / f"{cue_id}_vault.wav"
            ensure_wav_48k(vault_wav, raw_copy, channels=2)
            source_paths[cue_id] = raw_copy
            cue["sfx_source"] = f"vault:{vault_wav.name}"
        elif cue.get("type") == "vocal" and cue_id in vocal_sfx_paths and vocal_sfx_paths[cue_id].is_file():
            source_paths[cue_id] = vocal_sfx_paths[cue_id]
            cue["sfx_source"] = "qwen3_tts_vocal"
        else:
            discrete_needed.append(cue)

    # Generate discrete SFX via AudioLDM2 (lazy loaded once, then freed immediately)
    if discrete_needed:
        pipe = None
        try:
            pipe = _load_audioldm2()
            for cue in discrete_needed:
                cue_id = str(cue["id"])
                prompt = str(cue.get("prompt") or cue.get("text") or "clean studio sound effect")
                exact_start_ms = int(cue["exact_start_ms"])
                exact_end_ms = cue.get("exact_end_ms")
                target_dur = (
                    (int(exact_end_ms) - exact_start_ms) / 1000.0
                    if exact_end_ms is not None
                    else float(cue.get("dur", 1.2))
                )
                gen_len = max(1.5, min(10.0, target_dur + 0.7))
                raw_out = raw_dir / f"{cue_id}_ldm2.wav"
                try:
                    result = pipe(
                        prompt,
                        num_inference_steps=60,
                        guidance_scale=3.5,
                        audio_length_in_s=float(gen_len),
                    )
                    audio_arr = np.asarray(result.audios[0], dtype=np.float32)
                    if not np.all(np.isfinite(audio_arr)) or float(np.max(np.abs(audio_arr))) < 1e-4:
                        raise ValueError("AudioLDM2 produced non-finite or silent output")
                    sf.write(str(raw_out), audio_arr, 16000, subtype="PCM_16")
                    source_paths[cue_id] = raw_out
                    cue["sfx_source"] = "audioldm2"
                except Exception as inner_exc:
                    print(f"[Stage 4] AudioLDM2 failed for {cue_id} ({inner_exc}); using procedural fallback.")
                    _procedural_sfx_fallback(prompt, target_dur, raw_out)
                    source_paths[cue_id] = raw_out
                    cue["sfx_source"] = "procedural_fallback"
        except Exception as load_exc:
            print(f"[Stage 4] AudioLDM2 unavailable ({load_exc}); using procedural SciPy SFX fallback.")
            for cue in discrete_needed:
                cue_id = str(cue["id"])
                prompt = str(cue.get("prompt") or cue.get("text") or "clean studio sound effect")
                exact_start_ms = int(cue["exact_start_ms"])
                exact_end_ms = cue.get("exact_end_ms")
                target_dur = (
                    (int(exact_end_ms) - exact_start_ms) / 1000.0
                    if exact_end_ms is not None
                    else float(cue.get("dur", 1.2))
                )
                raw_out = raw_dir / f"{cue_id}_proc.wav"
                _procedural_sfx_fallback(prompt, target_dur, raw_out)
                source_paths[cue_id] = raw_out
                cue["sfx_source"] = "procedural_fallback"
        finally:
            del pipe
            cleanup_vram()

    # Trim silence with pre/post-roll, preserve natural vault duration, and polish every SFX cue
    ready_paths: dict[str, Path] = {}
    for cue in cues:
        cue_id = str(cue["id"])
        src = source_paths[cue_id]
        dst = ready_dir / f"{cue_id}.wav"
        start_ms = int(cue["exact_start_ms"])
        end_ms = cue.get("exact_end_ms")
        is_vault = str(cue.get("sfx_source", "")).startswith("vault:")

        if is_vault:
            final_dur, cap_dur = _process_vault_sfx(src, dst, cue, tmp_dir, cue_id)
            cue["exact_end_ms"] = start_ms + int(round(final_dur * 1000.0))
            cue["final_sfx_dur_ms"] = int(round(final_dur * 1000.0))
            ready_paths[cue_id] = dst
            print(
                f"[Stage 4] SFX {cue_id} [{cue.get('sfx_source')}]: "
                f"start={start_ms}ms, dur={final_dur:.3f}s (natural vault, cap={cap_dur:.2f}s)"
            )
        else:
            target_dur = ((int(end_ms) - start_ms) / 1000.0) if end_ms is not None else None
            final_dur = _lock_sfx_duration(src, dst, target_dur, tmp_dir, cue_id)
            if end_ms is None:
                cue["exact_end_ms"] = start_ms + int(round(final_dur * 1000.0))
            cue["final_sfx_dur_ms"] = int(round(final_dur * 1000.0))
            ready_paths[cue_id] = dst
            print(
                f"[Stage 4] SFX {cue_id} [{cue.get('sfx_source')}]: "
                f"start={start_ms}ms, dur={final_dur:.3f}s (target={target_dur})"
            )

    foley_bed_path = _run_mmaudio_foley_subprocess(
        Path(muted_video_path),
        aligned_plan.get("foley_bed", {}),
        video_duration,
        work,
    )
    return ready_paths, foley_bed_path
