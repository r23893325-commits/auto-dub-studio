"""Stage 5: Full-duration & multi-segment instrumental BGM generator (Vault / ACE-Step 1.5 / MusicGen)."""

from __future__ import annotations

import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import soundfile as sf

from engine.audio_utils import (
    TARGET_SR,
    cleanup_vram,
    create_silent_wav,
    ensure_wav_48k,
    get_duration,
    iter_batched,
    run_cmd,
)

ACESTEP_REPO = "https://github.com/ACE-Step/ACE-Step-1.5.git"
MUSICGEN_MODEL = "facebook/musicgen-medium"
DEFAULT_BGM_PROMPT = (
    "Upbeat playful instrumental background music, clean studio mix, strictly instrumental, no vocals"
)


def _repo_root_from_module(repo_root: str | Path | None = None) -> Path:
    if repo_root is not None:
        return Path(repo_root).resolve()
    return Path(__file__).resolve().parent.parent


def _third_party_cache_dir() -> Path:
    if Path("/tmp").is_dir() and os.access("/tmp", os.W_OK):
        return Path("/tmp/auto_dub_third_party")
    return Path.cwd() / "third_party"


def _is_non_silent(wav_path: Path, min_rms: float = 1e-4) -> bool:
    if not wav_path.is_file() or wav_path.stat().st_size == 0:
        return False
    data, _ = sf.read(str(wav_path), dtype="float32")
    if data.size == 0 or not np.all(np.isfinite(data)):
        return False
    rms = float(np.sqrt(np.mean(data**2)))
    return rms >= min_rms


def _resolve_bgm_vault_asset(repo_root: Path, vault_key: Optional[str]) -> Optional[Path]:
    """Return path to bgm_vault/<vault_key>.wav or .mp3 if present, else None."""
    if not vault_key:
        return None
    key = str(vault_key).strip()
    if not key:
        return None
    vault_dir = repo_root / "bgm_vault"
    if not vault_dir.is_dir():
        return None

    candidates = [vault_dir / key] if Path(key).suffix.lower() in {".wav", ".mp3"} else [
        vault_dir / f"{key}.wav",
        vault_dir / f"{key}.mp3",
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def _fit_vault_audio_to_duration(src_audio: Path, dst_wav: Path, target_dur: float) -> Path:
    """Trim or seamlessly loop a bgm_vault asset to exact target_dur at 48kHz stereo."""
    dst_wav.parent.mkdir(parents=True, exist_ok=True)
    src_dur = get_duration(src_audio)
    cmd = ["ffmpeg", "-y"]
    if src_dur + 0.02 < target_dur:
        cmd.extend(["-stream_loop", "-1"])
    cmd.extend(
        [
            "-i",
            str(src_audio),
            "-t",
            f"{target_dur:.6f}",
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
    return dst_wav


def _apply_fades_and_volume(
    in_wav: Path,
    out_wav: Path,
    duration_sec: float,
    *,
    fade_in_sec: float,
    fade_out_sec: float,
    volume: float = 1.0,
) -> Path:
    """Trim/pad to duration_sec and apply fade-in, fade-out, and relative volume scaling."""
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    dur = max(0.05, float(duration_sec))
    filters = [f"apad,atrim=0:{dur:.6f}"]

    fi = min(max(0.0, float(fade_in_sec)), dur * 0.45)
    fo = min(max(0.0, float(fade_out_sec)), dur * 0.45)
    if fi > 0.0:
        filters.append(f"afade=t=in:st=0:d={fi:.4f}")
    if fo > 0.0 and dur > fo:
        filters.append(f"afade=t=out:st={max(0.0, dur - fo):.4f}:d={fo:.4f}")
    if abs(float(volume) - 1.0) > 1e-4:
        filters.append(f"volume={max(0.0, float(volume)):.6f}")

    run_cmd(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(in_wav),
            "-af",
            ",".join(filters),
            "-ar",
            str(TARGET_SR),
            "-ac",
            "2",
            "-acodec",
            "pcm_s16le",
            str(out_wav),
        ]
    )
    return out_wav


def _crossfade_wav_chunks(chunk_paths: list[Path], duration_sec: float, out_wav: Path, crossfade_sec: float = 2.0) -> None:
    """Crossfade multiple 48kHz stereo WAV chunks cleanly into exact duration_sec."""
    if len(chunk_paths) == 1:
        run_cmd(
            [
                "ffmpeg",
                "-y",
                "-i",
                str(chunk_paths[0]),
                "-af",
                f"apad,atrim=0:{duration_sec:.6f}",
                "-ar",
                str(TARGET_SR),
                "-ac",
                "2",
                "-acodec",
                "pcm_s16le",
                str(out_wav),
            ]
        )
        return

    inputs_cmd: list[str] = []
    for p in chunk_paths:
        inputs_cmd.extend(["-i", str(p)])
    filters: list[str] = []
    cur = "[0:a]"
    for i in range(1, len(chunk_paths)):
        nxt = f"[{i}:a]"
        out_lbl = f"[cf{i}]" if i < len(chunk_paths) - 1 else "[cf_all]"
        filters.append(f"{cur}{nxt}acrossfade=d={crossfade_sec:.2f}:c1=tri:c2=tri{out_lbl}")
        cur = out_lbl
    filters.append(f"{cur}apad,atrim=0:{duration_sec:.6f}[out]")
    run_cmd(
        [
            "ffmpeg",
            "-y",
            *inputs_cmd,
            "-filter_complex",
            ";".join(filters),
            "-map",
            "[out]",
            "-ar",
            str(TARGET_SR),
            "-ac",
            "2",
            "-acodec",
            "pcm_s16le",
            str(out_wav),
        ]
    )


def _generate_acestep_batch(jobs: list[tuple[str, str, float, Path]], work_tmp: Path) -> set[str]:
    """Run ACE-Step 1.5 once in an isolated subprocess for one or more (job_id, prompt, dur, out_wav) jobs."""
    if not jobs:
        return set()

    tp_dir = _third_party_cache_dir()
    tp_dir.mkdir(parents=True, exist_ok=True)
    repo_dir = tp_dir / "ACE-Step-1.5"
    venv_dir = tp_dir / "venv_acestep"
    save_dir = work_tmp / "acestep_out"
    save_dir.mkdir(parents=True, exist_ok=True)
    completed: set[str] = set()

    try:
        if not repo_dir.is_dir():
            print(f"[Stage 5] Cloning ACE-Step 1.5 -> {repo_dir}")
            run_cmd(["git", "clone", "--depth", "1", ACESTEP_REPO, str(repo_dir)])

        venv_py = venv_dir / "bin" / "python"
        if not venv_py.is_file():
            print(f"[Stage 5] Creating isolated ACE-Step venv -> {venv_dir}")
            run_cmd([sys.executable, "-m", "venv", "--system-site-packages", str(venv_dir)])
            nano_vllm = repo_dir / "acestep" / "third_parts" / "nano-vllm"
            if nano_vllm.is_dir():
                run_cmd(
                    [str(venv_py), "-m", "pip", "install", "-q", "--no-cache-dir", "-e", str(nano_vllm)],
                    check=False,
                )
            run_cmd(
                [str(venv_py), "-m", "pip", "install", "-q", "--no-cache-dir", "--no-build-isolation", "-e", str(repo_dir)]
            )

        serialized_jobs = [(jid, prompt, float(dur), str(save_dir / jid)) for jid, prompt, dur, _ in jobs]
        runner_script = work_tmp / "_run_acestep_batch.py"
        runner_script.write_text(
            f"""import json
from pathlib import Path
from acestep.handler import AceStepHandler
from acestep.llm_inference import LLMHandler
from acestep.inference import GenerationParams, GenerationConfig, generate_music

repo_root = {str(repo_dir)!r}
ckpt_dir = str(Path(repo_root) / "checkpoints")
dit = AceStepHandler()
llm = LLMHandler()
dit.initialize_service(
    project_root=repo_root,
    config_path="acestep-v15-turbo",
    device="cuda",
    offload_to_cpu=True,
)
llm.initialize(
    checkpoint_dir=ckpt_dir,
    lm_model_path="acestep-5Hz-lm-0.6B",
    backend="pt",
    device="cuda",
)

jobs = {serialized_jobs!r}
results = {{}}
for jid, prompt, dur, job_save_dir in jobs:
    Path(job_save_dir).mkdir(parents=True, exist_ok=True)
    params = GenerationParams(
        caption=prompt,
        lyrics="[Instrumental]",
        instrumental=True,
        duration=dur,
    )
    config = GenerationConfig(
        batch_size=1,
        audio_format="wav",
    )
    res = generate_music(dit, llm, params, config, save_dir=job_save_dir)
    if res.success and res.audios:
        results[jid] = str(res.audios[0]["path"])

print("ACESTEP_BATCH_JSON=" + json.dumps(results))
""",
            encoding="utf-8",
        )

        proc = subprocess.run(
            [str(venv_py), str(runner_script)],
            cwd=str(repo_dir),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        if proc.returncode != 0:
            raise RuntimeError(proc.stderr[-1500:] or proc.stdout[-1000:])

        import json

        mapped: dict[str, str] = {}
        for line in proc.stdout.splitlines():
            if line.startswith("ACESTEP_BATCH_JSON="):
                mapped = json.loads(line.split("=", 1)[1].strip())
                break

        for jid, _prompt, _dur, out_wav in jobs:
            raw_path = Path(mapped[jid]) if jid in mapped else None
            if raw_path is None or not raw_path.is_file():
                job_dir = save_dir / jid
                cands = sorted(job_dir.glob("*.*"), key=lambda p: p.stat().st_mtime) if job_dir.is_dir() else []
                raw_path = cands[-1] if cands else None
            if raw_path is None or not raw_path.is_file():
                continue
            ensure_wav_48k(raw_path, out_wav, channels=2)
            if _is_non_silent(out_wav):
                completed.add(jid)
                print(f"[Stage 5] ACE-Step 1.5 BGM [{jid}] -> {out_wav}")
            else:
                out_wav.unlink(missing_ok=True)

        return completed
    except Exception as exc:
        print(f"[Stage 5] ACE-Step 1.5 unavailable or failed ({exc}); falling back to MusicGen-Medium.")
        return completed


def _generate_musicgen_batch(jobs: list[tuple[str, str, float, Path]], work_tmp: Path) -> set[str]:
    """Load facebook/musicgen-medium (float16) once and synthesize all remaining BGM jobs."""
    if not jobs:
        return set()

    model = None
    processor = None
    completed: set[str] = set()
    try:
        import torch
        from transformers import AutoProcessor, MusicgenForConditionalGeneration

        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if device == "cuda" else torch.float32
        print(f"[Stage 5] Loading {MUSICGEN_MODEL} ({dtype} on {device}) for {len(jobs)} BGM job(s)...")
        processor = AutoProcessor.from_pretrained(MUSICGEN_MODEL)
        model = MusicgenForConditionalGeneration.from_pretrained(MUSICGEN_MODEL, torch_dtype=dtype).to(device)
        sr = int(model.config.audio_encoder.sampling_rate)

        seg_sec = 30.0
        crossfade_sec = 2.0
        step_sec = seg_sec - crossfade_sec

        for job_idx, (jid, prompt, duration_sec, out_wav) in enumerate(jobs):
            try:
                n_chunks = 1 if duration_sec <= seg_sec else int(math.ceil((duration_sec - seg_sec) / step_sec)) + 1
                chunk_paths: list[Path] = []
                for c_idx in range(n_chunks):
                    chunk_dur = duration_sec if n_chunks == 1 else seg_sec
                    # 50 tokens/sec at MusicGen frame rate; add 0.5s margin capped at 30s (1500 tokens).
                    max_new_tokens = (
                        1500 if n_chunks > 1 else max(50, min(1500, int(math.ceil(chunk_dur * 50.0)) + 25))
                    )
                    torch.manual_seed(42 + job_idx * 100 + c_idx)
                    inputs = processor(text=[prompt], padding=True, return_tensors="pt").to(device)
                    with torch.no_grad():
                        audio_values = model.generate(
                            **inputs,
                            max_new_tokens=max_new_tokens,
                            do_sample=True,
                            guidance_scale=3.0,
                        )
                    audio_np = audio_values[0, 0].detach().cpu().float().numpy()
                    if not np.all(np.isfinite(audio_np)) or float(np.max(np.abs(audio_np))) < 1e-4:
                        raise RuntimeError(f"MusicGen segment {jid} chunk {c_idx} silent or non-finite")

                    raw_chunk = work_tmp / f"mg_{jid}_raw_{c_idx:02d}.wav"
                    wav_chunk = work_tmp / f"mg_{jid}_48k_{c_idx:02d}.wav"
                    sf.write(str(raw_chunk), audio_np, sr, subtype="PCM_16")
                    ensure_wav_48k(raw_chunk, wav_chunk, channels=2)
                    chunk_paths.append(wav_chunk)

                _crossfade_wav_chunks(chunk_paths, duration_sec, out_wav, crossfade_sec=crossfade_sec)
                if _is_non_silent(out_wav):
                    completed.add(jid)
                    print(f"[Stage 5] MusicGen-Medium BGM [{jid}] ({n_chunks} chunk(s), {duration_sec:.2f}s) -> {out_wav}")
            except Exception as seg_exc:
                print(f"[Stage 5] MusicGen-Medium failed for [{jid}] ({seg_exc}); will use fallback.")

        return completed
    except Exception as exc:
        print(f"[Stage 5] MusicGen-Medium unavailable ({exc}); using procedural bed fallback.")
        return completed
    finally:
        del model, processor
        cleanup_vram()


def _procedural_bgm_fallback(duration_sec: float, out_wav: Path) -> None:
    """Last-resort clean instrumental pizzicato/marimba loop when GPU weights are unavailable."""
    sr = TARGET_SR
    n = int(round(max(0.5, duration_sec) * sr))
    sig = np.zeros(n, dtype=np.float64)
    notes = [261.63, 329.63, 392.00, 329.63, 293.66, 349.23, 440.00, 392.00]
    beat_sec = 0.25  # 120 BPM eighth-note groove
    step_samples = int(beat_sec * sr)
    note_len = int(0.22 * sr)
    nt = np.linspace(0.0, 0.22, note_len, endpoint=False, dtype=np.float64)

    for idx, pos in enumerate(range(0, n, step_samples)):
        f = notes[idx % len(notes)]
        end = min(n, pos + note_len)
        seg_t = nt[: end - pos]
        tone = (0.65 * np.sin(2.0 * np.pi * f * seg_t) + 0.25 * np.sin(4.0 * np.pi * f * seg_t)) * np.exp(
            -seg_t * 11.0
        )
        sig[pos:end] += tone
        if idx % 2 == 0:
            bass = 0.4 * np.sin(2.0 * np.pi * (f * 0.5) * seg_t) * np.exp(-seg_t * 7.0)
            sig[pos:end] += bass

    peak = float(np.max(np.abs(sig)))
    if peak > 1e-8:
        sig = 0.6 * sig / peak
    stereo = np.stack([sig, sig], axis=1).astype(np.float32)
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_wav), stereo, sr, subtype="PCM_16")


def _synthesize_bgm_jobs(jobs: list[tuple[str, str, float, Path]], work_tmp: Path) -> None:
    """Synthesize all (job_id, prompt, dur, out_wav) jobs via ACE-Step -> MusicGen -> procedural fallback."""
    if not jobs:
        return

    done = _generate_acestep_batch(jobs, work_tmp)
    remaining = [job for job in jobs if job[0] not in done]
    if remaining:
        done_mg = _generate_musicgen_batch(remaining, work_tmp)
        done |= done_mg
        remaining = [job for job in jobs if job[0] not in done]

    for jid, _prompt, dur, out_wav in remaining:
        print(f"[Stage 5] Procedural BGM fallback [{jid}] ({dur:.2f}s) -> {out_wav}")
        _procedural_bgm_fallback(dur, out_wav)


def _composite_segments_onto_canvas(
    placed_segments: list[tuple[Path, int]],
    video_duration: float,
    out_wav: Path,
    work_tmp: Path,
) -> Path:
    """Composite rendered BGM segments onto a silent 48kHz stereo canvas via adelay + amix(normalize=0)."""
    canvas = work_tmp / "bgm_canvas.wav"
    create_silent_wav(canvas, video_duration, sr=TARGET_SR, channels=2)

    if not placed_segments:
        canvas.replace(out_wav)
        return out_wav

    batch_size = 24
    batches = list(iter_batched(placed_segments, batch_size))
    current_canvas = canvas

    for b_idx, batch in enumerate(batches):
        is_last = b_idx == len(batches) - 1
        target = out_wav if is_last else (work_tmp / f"bgm_canvas_b{b_idx}.wav")

        inputs: list[str] = ["-i", str(current_canvas)]
        filters: list[str] = [f"[0:a]aformat=sample_rates={TARGET_SR}:channel_layouts=stereo[base]"]
        labels = ["[base]"]

        for s_idx, (seg_wav, start_ms) in enumerate(batch, start=1):
            inputs.extend(["-i", str(seg_wav)])
            lbl = f"[seg{s_idx}]"
            chain = f"[{s_idx}:a]aformat=sample_rates={TARGET_SR}:channel_layouts=stereo"
            if start_ms > 0:
                chain += f",adelay={start_ms}|{start_ms}"
            filters.append(chain + lbl)
            labels.append(lbl)

        filters.append(
            f"{''.join(labels)}amix=inputs={len(labels)}:duration=first:normalize=0,"
            f"apad,atrim=0:{video_duration:.6f}[out]"
        )
        run_cmd(
            [
                "ffmpeg",
                "-y",
                *inputs,
                "-filter_complex",
                ";".join(filters),
                "-map",
                "[out]",
                "-ar",
                str(TARGET_SR),
                "-ac",
                "2",
                "-acodec",
                "pcm_s16le",
                str(target),
            ]
        )
        if current_canvas != canvas and current_canvas.exists():
            current_canvas.unlink(missing_ok=True)
        current_canvas = target

    canvas.unlink(missing_ok=True)
    return out_wav


def _compute_segment_relative_volumes(bgm_cfg: dict, segments: list[dict]) -> tuple[list[float], float]:
    """Compute relative per-segment volumes in [0, 1] and unified master BGM volume without double-attenuation."""
    base_vol = float(bgm_cfg.get("volume", 0.24))
    explicit_vols = [float(s["volume"]) for s in segments if s.get("volume") is not None]
    # Values > 0.55 indicate multipliers relative to bgm.volume; smaller values are target BGM levels.
    relative_mode = any(v > 0.55 for v in explicit_vols)

    eff_vols: list[float] = []
    for seg in segments:
        if seg.get("volume") is None:
            eff_vols.append(base_vol)
        elif relative_mode:
            eff_vols.append(max(0.0, base_vol * float(seg["volume"])))
        else:
            eff_vols.append(max(0.0, float(seg["volume"])))

    max_eff = max(eff_vols) if eff_vols else base_vol
    if max_eff <= 1e-6:
        return [0.0 for _ in eff_vols], 0.0
    rel_vols = [v / max_eff for v in eff_vols]
    return rel_vols, max_eff


def _generate_multi_segment_bgm(
    bgm_cfg: dict,
    segments: list[dict],
    video_duration: float,
    bgm_dir: Path,
    bgm_out: Path,
    repo_root: Path,
) -> Path:
    """Render each scene segment (bgm_vault -> ACE-Step -> MusicGen) and stitch onto a 48kHz canvas."""
    seg_raw_dir = bgm_dir / "seg_raw"
    seg_ready_dir = bgm_dir / "seg_ready"
    seg_raw_dir.mkdir(parents=True, exist_ok=True)
    seg_ready_dir.mkdir(parents=True, exist_ok=True)

    rel_vols, master_bgm_vol = _compute_segment_relative_volumes(bgm_cfg, segments)
    # Prevent master_mix.py from double-attenuating while keeping bgm_raw normalized <= 1.0.
    bgm_cfg["volume"] = round(master_bgm_vol, 6)

    default_prompt = str(bgm_cfg.get("prompt", DEFAULT_BGM_PROMPT))
    ai_jobs: list[tuple[str, str, float, Path]] = []
    seg_specs: list[tuple[str, Path, Path, float, float, float, float, float]] = []

    for idx, seg in enumerate(segments):
        seg_id = str(seg.get("id") or f"bgm_seg_{idx:02d}")
        start_sec = max(0.0, float(seg["start"]))
        end_sec = float(seg["end"])
        seg_dur = max(0.5, end_sec - start_sec)
        fade_in = max(0.0, float(seg.get("fade_in_sec", 0.25)))
        fade_out = max(0.0, float(seg.get("fade_out_sec", 0.35)))
        rel_vol = rel_vols[idx]

        raw_wav = seg_raw_dir / f"{idx:02d}_{seg_id}_raw.wav"
        ready_wav = seg_ready_dir / f"{idx:02d}_{seg_id}_ready.wav"

        vault_asset = _resolve_bgm_vault_asset(repo_root, seg.get("vault_key"))
        if vault_asset is not None:
            print(f"[Stage 5] Segment {seg_id}: using bgm_vault/{vault_asset.name} ({seg_dur:.2f}s)")
            _fit_vault_audio_to_duration(vault_asset, raw_wav, seg_dur)
        else:
            prompt = str(seg.get("prompt") or default_prompt)
            ai_jobs.append((f"{idx:02d}_{seg_id}", prompt, seg_dur, raw_wav))

        seg_specs.append((seg_id, raw_wav, ready_wav, start_sec, seg_dur, fade_in, fade_out, rel_vol))

    _synthesize_bgm_jobs(ai_jobs, bgm_dir)

    placed: list[tuple[Path, int]] = []
    for seg_id, raw_wav, ready_wav, start_sec, seg_dur, fade_in, fade_out, rel_vol in seg_specs:
        _apply_fades_and_volume(
            raw_wav,
            ready_wav,
            seg_dur,
            fade_in_sec=fade_in,
            fade_out_sec=fade_out,
            volume=rel_vol,
        )
        start_ms = int(round(start_sec * 1000.0))
        placed.append((ready_wav, start_ms))
        print(
            f"[Stage 5] Prepared BGM segment {seg_id}: start={start_ms}ms, dur={seg_dur:.2f}s, "
            f"rel_vol={rel_vol:.3f}, master_vol={master_bgm_vol:.3f}"
        )

    _composite_segments_onto_canvas(placed, video_duration, bgm_out, bgm_dir)
    print(f"[Stage 5] Final multi-segment stitched BGM ready ({video_duration:.3f}s) -> {bgm_out}")
    return bgm_out


def generate_bgm_track(
    aligned_plan: dict,
    video_duration: float,
    work_dir: str | Path,
    *,
    repo_root: str | Path | None = None,
) -> Path:
    """Generate full-duration or multi-segment instrumental BGM and return stitched bgm_raw.wav path."""
    work = Path(work_dir).resolve()
    bgm_dir = work / "bgm_tmp"
    bgm_dir.mkdir(parents=True, exist_ok=True)
    bgm_out = work / "bgm_raw.wav"
    repo = _repo_root_from_module(repo_root)

    bgm_cfg = aligned_plan.get("bgm", {})
    segments = bgm_cfg.get("segments")
    if isinstance(segments, list) and len(segments) > 0:
        return _generate_multi_segment_bgm(
            bgm_cfg,
            segments,
            video_duration,
            bgm_dir,
            bgm_out,
            repo,
        )

    prompt = str(bgm_cfg.get("prompt", DEFAULT_BGM_PROMPT))
    fade_in = max(0.0, float(bgm_cfg.get("fade_in_sec", 0.4)))
    fade_out = max(0.0, float(bgm_cfg.get("fade_out_sec", 0.8)))

    raw_gen = bgm_dir / "bgm_gen.wav"
    vault_asset = _resolve_bgm_vault_asset(repo, bgm_cfg.get("vault_key"))
    if vault_asset is not None:
        print(f"[Stage 5] Single BGM: using bgm_vault/{vault_asset.name} ({video_duration:.2f}s)")
        _fit_vault_audio_to_duration(vault_asset, raw_gen, video_duration)
    else:
        _synthesize_bgm_jobs([("single_bgm", prompt, video_duration, raw_gen)], bgm_dir)

    _apply_fades_and_volume(
        raw_gen,
        bgm_out,
        video_duration,
        fade_in_sec=fade_in,
        fade_out_sec=fade_out,
        volume=1.0,
    )
    print(f"[Stage 5] Final raw BGM ready ({video_duration:.3f}s) -> {bgm_out}")
    return bgm_out
