"""Stage 5: Full-duration instrumental BGM generator (ACE-Step 1.5 + MusicGen fallback)."""

from __future__ import annotations

import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

from engine.audio_utils import TARGET_SR, cleanup_vram, ensure_wav_48k, run_cmd

ACESTEP_REPO = "https://github.com/ACE-Step/ACE-Step-1.5.git"
MUSICGEN_MODEL = "facebook/musicgen-medium"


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


def _generate_acestep_subprocess(prompt: str, duration_sec: float, out_wav: Path) -> bool:
    """Attempt full-duration instrumental BGM via ACE-Step 1.5 in an isolated subprocess."""
    tp_dir = _third_party_cache_dir()
    tp_dir.mkdir(parents=True, exist_ok=True)
    repo_dir = tp_dir / "ACE-Step-1.5"
    venv_dir = tp_dir / "venv_acestep"
    save_dir = out_wav.parent / "acestep_out"
    save_dir.mkdir(parents=True, exist_ok=True)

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

        runner_script = out_wav.parent / "_run_acestep_job.py"
        runner_script.write_text(
            f"""import sys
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
params = GenerationParams(
    caption={prompt!r},
    lyrics="[Instrumental]",
    instrumental=True,
    duration={float(duration_sec):.3f},
)
config = GenerationConfig(
    batch_size=1,
    audio_format="wav",
)
result = generate_music(dit, llm, params, config, save_dir={str(save_dir)!r})
if not result.success or not result.audios:
    raise RuntimeError(f"ACE-Step failed: {{getattr(result, 'error', 'no audios')}}")
print("ACESTEP_OUTPUT=" + str(result.audios[0]["path"]))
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

        gen_path = None
        for line in proc.stdout.splitlines():
            if line.startswith("ACESTEP_OUTPUT="):
                gen_path = Path(line.split("=", 1)[1].strip())
                break
        if gen_path is None or not gen_path.is_file():
            candidates = sorted(save_dir.glob("*.*"), key=lambda p: p.stat().st_mtime)
            gen_path = candidates[-1] if candidates else None

        if gen_path is None or not gen_path.is_file():
            raise RuntimeError("ACE-Step produced no output file.")

        ensure_wav_48k(gen_path, out_wav, channels=2)
        if not _is_non_silent(out_wav):
            raise RuntimeError("ACE-Step output was silent or non-finite.")

        print(f"[Stage 5] ACE-Step 1.5 BGM generated -> {out_wav}")
        return True
    except Exception as exc:
        print(f"[Stage 5] ACE-Step 1.5 unavailable or failed ({exc}); falling back to MusicGen-Medium.")
        return False


def _generate_musicgen_crossfaded(prompt: str, duration_sec: float, out_wav: Path, tmp_dir: Path) -> bool:
    """Fallback: facebook/musicgen-medium (float16) 30s segments crossfaded via FFmpeg acrossfade."""
    model = None
    processor = None
    try:
        import torch
        from transformers import AutoProcessor, MusicgenForConditionalGeneration

        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if device == "cuda" else torch.float32
        print(f"[Stage 5] Loading {MUSICGEN_MODEL} ({dtype} on {device})...")
        processor = AutoProcessor.from_pretrained(MUSICGEN_MODEL)
        model = MusicgenForConditionalGeneration.from_pretrained(MUSICGEN_MODEL, torch_dtype=dtype).to(device)
        sr = int(model.config.audio_encoder.sampling_rate)

        seg_sec = 30.0
        crossfade_sec = 2.0
        step_sec = seg_sec - crossfade_sec
        n_chunks = 1 if duration_sec <= seg_sec else int(math.ceil((duration_sec - seg_sec) / step_sec)) + 1
        max_new_tokens = 1500  # ~30s at MusicGen 50Hz frame rate

        chunk_paths: list[Path] = []
        for idx in range(n_chunks):
            torch.manual_seed(42 + idx)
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
                raise RuntimeError(f"MusicGen segment {idx} silent or non-finite")

            raw_chunk = tmp_dir / f"mg_raw_{idx:02d}.wav"
            wav_chunk = tmp_dir / f"mg_48k_{idx:02d}.wav"
            sf.write(str(raw_chunk), audio_np, sr, subtype="PCM_16")
            ensure_wav_48k(raw_chunk, wav_chunk, channels=2)
            chunk_paths.append(wav_chunk)

        if len(chunk_paths) == 1:
            run_cmd(
                [
                    "ffmpeg",
                    "-y",
                    "-i",
                    str(chunk_paths[0]),
                    "-t",
                    f"{duration_sec:.6f}",
                    "-ar",
                    str(TARGET_SR),
                    "-ac",
                    "2",
                    "-acodec",
                    "pcm_s16le",
                    str(out_wav),
                ]
            )
        else:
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

        print(f"[Stage 5] MusicGen-Medium BGM ({len(chunk_paths)} crossfaded segments) -> {out_wav}")
        return True
    except Exception as exc:
        print(f"[Stage 5] MusicGen-Medium failed ({exc}); using procedural comedy bed fallback.")
        return False
    finally:
        del model, processor
        cleanup_vram()


def _procedural_bgm_fallback(duration_sec: float, out_wav: Path) -> None:
    """Last-resort clean instrumental pizzicato/marimba loop when GPU weights are unavailable."""
    sr = TARGET_SR
    n = int(round(max(1.0, duration_sec) * sr))
    t = np.linspace(0.0, n / sr, n, endpoint=False, dtype=np.float64)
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
    sf.write(str(out_wav), stereo, sr, subtype="PCM_16")


def generate_bgm_track(aligned_plan: dict, video_duration: float, work_dir: str | Path) -> Path:
    """Generate full-duration instrumental BGM with fade-in/fade-out and return bgm_raw.wav."""
    work = Path(work_dir).resolve()
    bgm_dir = work / "bgm_tmp"
    bgm_dir.mkdir(parents=True, exist_ok=True)

    bgm_cfg = aligned_plan.get("bgm", {})
    prompt = str(
        bgm_cfg.get(
            "prompt",
            "Upbeat playful instrumental background music, clean studio mix, strictly instrumental, no vocals",
        )
    )
    fade_in = max(0.0, float(bgm_cfg.get("fade_in_sec", 0.4)))
    fade_out = max(0.0, float(bgm_cfg.get("fade_out_sec", 0.8)))

    raw_gen = bgm_dir / "bgm_gen.wav"
    bgm_out = work / "bgm_raw.wav"

    ok = _generate_acestep_subprocess(prompt, video_duration, raw_gen)
    if not ok:
        ok = _generate_musicgen_crossfaded(prompt, video_duration, raw_gen, bgm_dir)
    if not ok:
        _procedural_bgm_fallback(video_duration, raw_gen)

    filters = [f"apad,atrim=0:{video_duration:.6f}"]
    if fade_in > 0.0:
        filters.append(f"afade=t=in:st=0:d={min(fade_in, video_duration * 0.4):.4f}")
    if fade_out > 0.0 and video_duration > fade_out:
        st = max(0.0, video_duration - fade_out)
        filters.append(f"afade=t=out:st={st:.4f}:d={fade_out:.4f}")

    run_cmd(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(raw_gen),
            "-af",
            ",".join(filters),
            "-ar",
            str(TARGET_SR),
            "-ac",
            "2",
            "-acodec",
            "pcm_s16le",
            str(bgm_out),
        ]
    )
    print(f"[Stage 5] Final raw BGM ready ({video_duration:.3f}s) -> {bgm_out}")
    return bgm_out
