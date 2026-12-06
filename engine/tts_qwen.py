"""Stage 3: Qwen3-TTS narration and vocal SFX synthesis with T4-safe float16/sdpa."""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import soundfile as sf

from engine.audio_utils import (
    TARGET_SR,
    apply_atempo,
    cleanup_vram,
    hard_trim_leading_silence,
    resolve_vault_wav,
    run_cmd,
)

DEFAULT_TTS_MODEL = "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"


def _load_qwen_tts_model(model_id: str):
    """Load Qwen3-TTS strictly with T4-safe float16 + SDPA (never flash-attn or bfloat16)."""
    import torch
    from qwen_tts import Qwen3TTSModel

    print(f"[Stage 3] Loading {model_id} (device_map='cuda:0', dtype=float16, attn='sdpa')...")
    try:
        return Qwen3TTSModel.from_pretrained(
            model_id,
            device_map="cuda:0",
            dtype=torch.float16,
            attn_implementation="sdpa",
        )
    except TypeError:
        return Qwen3TTSModel.from_pretrained(
            model_id,
            device_map="cuda:0",
            torch_dtype=torch.float16,
            attn_implementation="sdpa",
        )


def _resolve_speaker(requested: str, supported: list[str] | None) -> str:
    if not supported:
        return requested
    if requested in supported:
        return requested
    lower_map = {s.lower(): s for s in supported}
    if requested.lower() in lower_map:
        return lower_map[requested.lower()]
    fallback = "Ryan" if "Ryan" in supported else supported[0]
    print(f"[Stage 3] Warning: speaker '{requested}' not in {supported}; using '{fallback}'.")
    return fallback


def _synthesize_to_wav(model, *, text: str, language: str, speaker: str, instruct: str, out_raw: Path) -> None:
    wavs, sr = model.generate_custom_voice(
        text=text,
        language=language,
        speaker=speaker,
        instruct=instruct or "",
    )
    wav = wavs[0]
    if hasattr(wav, "detach"):
        wav = wav.detach().cpu().float().numpy()
    else:
        wav = np.asarray(wav, dtype=np.float32)
    if wav.ndim > 1:
        wav = np.squeeze(wav)
    sf.write(str(out_raw), wav, int(sr), subtype="PCM_16")


def _apply_cartoon_pitch(in_path: Path, out_path: Path, pitch: float) -> None:
    """Shift vocal SFX pitch via FFmpeg asetrate while keeping 48kHz stereo PCM output."""
    if abs(pitch - 1.0) < 1e-4:
        shutil.copy2(in_path, out_path)
        return
    run_cmd(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(in_path),
            "-af",
            f"asetrate={TARGET_SR}*{pitch:.6f},aresample={TARGET_SR}",
            "-ar",
            str(TARGET_SR),
            "-ac",
            "2",
            "-acodec",
            "pcm_s16le",
            str(out_path),
        ]
    )


def generate_tts_tracks(
    aligned_plan: dict,
    work_dir: str | Path,
    repo_root: str | Path,
) -> tuple[dict[str, Path], dict[str, Path]]:
    """Generate all narration lines and non-vault vocal SFX cues via Qwen3-TTS.

    Returns (vo_paths_by_id, vocal_sfx_paths_by_id).
    """
    work = Path(work_dir).resolve()
    repo = Path(repo_root).resolve()
    vo_dir = work / "vo"
    sfx_vocal_dir = work / "sfx_vocal"
    raw_dir = work / "tts_raw"
    vo_dir.mkdir(parents=True, exist_ok=True)
    sfx_vocal_dir.mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)

    tts_cfg = aligned_plan.get("tts_engine", {})
    model_id = tts_cfg.get("model", DEFAULT_TTS_MODEL)
    language = tts_cfg.get("language", "English")

    narration_items = aligned_plan.get("narration", [])
    vocal_sfx_items = [
        cue
        for cue in aligned_plan.get("sfx_cues", [])
        if cue.get("type") == "vocal" and resolve_vault_wav(repo, cue.get("vault_key")) is None
    ]

    vo_paths: dict[str, Path] = {}
    vocal_sfx_paths: dict[str, Path] = {}

    if not narration_items and not vocal_sfx_items:
        print("[Stage 3] No narration or non-vault vocal SFX items to synthesize.")
        return vo_paths, vocal_sfx_paths

    model = None
    try:
        model = _load_qwen_tts_model(model_id)
        try:
            supported_speakers = list(model.get_supported_speakers())
        except Exception:
            supported_speakers = None

        # 1. Narration lines
        for item in narration_items:
            line_id = str(item["id"])
            speaker = _resolve_speaker(str(item.get("speaker", "Ryan")), supported_speakers)
            instruct = str(item.get("instruct", ""))
            text = str(item["text"])
            line_lang = str(item.get("language", language))

            raw_wav = raw_dir / f"{line_id}_raw.wav"
            trimmed_wav = raw_dir / f"{line_id}_trimmed.wav"
            final_wav = vo_dir / f"{line_id}.wav"

            _synthesize_to_wav(
                model,
                text=text,
                language=line_lang,
                speaker=speaker,
                instruct=instruct,
                out_raw=raw_wav,
            )
            _, dur_sec = hard_trim_leading_silence(
                raw_wav,
                trimmed_wav,
                threshold_db=-45.0,
                target_sr=TARGET_SR,
                channels=2,
            )

            max_dur = float(item.get("max_dur", 0.0) or 0.0)
            if max_dur > 0.0 and dur_sec > max_dur:
                factor = min(dur_sec / max_dur, 1.24)
                stretched_wav = raw_dir / f"{line_id}_tempo.wav"
                apply_atempo(trimmed_wav, stretched_wav, factor, target_sr=TARGET_SR, channels=2)
                _, final_dur = hard_trim_leading_silence(
                    stretched_wav,
                    final_wav,
                    threshold_db=-45.0,
                    target_sr=TARGET_SR,
                    channels=2,
                )
                print(
                    f"[Stage 3] VO {line_id}: {dur_sec:.2f}s -> {final_dur:.2f}s "
                    f"(max_dur={max_dur:.2f}s, atempo={factor:.2f}x)"
                )
            else:
                shutil.copy2(trimmed_wav, final_wav)
                print(f"[Stage 3] VO {line_id}: {dur_sec:.2f}s (fits max_dur={max_dur:.2f}s)")

            vo_paths[line_id] = final_wav

        # 2. Vocal SFX cues (only when no sfx_vault/<vault_key>.wav override exists)
        for cue in vocal_sfx_items:
            cue_id = str(cue["id"])
            speaker = _resolve_speaker(str(cue.get("speaker", "Ryan")), supported_speakers)
            instruct = str(cue.get("instruct", ""))
            text = str(cue.get("text", cue.get("prompt", "Hmm!")))
            cue_lang = str(cue.get("language", language))
            pitch = float(cue.get("pitch", 1.0))

            raw_wav = raw_dir / f"sfx_{cue_id}_raw.wav"
            trimmed_wav = raw_dir / f"sfx_{cue_id}_trimmed.wav"
            pitched_wav = raw_dir / f"sfx_{cue_id}_pitched.wav"
            final_wav = sfx_vocal_dir / f"{cue_id}.wav"

            _synthesize_to_wav(
                model,
                text=text,
                language=cue_lang,
                speaker=speaker,
                instruct=instruct,
                out_raw=raw_wav,
            )
            hard_trim_leading_silence(
                raw_wav,
                trimmed_wav,
                threshold_db=-45.0,
                target_sr=TARGET_SR,
                channels=2,
            )
            _apply_cartoon_pitch(trimmed_wav, pitched_wav, pitch)
            _, final_dur = hard_trim_leading_silence(
                pitched_wav,
                final_wav,
                threshold_db=-45.0,
                target_sr=TARGET_SR,
                channels=2,
            )
            print(f"[Stage 3] Vocal SFX {cue_id}: pitch={pitch:.2f}x, dur={final_dur:.2f}s")
            vocal_sfx_paths[cue_id] = final_wav
    finally:
        del model
        cleanup_vram()

    return vo_paths, vocal_sfx_paths
