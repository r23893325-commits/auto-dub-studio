"""Stage 2: Strict <= 10ms waveform auto-snap engine for SFX, BGM cuts, and voice onsets."""

from __future__ import annotations

import copy
import json
from math import gcd
from pathlib import Path
from typing import Optional

import librosa
import numpy as np
import soundfile as sf
from scipy.signal import butter, resample_poly, sosfiltfilt

from engine.audio_utils import TARGET_SR, cleanup_vram

HOP_LENGTH = 256  # 256 / 48000 = 5.33ms temporal resolution


def _to_mono(audio: np.ndarray) -> np.ndarray:
    if audio.ndim == 1:
        return audio.astype(np.float32)
    return np.mean(audio, axis=1).astype(np.float32)


def _resample_audio(audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    if orig_sr == target_sr:
        return audio
    g = gcd(orig_sr, target_sr)
    up = target_sr // g
    down = orig_sr // g
    axis = 0
    return resample_poly(audio, up, down, axis=axis).astype(np.float32)


def _butter_filter(y: np.ndarray, sr: int, cutoff: float | tuple[float, float], btype: str) -> np.ndarray:
    if y.size < 32:
        return y
    nyq = 0.5 * sr
    if isinstance(cutoff, tuple):
        wn = [max(1e-4, min(0.99, c / nyq)) for c in cutoff]
    else:
        wn = max(1e-4, min(0.99, cutoff / nyq))
    sos = butter(4, wn, btype=btype, output="sos")
    return sosfiltfilt(sos, y).astype(np.float32)


def _separate_stems(
    orig_wav_path: Path,
    audio_stereo: np.ndarray,
    sr: int,
    *,
    use_demucs: bool = True,
) -> dict[str, np.ndarray]:
    """Isolate vocal, SFX-transient, and BGM stems via Demucs htdemucs with HPSS/HPF fallback."""
    mono = _to_mono(audio_stereo)

    if use_demucs:
        model = None
        waveform = None
        sources = None
        try:
            import torch
            from demucs.apply import apply_model
            from demucs.pretrained import get_model

            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            print(f"[Stage 2] Running Demucs (htdemucs) stem separation on {device}...")
            model = get_model("htdemucs")
            model.to(device)
            model.eval()

            demucs_sr = int(model.samplerate)
            if audio_stereo.ndim == 1:
                stereo = np.stack([audio_stereo, audio_stereo], axis=1)
            elif audio_stereo.shape[1] == 1:
                stereo = np.repeat(audio_stereo, 2, axis=1)
            else:
                stereo = audio_stereo[:, :2]

            resampled = _resample_audio(stereo, sr, demucs_sr)
            waveform = torch.from_numpy(resampled.T.copy()).unsqueeze(0).to(device)

            with torch.no_grad():
                sources = apply_model(model, waveform, split=True, overlap=0.25, device=device)

            sources_np = sources[0].cpu().numpy()  # (n_sources, 2, samples)
            stem_map = {name: sources_np[i] for i, name in enumerate(model.sources)}

            def _stem_to_48k_mono(name: str) -> np.ndarray:
                arr = stem_map[name].T  # (samples, 2)
                arr_48k = _resample_audio(arr, demucs_sr, sr)
                return _to_mono(arr_48k)[: mono.shape[0]]

            vocals = _stem_to_48k_mono("vocals")
            drums = _stem_to_48k_mono("drums")
            bass = _stem_to_48k_mono("bass")
            other = _stem_to_48k_mono("other")

            non_vocal = drums + other
            _, non_vocal_perc = librosa.effects.hpss(non_vocal, margin=2.0)
            hp_transient = _butter_filter(non_vocal, sr, 180.0, "highpass")
            sfx_isolated = (0.55 * drums + 0.35 * non_vocal_perc + 0.35 * hp_transient + 0.25 * other).astype(
                np.float32
            )
            bgm_isolated = (drums + bass + other).astype(np.float32)

            print("[Stage 2] Demucs stem separation complete.")
            return {
                "full": mono,
                "vocal": vocals,
                "sfx": sfx_isolated,
                "bgm": bgm_isolated,
                "method": "demucs_htdemucs",
            }
        except Exception as exc:
            print(f"[Stage 2] Demucs unavailable or failed ({exc}); using HPSS + high-pass fallback.")
        finally:
            del model, waveform, sources
            cleanup_vram()

    y_harm, y_perc = librosa.effects.hpss(mono, margin=2.0)
    hp_flux = _butter_filter(mono, sr, 180.0, "highpass")
    vocal_bp = _butter_filter(mono, sr, (250.0, 3500.0), "bandpass")
    sfx_isolated = (0.65 * y_perc + 0.35 * hp_flux).astype(np.float32)
    return {
        "full": mono,
        "vocal": vocal_bp,
        "sfx": sfx_isolated,
        "bgm": y_harm.astype(np.float32),
        "method": "hpss_highpass_fallback",
    }


def _refine_sample_onset(
    signal: np.ndarray,
    sr: int,
    approx_sample: int,
    search_left_samples: int,
    search_right_samples: int,
    noise_floor_rms: float,
    peak_rms: float,
) -> int:
    """Refine onset to <= 2ms sample accuracy using a 2ms sliding RMS envelope."""
    lo = max(0, approx_sample - search_left_samples)
    hi = min(signal.shape[0], approx_sample + search_right_samples)
    seg = signal[lo:hi]
    if seg.size < 16:
        return max(0, min(signal.shape[0] - 1, approx_sample))

    win = max(24, int(0.002 * sr))  # 2ms window = 96 samples at 48kHz
    step = max(12, win // 4)  # 0.5ms step
    thresh = max(noise_floor_rms * 2.0, peak_rms * 0.10, 1e-4)

    for pos in range(0, max(1, seg.size - win + 1), step):
        rms_val = float(np.sqrt(np.mean(seg[pos : pos + win] ** 2)))
        if rms_val >= thresh:
            return lo + pos
    return max(0, min(signal.shape[0] - 1, approx_sample))


def _detect_transient_bounds_ms(
    signal: np.ndarray,
    sr: int,
    target_time_sec: float,
    search_window_sec: float,
    end_decay_threshold_db: float,
    max_cue_dur_sec: float,
) -> tuple[int, int, bool]:
    """Detect exact_start_ms and exact_end_ms around target_time_sec with ~5.3ms + 2ms precision."""
    total_dur = signal.shape[0] / sr
    t_min = max(0.0, target_time_sec - search_window_sec)
    t_max = min(total_dur, target_time_sec + search_window_sec)

    s_min = int(round(t_min * sr))
    s_max = int(round(t_max * sr))
    seg = signal[s_min:s_max]
    if seg.size < HOP_LENGTH * 2:
        fallback_start = int(round(target_time_sec * 1000))
        fallback_end = fallback_start + int(round(max(0.2, max_cue_dur_sec) * 1000))
        return fallback_start, fallback_end, False

    rms = librosa.feature.rms(y=seg, frame_length=512, hop_length=HOP_LENGTH)[0]
    if rms.size == 0 or float(np.max(rms)) < 1e-4:
        fallback_start = int(round(target_time_sec * 1000))
        fallback_end = fallback_start + int(round(max(0.2, max_cue_dur_sec) * 1000))
        return fallback_start, fallback_end, False

    onset_env = librosa.onset.onset_strength(y=seg, sr=sr, hop_length=HOP_LENGTH)
    n_frames = min(rms.size, onset_env.size)
    rms = rms[:n_frames]
    onset_env = onset_env[:n_frames]

    rms_max = float(np.max(rms))
    onset_max = float(np.max(onset_env))
    if rms_max <= 1e-6:
        fallback_start = int(round(target_time_sec * 1000))
        fallback_end = fallback_start + int(round(max(0.2, max_cue_dur_sec) * 1000))
        return fallback_start, fallback_end, False

    frame_times = t_min + (np.arange(n_frames) * HOP_LENGTH) / sr
    proximity = 1.0 - 0.15 * np.clip(np.abs(frame_times - target_time_sec) / max(search_window_sec, 1e-3), 0.0, 1.0)
    rms_norm = rms / (rms_max + 1e-9)
    onset_norm = onset_env / (onset_max + 1e-9) if onset_max > 1e-9 else rms_norm
    score = (0.65 * onset_norm + 0.35 * rms_norm) * proximity

    onset_peak_idx = int(np.argmax(score))
    # Locate the sustained local RMS peak near the detected onset spike.
    peak_search_hi = min(n_frames, onset_peak_idx + max(4, int(0.15 * sr / HOP_LENGTH)))
    local_rms_peak_idx = onset_peak_idx + int(np.argmax(rms[onset_peak_idx:peak_search_hi]))
    local_peak_rms = float(rms[local_rms_peak_idx])

    noise_floor = float(np.percentile(rms, 20))
    rise_thresh = max(noise_floor * 2.2, local_peak_rms * 0.12, 1e-4)

    start_frame = onset_peak_idx
    while start_frame > 0 and rms[start_frame - 1] >= rise_thresh:
        start_frame -= 1

    approx_sample = s_min + start_frame * HOP_LENGTH
    exact_start_sample = _refine_sample_onset(
        signal,
        sr,
        approx_sample,
        search_left_samples=HOP_LENGTH,
        search_right_samples=HOP_LENGTH * 2,
        noise_floor_rms=noise_floor,
        peak_rms=local_peak_rms,
    )
    exact_start_ms = int(round((exact_start_sample / sr) * 1000.0))

    # Detect decay below end_decay_threshold_db relative to peak forward from exact_start_sample.
    decay_db = -abs(float(end_decay_threshold_db))
    decay_amp = max(noise_floor * 1.25, local_peak_rms * (10.0 ** (decay_db / 20.0)))
    tail_search_sec = max(max_cue_dur_sec * 2.0, 2.5)
    s_tail_end = min(signal.shape[0], exact_start_sample + int(round(tail_search_sec * sr)))
    tail_seg = signal[exact_start_sample:s_tail_end]

    if tail_seg.size >= HOP_LENGTH:
        tail_rms = librosa.feature.rms(y=tail_seg, frame_length=512, hop_length=HOP_LENGTH)[0]
        peak_in_tail = int(np.argmax(tail_rms[: max(1, min(tail_rms.size, int(0.5 * sr / HOP_LENGTH)))]))
        hold_frames = 8  # ~42ms sustained quiet prevents false early split on multi-hit sounds
        end_frame = tail_rms.size - 1
        for f_idx in range(peak_in_tail + 1, tail_rms.size):
            window_end = min(tail_rms.size, f_idx + hold_frames)
            if np.all(tail_rms[f_idx:window_end] <= decay_amp):
                end_frame = f_idx
                break
        exact_end_sample = exact_start_sample + end_frame * HOP_LENGTH
    else:
        exact_end_sample = exact_start_sample + int(round(max(0.2, max_cue_dur_sec) * sr))

    exact_end_ms = max(exact_start_ms + 80, int(round((exact_end_sample / sr) * 1000.0)))
    return exact_start_ms, exact_end_ms, True


def _snap_silence_boundary_ms(
    bgm_signal: np.ndarray,
    sr: int,
    target_sec: float,
    search_window_sec: float,
    *,
    mode: str,
) -> int:
    """Snap BGM silence drop-in ('drop') or resume ('resume') to sharpest RMS transition."""
    total_dur = bgm_signal.shape[0] / sr
    t_min = max(0.0, target_sec - search_window_sec)
    t_max = min(total_dur, target_sec + search_window_sec)
    s_min = int(round(t_min * sr))
    s_max = int(round(t_max * sr))
    seg = bgm_signal[s_min:s_max]
    if seg.size < HOP_LENGTH * 8:
        return int(round(target_sec * 1000.0))

    rms = librosa.feature.rms(y=seg, frame_length=1024, hop_length=HOP_LENGTH)[0]
    if rms.size < 8 or float(np.max(rms)) < 1e-4:
        return int(round(target_sec * 1000.0))

    log_rms = np.log10(rms + 1e-5)
    look = 4  # ~21ms compare window
    best_idx = rms.size // 2
    best_score = -1e9
    for idx in range(look, rms.size - look):
        pre = float(np.mean(log_rms[idx - look : idx]))
        post = float(np.mean(log_rms[idx : idx + look]))
        score = (pre - post) if mode == "drop" else (post - pre)
        if score > best_score:
            best_score = score
            best_idx = idx

    if best_score < 0.08:  # No clear cut found; retain planned boundary
        return int(round(target_sec * 1000.0))
    snapped_sec = t_min + (best_idx * HOP_LENGTH) / sr
    return int(round(snapped_sec * 1000.0))


def align_plan_to_waveform(
    plan: dict,
    orig_analysis_wav: str | Path,
    work_dir: str | Path,
) -> tuple[dict, Path]:
    """Align snapped SFX cues, BGM silence windows, and voice onsets to orig_analysis.wav.

    Writes aligned_plan.json inside work_dir and returns (aligned_plan, aligned_plan_path).
    """
    aligned = copy.deepcopy(plan)
    work = Path(work_dir).resolve()
    work.mkdir(parents=True, exist_ok=True)
    aligned_path = work / "aligned_plan.json"

    orig_wav = Path(orig_analysis_wav)
    audio_data, sr = sf.read(str(orig_wav), dtype="float32", always_2d=True)
    if sr != TARGET_SR:
        audio_data = _resample_audio(audio_data, sr, TARGET_SR)
        sr = TARGET_SR

    use_demucs = bool(aligned.get("use_demucs", True))
    stems = _separate_stems(orig_wav, audio_data, sr, use_demucs=use_demucs)
    aligned["_alignment_meta"] = {
        "sr": sr,
        "hop_length": HOP_LENGTH,
        "precision_ms": round(HOP_LENGTH / sr * 1000.0, 2),
        "separation_method": stems["method"],
    }

    default_sfx_win = float(aligned.get("sfx_search_window_sec", 0.35))
    default_decay_db = float(aligned.get("end_decay_threshold_db", -24.0))
    default_bgm_win = float(aligned.get("bgm_search_window_sec", 0.40))
    default_voice_win = float(aligned.get("voice_search_window_sec", 0.35))

    # 1. Align SFX cues
    for cue in aligned.get("sfx_cues", []):
        planned_sec = float(cue["time"])
        planned_ms = int(round(planned_sec * 1000.0))
        search_win = float(cue.get("sfx_search_window_sec", default_sfx_win))
        decay_db = float(cue.get("end_decay_threshold_db", default_decay_db))
        planned_dur = float(cue["dur"]) if cue.get("dur") is not None else 1.2

        signal = stems["vocal"] if cue.get("type") == "vocal" else stems["sfx"]
        det_start_ms, det_end_ms, found = _detect_transient_bounds_ms(
            signal,
            sr,
            planned_sec,
            search_win,
            decay_db,
            planned_dur,
        )
        if not found and signal is not stems["full"]:
            det_start_ms, det_end_ms, found = _detect_transient_bounds_ms(
                stems["full"],
                sr,
                planned_sec,
                search_win,
                decay_db,
                planned_dur,
            )

        cue["planned_time_ms"] = planned_ms
        snap_enabled = bool(cue.get("snap", False))
        cue["snap_applied"] = snap_enabled

        if snap_enabled and found:
            cue["exact_start_ms"] = det_start_ms
            cue["exact_end_ms"] = max(det_start_ms + 80, det_end_ms)
            cue["time"] = round(det_start_ms / 1000.0, 4)
            cue["orig_isolated_start_ms"] = det_start_ms
            cue["orig_isolated_end_ms"] = cue["exact_end_ms"]
        else:
            cue["exact_start_ms"] = planned_ms
            if cue.get("dur") is not None:
                cue["exact_end_ms"] = planned_ms + int(round(float(cue["dur"]) * 1000.0))
            else:
                cue["exact_end_ms"] = None
            cue["orig_isolated_start_ms"] = det_start_ms if found else planned_ms
            cue["orig_isolated_end_ms"] = det_end_ms if found else cue["exact_end_ms"]

    # 2. Align BGM silence_windows
    bgm_cfg = aligned.get("bgm", {})
    for win in bgm_cfg.get("silence_windows", []):
        orig_s = float(win["start"])
        orig_e = float(win["end"])
        win["orig_start"] = orig_s
        win["orig_end"] = orig_e
        if bool(win.get("auto_snap", False)):
            bgm_win = float(win.get("search_window_sec", default_bgm_win))
            snapped_s_ms = _snap_silence_boundary_ms(stems["bgm"], sr, orig_s, bgm_win, mode="drop")
            snapped_e_ms = _snap_silence_boundary_ms(stems["bgm"], sr, orig_e, bgm_win, mode="resume")
            if snapped_e_ms <= snapped_s_ms + 50:
                snapped_s_ms = int(round(orig_s * 1000.0))
                snapped_e_ms = int(round(orig_e * 1000.0))
            win["snapped_start_ms"] = snapped_s_ms
            win["snapped_end_ms"] = snapped_e_ms
            win["start"] = round(snapped_s_ms / 1000.0, 4)
            win["end"] = round(snapped_e_ms / 1000.0, 4)
        else:
            win["snapped_start_ms"] = int(round(orig_s * 1000.0))
            win["snapped_end_ms"] = int(round(orig_e * 1000.0))

    # 3. Align narration voice onsets when auto_snap_voice == true
    for item in aligned.get("narration", []):
        orig_start = float(item["start"])
        planned_ms = int(round(orig_start * 1000.0))
        if bool(item.get("auto_snap_voice", False)):
            vo_win = float(item.get("voice_search_window_sec", default_voice_win))
            max_dur = float(item.get("max_dur", 2.0))
            det_start_ms, _, found = _detect_transient_bounds_ms(
                stems["vocal"],
                sr,
                orig_start,
                vo_win,
                default_decay_db,
                max_dur,
            )
            exact_ms = det_start_ms if found else planned_ms
            item["exact_start_ms"] = exact_ms
            item["start"] = round(exact_ms / 1000.0, 4)
            item["voice_snapped"] = found
        else:
            item["exact_start_ms"] = planned_ms
            item["voice_snapped"] = False

    aligned_path.write_text(json.dumps(aligned, indent=2), encoding="utf-8")
    print(f"[Stage 2] Saved aligned plan -> {aligned_path}")
    return aligned, aligned_path
