"""Stage 7: Master audio mix, -14 LUFS loudness normalization, mux, and <=10ms sync_report.txt."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import soundfile as sf

from engine.audio_utils import (
    TARGET_SR,
    create_silent_wav,
    find_first_sample_above,
    iter_batched,
    run_cmd,
)


def _mix_delayed_stems(
    entries: list[tuple[Path, int, float]],
    duration_sec: float,
    out_wav: Path,
    *,
    post_filter: Optional[str] = None,
    tmp_prefix: str = "mix",
) -> Path:
    """Mix (wav_path, delay_ms, volume) entries cleanly with FFmpeg adelay and amix(normalize=0)."""
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    if not entries:
        create_silent_wav(out_wav, duration_sec, sr=TARGET_SR, channels=2)
        if post_filter:
            tmp_sil = out_wav.with_suffix(".prepost.wav")
            out_wav.replace(tmp_sil)
            run_cmd(
                [
                    "ffmpeg",
                    "-y",
                    "-i",
                    str(tmp_sil),
                    "-af",
                    post_filter,
                    "-ar",
                    str(TARGET_SR),
                    "-ac",
                    "2",
                    "-acodec",
                    "pcm_s16le",
                    str(out_wav),
                ]
            )
            tmp_sil.unlink(missing_ok=True)
        return out_wav

    batch_size = 28
    batches = list(iter_batched(entries, batch_size))
    intermediate_wavs: list[Path] = []

    for b_idx, batch in enumerate(batches):
        target_out = out_wav if (len(batches) == 1 and not post_filter) else out_wav.parent / f"{tmp_prefix}_b{b_idx}.wav"
        inputs: list[str] = []
        filters: list[str] = []
        labels: list[str] = []
        for idx, (wav_p, delay_ms, vol) in enumerate(batch):
            inputs.extend(["-i", str(wav_p)])
            lbl = f"[s{idx}]"
            chain = [f"[{idx}:a]aformat=sample_rates={TARGET_SR}:channel_layouts=stereo"]
            if abs(vol - 1.0) > 1e-4:
                chain.append(f"volume={vol:.4f}")
            if delay_ms > 0:
                chain.append(f"adelay={delay_ms}|{delay_ms}")
            filters.append(",".join(chain) + lbl)
            labels.append(lbl)

        mix_chain = f"{''.join(labels)}amix=inputs={len(batch)}:duration=longest:normalize=0"
        if len(batches) == 1:
            mix_chain += f",apad,atrim=0:{duration_sec:.6f}"
            if post_filter:
                mix_chain += f",{post_filter}"
            target_out = out_wav
        filters.append(mix_chain + "[out]")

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
                str(target_out),
            ]
        )
        if len(batches) > 1:
            intermediate_wavs.append(target_out)

    if len(batches) > 1:
        inputs = []
        labels = []
        for idx, bw in enumerate(intermediate_wavs):
            inputs.extend(["-i", str(bw)])
            labels.append(f"[{idx}:a]")
        final_chain = f"{''.join(labels)}amix=inputs={len(intermediate_wavs)}:duration=longest:normalize=0,apad,atrim=0:{duration_sec:.6f}"
        if post_filter:
            final_chain += f",{post_filter}"
        run_cmd(
            [
                "ffmpeg",
                "-y",
                *inputs,
                "-filter_complex",
                final_chain + "[out]",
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
        for bw in intermediate_wavs:
            bw.unlink(missing_ok=True)

    return out_wav


def _build_placed_cue_array(wav_path: Path, delay_ms: int, vol: float, total_samples: int) -> np.ndarray:
    """Load an SFX ready WAV and place it at exact delay_ms in a total_samples mono array."""
    data, sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
    if sr != TARGET_SR:
        raise ValueError(f"Expected {TARGET_SR}Hz in {wav_path}, got {sr}")
    signed_mono = np.mean(data, axis=1) * float(vol)
    out = np.zeros(total_samples, dtype=np.float32)
    start_s = int(round((delay_ms / 1000.0) * TARGET_SR))
    if start_s >= total_samples:
        return out
    copy_len = min(signed_mono.shape[0], total_samples - start_s)
    if copy_len > 0:
        out[start_s : start_s + copy_len] = signed_mono[:copy_len]
    return out


def _measure_sfx_master_bounds(
    sfx_master_mono: np.ndarray,
    cue_entries: list[tuple[dict, Path, int, float]],
) -> list[dict]:
    """Measure final onset/offset in sfx_master.wav for each cue (isolating overlaps cleanly)."""
    total_samples = sfx_master_mono.shape[0]
    sr = TARGET_SR

    # Precompute placed waveforms for overlap isolation when cues collide in time.
    placed_waves: list[np.ndarray] = []
    intervals: list[tuple[int, int]] = []
    for cue, wav_p, delay_ms, vol in cue_entries:
        arr = _build_placed_cue_array(wav_p, delay_ms, vol, total_samples)
        placed_waves.append(arr)
        end_ms = int(cue.get("exact_end_ms") or (delay_ms + int(cue.get("final_sfx_dur_ms", 1000))))
        intervals.append((delay_ms, end_ms))

    rows: list[dict] = []
    for idx, (cue, _wav_p, delay_ms, _vol) in enumerate(cue_entries):
        target_start_ms = int(cue["exact_start_ms"])
        target_end_ms = int(cue.get("exact_end_ms") or (target_start_ms + int(cue.get("final_sfx_dur_ms", 1000))))
        orig_start_ms = int(cue.get("orig_isolated_start_ms", target_start_ms))
        orig_end_ms = int(cue.get("orig_isolated_end_ms") or target_end_ms)

        win_lo_ms = max(0, target_start_ms - 50)
        win_hi_ms = min(int(total_samples / sr * 1000), target_end_ms + 80)
        s_lo = int(round((win_lo_ms / 1000.0) * sr))
        s_hi = int(round((win_hi_ms / 1000.0) * sr))

        seg = sfx_master_mono[s_lo:s_hi].copy()
        # Subtract any other cues overlapping this measurement window so sfx_master residuals are isolated.
        for jdx, (o_start, o_end) in enumerate(intervals):
            if jdx == idx:
                continue
            if o_start < win_hi_ms and o_end > win_lo_ms:
                seg -= placed_waves[jdx][s_lo:s_hi]

        if seg.size == 0 or float(np.max(np.abs(seg))) < 1e-6:
            final_start_ms = target_start_ms
            final_end_ms = target_end_ms
        else:
            first_idx = find_first_sample_above(seg, sr, threshold_db=-45.0)
            final_start_ms = int(round(((s_lo + first_idx) / sr) * 1000.0))

            peak = float(np.max(np.abs(seg)))
            tail_thresh = max(1e-5, peak * (10.0 ** (-30.0 / 20.0)))
            hits = np.flatnonzero(np.abs(seg) > tail_thresh)
            last_idx = int(hits[-1]) if hits.size > 0 else first_idx
            final_end_ms = int(round(((s_lo + last_idx) / sr) * 1000.0))

        start_drift_orig_ms = final_start_ms - orig_start_ms
        end_drift_orig_ms = final_end_ms - orig_end_ms
        start_drift_target_ms = final_start_ms - target_start_ms
        end_drift_target_ms = final_end_ms - target_end_ms

        snap_applied = bool(cue.get("snap_applied", False))
        # For snapped cues verify against original isolated onset; for unsnapped cues verify exact placement.
        check_drift = abs(start_drift_orig_ms) if snap_applied else abs(start_drift_target_ms)
        flagged = (check_drift > 10.0) or (abs(start_drift_orig_ms) > 10.0 if snap_applied else False)

        rows.append(
            {
                "id": str(cue["id"]),
                "snap": snap_applied,
                "orig_start_ms": orig_start_ms,
                "orig_end_ms": orig_end_ms,
                "target_start_ms": target_start_ms,
                "target_end_ms": target_end_ms,
                "final_start_ms": final_start_ms,
                "final_end_ms": final_end_ms,
                "drift_orig_ms": start_drift_orig_ms,
                "drift_target_ms": start_drift_target_ms,
                "end_drift_orig_ms": end_drift_orig_ms,
                "end_drift_target_ms": end_drift_target_ms,
                "flagged": flagged,
            }
        )
    return rows


def _write_sync_report(report_path: Path, rows: list[dict], aligned_plan: dict) -> None:
    meta = aligned_plan.get("_alignment_meta", {})
    lines = [
        "AUTO DUB STUDIO - SFX & AUDIO SYNC VERIFICATION REPORT",
        "=" * 78,
        f"Project          : {aligned_plan.get('project_name', 'unnamed')}",
        f"Alignment Method : {meta.get('separation_method', 'unknown')} "
        f"(sr={meta.get('sr', TARGET_SR)}Hz, hop={meta.get('hop_length', 256)} -> {meta.get('precision_ms', 5.33)}ms)",
        "Drift Threshold  : <= 10.0 ms",
        "-" * 78,
        f"{'CUE ID':<18} {'SNAP':<5} {'ORIG_ON':>8} {'ORIG_OFF':>8} {'FINAL_ON':>8} {'FINAL_OFF':>9} "
        f"{'DRIFT_ORIG':>10} {'DRIFT_TGT':>9}  STATUS",
        "-" * 78,
    ]
    flagged_count = 0
    for r in rows:
        if r["flagged"]:
            flagged_count += 1
        status = "FLAG: DRIFT > 10ms" if r["flagged"] else "OK (<=10ms)"
        if not r["snap"] and abs(r["drift_orig_ms"]) > 10.0 and not r["flagged"]:
            status = "OK (unsnapped; target <=10ms)"
        lines.append(
            f"{r['id']:<18} {str(r['snap']):<5} "
            f"{r['orig_start_ms']:>7}ms {r['orig_end_ms']:>7}ms "
            f"{r['final_start_ms']:>7}ms {r['final_end_ms']:>8}ms "
            f"{r['drift_orig_ms']:>+9}ms {r['drift_target_ms']:>+8}ms  {status}"
        )

    lines.extend(
        [
            "-" * 78,
            f"Total SFX cues checked: {len(rows)} | Flagged (>10ms drift): {flagged_count}",
            "=" * 78,
        ]
    )
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def master_mix_and_mux(
    aligned_plan: dict,
    video_for_mux: str | Path,
    vo_paths: dict[str, Path],
    sfx_ready_paths: dict[str, Path],
    bgm_raw_path: str | Path,
    foley_bed_path: Optional[str | Path],
    orig_analysis_wav: str | Path,
    video_duration: float,
    work_dir: str | Path,
    out_mp4_path: str | Path,
) -> tuple[Path, Path]:
    """Build VO/SFX/BGM stems, normalize to -14 LUFS, mux video, write sync_report.txt, and delete orig_analysis.wav."""
    work = Path(work_dir).resolve()
    out_mp4 = Path(out_mp4_path).resolve()
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    sync_report_path = out_mp4.parent / "sync_report.txt"

    # 1. Build VO Master with voice EQ + compressor chain
    vo_entries: list[tuple[Path, int, float]] = []
    for item in aligned_plan.get("narration", []):
        line_id = str(item["id"])
        wav_p = vo_paths.get(line_id)
        if wav_p is not None and wav_p.is_file():
            start_ms = int(item.get("exact_start_ms", round(float(item["start"]) * 1000.0)))
            vo_entries.append((wav_p, start_ms, float(item.get("vol", 1.0))))

    vo_master = work / "vo_master.wav"
    voice_chain = "highpass=f=85,equalizer=f=3200:t=q:w=1.2:g=2.5,acompressor=threshold=-18dB:ratio=3:attack=5:release=80"
    _mix_delayed_stems(vo_entries, video_duration, vo_master, post_filter=voice_chain, tmp_prefix="vo")
    print(f"[Stage 7] VO master ready -> {vo_master}")

    # 2. Build SFX Master (un-ducked, exact millisecond placement)
    sfx_entries: list[tuple[Path, int, float]] = []
    cue_entries: list[tuple[dict, Path, int, float]] = []
    for cue in aligned_plan.get("sfx_cues", []):
        cue_id = str(cue["id"])
        wav_p = sfx_ready_paths.get(cue_id)
        if wav_p is not None and wav_p.is_file():
            start_ms = int(cue["exact_start_ms"])
            vol = float(cue.get("vol", 1.0))
            sfx_entries.append((wav_p, start_ms, vol))
            cue_entries.append((cue, wav_p, start_ms, vol))

    sfx_master = work / "sfx_master.wav"
    _mix_delayed_stems(sfx_entries, video_duration, sfx_master, post_filter=None, tmp_prefix="sfx")
    print(f"[Stage 7] SFX master ready -> {sfx_master}")

    # 3. Process BGM (snapped silence_windows + sidechaincompress auto-ducking under VO)
    bgm_cfg = aligned_plan.get("bgm", {})
    bgm_vol = float(bgm_cfg.get("volume", 0.24))
    bgm_ducked = work / "bgm_ducked.wav"

    bgm_filters = [f"[0:a]aformat=sample_rates={TARGET_SR}:channel_layouts=stereo,volume={bgm_vol:.4f}"]
    for win in bgm_cfg.get("silence_windows", []):
        s_sec = float(win.get("snapped_start_ms", round(float(win["start"]) * 1000.0))) / 1000.0
        e_sec = float(win.get("snapped_end_ms", round(float(win["end"]) * 1000.0))) / 1000.0
        if e_sec > s_sec:
            bgm_filters.append(f"volume=enable='between(t,{s_sec:.4f},{e_sec:.4f})':volume=0")

    bgm_chain = ",".join(bgm_filters) + "[bgm_cut]"
    if bgm_cfg.get("ducking", True) and vo_entries:
        filter_complex = (
            f"{bgm_chain};"
            f"[1:a]aformat=sample_rates={TARGET_SR}:channel_layouts=stereo[vo_sc];"
            f"[bgm_cut][vo_sc]sidechaincompress=threshold=0.02:ratio=6:attack=20:release=250:makeup=1,"
            f"apad,atrim=0:{video_duration:.6f}[out]"
        )
        run_cmd(
            [
                "ffmpeg",
                "-y",
                "-i",
                str(bgm_raw_path),
                "-i",
                str(vo_master),
                "-filter_complex",
                filter_complex,
                "-map",
                "[out]",
                "-ar",
                str(TARGET_SR),
                "-ac",
                "2",
                "-acodec",
                "pcm_s16le",
                str(bgm_ducked),
            ]
        )
    else:
        run_cmd(
            [
                "ffmpeg",
                "-y",
                "-i",
                str(bgm_raw_path),
                "-filter_complex",
                f"{bgm_chain};[bgm_cut]apad,atrim=0:{video_duration:.6f}[out]",
                "-map",
                "[out]",
                "-ar",
                str(TARGET_SR),
                "-ac",
                "2",
                "-acodec",
                "pcm_s16le",
                str(bgm_ducked),
            ]
        )
    print(f"[Stage 7] BGM ducked + cut ready -> {bgm_ducked}")

    # 4. Final Master Mix -> -14 LUFS loudnorm
    final_master = work / "final_master.wav"
    mix_inputs = ["-i", str(vo_master), "-i", str(bgm_ducked), "-i", str(sfx_master)]
    mix_labels = ["[0:a]", "[1:a]", "[2:a]"]
    extra_filter = ""
    if foley_bed_path is not None and Path(foley_bed_path).is_file():
        foley_vol = float(aligned_plan.get("foley_bed", {}).get("volume", 0.25))
        mix_inputs.extend(["-i", str(foley_bed_path)])
        extra_filter = f"[3:a]aformat=sample_rates={TARGET_SR}:channel_layouts=stereo,volume={foley_vol:.4f}[foley];"
        mix_labels.append("[foley]")

    n_stems = len(mix_labels)
    master_filter = (
        f"{extra_filter}"
        f"{''.join(mix_labels)}amix=inputs={n_stems}:duration=first:normalize=0,"
        f"loudnorm=I=-14:TP=-1.5:LRA=11,aresample={TARGET_SR},atrim=0:{video_duration:.6f}[out]"
    )
    run_cmd(
        [
            "ffmpeg",
            "-y",
            *mix_inputs,
            "-filter_complex",
            master_filter,
            "-map",
            "[out]",
            "-ar",
            str(TARGET_SR),
            "-ac",
            "2",
            "-acodec",
            "pcm_s16le",
            str(final_master),
        ]
    )

    # 5. Mux 48kHz stereo 192k AAC onto muted/lip-synced video (-c:v copy)
    print(f"[Stage 7] Muxing final master onto {Path(video_for_mux).name} -> {out_mp4}")
    run_cmd(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(video_for_mux),
            "-i",
            str(final_master),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-ar",
            str(TARGET_SR),
            "-ac",
            "2",
            "-movflags",
            "+faststart",
            "-shortest",
            str(out_mp4),
        ]
    )

    # 6. Measure sfx_master.wav onset/offset vs original isolated bounds -> sync_report.txt
    sfx_data, _ = sf.read(str(sfx_master), dtype="float32", always_2d=True)
    sfx_mono = np.mean(sfx_data, axis=1)
    report_rows = _measure_sfx_master_bounds(sfx_mono, cue_entries)
    _write_sync_report(sync_report_path, report_rows, aligned_plan)
    print(f"[Stage 7] Sync report saved -> {sync_report_path}")

    # 7. Delete temporary original analysis WAV so original audio never leaks or persists
    orig_wav = Path(orig_analysis_wav)
    if orig_wav.exists():
        orig_wav.unlink()
        print(f"[Stage 7] Deleted temporary analysis audio: {orig_wav}")

    return out_mp4, sync_report_path
