from __future__ import annotations

import math
import subprocess
import wave
from dataclasses import dataclass
from pathlib import Path
from shutil import which

import numpy as np

from .chart import BEATS_PER_MEASURE

ANALYSIS_SAMPLE_RATE = 22050
MAX_AUDIO_SECONDS = 180.0
MAX_AUDIO_BEATS = 720
MIN_MODEL_BPM = 120.0
MAX_MODEL_BPM = 240.0
_N_FFT = 1024
_HOP = 256


class AudioAnalysisError(RuntimeError):
    """Raised when an input audio clip cannot be decoded or analyzed."""


@dataclass(frozen=True)
class AudioAnalysis:
    duration: float
    bpm: float
    bpm_detected: bool
    offset: float
    beats: int
    bar_pressures: tuple[str, ...]
    style: str
    subdivision: str
    truncated: bool = False


def decode_mono_pcm(
    audio_path: Path,
    *,
    sample_rate: int = ANALYSIS_SAMPLE_RATE,
    max_seconds: float = MAX_AUDIO_SECONDS,
    encoder: str | None = None,
) -> tuple[np.ndarray, bool]:
    """Decode any FFmpeg-supported audio file to mono float32 PCM."""
    ffmpeg = encoder if encoder is not None else which("ffmpeg")
    max_samples = max(1, round(max_seconds * sample_rate))
    probe_seconds = max_seconds + 0.25

    if ffmpeg is not None:
        command = [
            ffmpeg,
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-protocol_whitelist",
            "file",
            "-i",
            str(audio_path),
            "-vn",
            "-ac",
            "1",
            "-ar",
            str(sample_rate),
            "-f",
            "f32le",
            "-t",
            f"{probe_seconds:.3f}",
            "pipe:1",
        ]
        try:
            result = subprocess.run(
                command,
                capture_output=True,
                check=True,
                timeout=30,
            )
        except subprocess.TimeoutExpired as exc:
            raise AudioAnalysisError("音频解码超时，请换一段较短的音频重试。") from exc
        except subprocess.CalledProcessError as exc:
            raise AudioAnalysisError(
                "无法解码该音频文件，请确认它是有效的语音或音频。"
            ) from exc
        raw = result.stdout
        usable = len(raw) - (len(raw) % 4)
        pcm = np.frombuffer(raw[:usable], dtype="<f4").copy()
        truncated = len(pcm) > max_samples
        if truncated:
            pcm = pcm[:max_samples]
        return pcm, truncated

    # Fallback for standard uncompressed WAV when FFmpeg is absent (e.g. unit tests).
    if audio_path.suffix.lower() != ".wav":
        raise AudioAnalysisError("服务器找不到 FFmpeg，无法解析该音频格式。")
    try:
        with wave.open(str(audio_path), "rb") as recording:
            channels = recording.getnchannels()
            width = recording.getsampwidth()
            rate = recording.getframerate()
            total_frames = recording.getnframes()
            if channels < 1 or width != 2 or rate <= 0:
                raise AudioAnalysisError("无法读取 WAV 音频参数。")
            max_src_frames = round(probe_seconds * rate)
            raw = recording.readframes(min(total_frames, max_src_frames))
    except (OSError, wave.Error, EOFError) as exc:
        raise AudioAnalysisError("无法读取该 WAV 音频文件。") from exc

    data = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if channels > 1:
        data = data.reshape(-1, channels).mean(axis=1)
    if rate != sample_rate and len(data) > 1:
        target_len = max(1, round(len(data) * sample_rate / rate))
        src_x = np.linspace(0.0, 1.0, len(data), endpoint=False)
        dst_x = np.linspace(0.0, 1.0, target_len, endpoint=False)
        data = np.interp(dst_x, src_x, data).astype(np.float32)
    truncated = len(data) > max_samples
    if truncated:
        data = data[:max_samples]
    return data, truncated


def _stft_features(
    pcm: np.ndarray, sample_rate: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute frame RMS, onset flux, spectral centroid, high-freq ratio, and frame times."""
    if len(pcm) < _N_FFT:
        padded = np.pad(pcm, (0, _N_FFT - len(pcm)))
    else:
        padded = pcm
    frame_count = 1 + (len(padded) - _N_FFT) // _HOP
    stride = padded.strides[0]
    frames = np.lib.stride_tricks.as_strided(
        padded, shape=(frame_count, _N_FFT), strides=(_HOP * stride, stride)
    )
    rms = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1))
    window = np.hanning(_N_FFT).astype(np.float32)
    spectrum = np.abs(np.fft.rfft(frames * window, axis=1))
    freqs = np.fft.rfftfreq(_N_FFT, 1.0 / sample_rate)

    log_mag = np.log1p(10.0 * spectrum)
    diff = np.zeros_like(log_mag)
    if frame_count > 1:
        diff[1:] = np.maximum(0.0, log_mag[1:] - log_mag[:-1])

    low_mask = (freqs >= 40.0) & (freqs < 250.0)
    mid_mask = (freqs >= 250.0) & (freqs <= 6000.0)
    high_mask = freqs >= 2000.0

    low_flux = (
        diff[:, low_mask].mean(axis=1) if low_mask.any() else np.zeros(frame_count)
    )
    mid_flux = (
        diff[:, mid_mask].mean(axis=1) if mid_mask.any() else np.zeros(frame_count)
    )
    raw_flux = 1.4 * low_flux + 1.0 * mid_flux

    # Adaptive local-mean subtraction emphasizes percussive/rhythmic onsets.
    fps = sample_rate / _HOP
    win = max(5, round(0.25 * fps) | 1)
    kernel = np.ones(win, dtype=np.float64) / win
    local_mean = np.convolve(raw_flux, kernel, mode="same")
    onset_env = np.maximum(0.0, raw_flux - 0.85 * local_mean)

    power = spectrum.astype(np.float64) ** 2
    total_power = power.sum(axis=1) + 1e-12
    centroid = (power * freqs).sum(axis=1) / total_power
    hf_ratio = (
        power[:, high_mask].sum(axis=1) / total_power
        if high_mask.any()
        else np.zeros(frame_count)
    )
    times = np.arange(frame_count, dtype=np.float64) * (_HOP / sample_rate)
    return rms, onset_env, centroid, hf_ratio, times


def _fold_bpm_to_model_range(bpm: float) -> float:
    while bpm < MIN_MODEL_BPM:
        bpm *= 2.0
    while bpm > MAX_MODEL_BPM:
        bpm /= 2.0
    return float(min(MAX_MODEL_BPM, max(MIN_MODEL_BPM, round(bpm))))


def _estimate_bpm(onset_env: np.ndarray, fps: float, fallback_bpm: float) -> float:
    if len(onset_env) < int(fps * 1.5) or float(onset_env.max(initial=0.0)) <= 1e-6:
        return _fold_bpm_to_model_range(fallback_bpm)

    centered = onset_env - onset_env.mean()
    n = 1 << (len(centered) * 2 - 1).bit_length()
    spec = np.fft.rfft(centered, n=n)
    acf = np.fft.irfft(spec * np.conj(spec), n=n)[: len(centered)]
    if acf[0] <= 1e-9:
        return _fold_bpm_to_model_range(fallback_bpm)
    acf = acf / acf[0]

    min_lag = max(1, math.floor(60.0 * fps / 245.0))
    max_lag = min(len(acf) - 1, math.ceil(60.0 * fps / 58.0))
    if min_lag >= max_lag:
        return _fold_bpm_to_model_range(fallback_bpm)

    best_score = -1e9
    best_lag = min_lag
    for lag in range(min_lag, max_lag + 1):
        cand_bpm = 60.0 * fps / lag
        score = float(acf[lag])
        if 2 * lag < len(acf):
            score += 0.45 * float(acf[2 * lag])
        if lag // 2 >= min_lag:
            score += 0.25 * float(acf[lag // 2])
        # Mild perceptual prior centered near 145 BPM to avoid extreme harmonics.
        prior = math.exp(-0.5 * ((math.log2(cand_bpm / 145.0)) / 0.55) ** 2)
        weighted = score * (0.7 + 0.3 * prior)
        if weighted > best_score:
            best_score = weighted
            best_lag = lag

    if best_score <= 0.04:
        return _fold_bpm_to_model_range(fallback_bpm)

    # Parabolic interpolation around best_lag for finer BPM estimate.
    refined_lag = float(best_lag)
    if min_lag < best_lag < max_lag:
        y0, y1, y2 = acf[best_lag - 1], acf[best_lag], acf[best_lag + 1]
        denom = y0 - 2.0 * y1 + y2
        if abs(denom) > 1e-9:
            delta = max(-0.5, min(0.5, 0.5 * (y0 - y2) / denom))
            refined_lag += delta
    return _fold_bpm_to_model_range(60.0 * fps / refined_lag)


def _estimate_offset_and_beats(
    duration: float,
    rms: np.ndarray,
    onset_env: np.ndarray,
    times: np.ndarray,
    bpm: float,
    max_beats: int,
) -> tuple[float, int, float, float]:
    peak_rms = float(rms.max(initial=0.0))
    beat_sec = 60.0 / bpm
    if peak_rms < 1e-5:
        beats = max(1, min(max_beats, math.ceil(duration * bpm / 60.0 - 0.15)))
        return 0.0, beats, 0.0, duration

    active_threshold = max(0.004, peak_rms * 0.06)
    active_indices = np.flatnonzero(rms >= active_threshold)
    if len(active_indices) == 0:
        active_start, active_end = 0.0, duration
    else:
        active_start = float(times[active_indices[0]])
        active_end = min(duration, float(times[active_indices[-1]]) + 0.25)

    # Smooth onset envelope slightly to tolerate +/- 1 frame jitter during grid scoring.
    smooth_onset = np.convolve(onset_env, np.array([0.25, 0.5, 0.25]), mode="same")
    fps = (
        1.0 / (times[1] - times[0]) if len(times) > 1 else (ANALYSIS_SAMPLE_RATE / _HOP)
    )

    best_phase = active_start % beat_sec
    if (
        active_end - active_start >= 0.5 * beat_sec
        and float(smooth_onset.max(initial=0.0)) > 0
    ):
        steps = 60
        best_score = -1.0
        for idx in range(steps):
            phase = beat_sec * idx / steps
            k_start = math.ceil((active_start - phase) / beat_sec)
            k_end = math.floor((active_end - phase) / beat_sec)
            if k_end < k_start:
                continue
            grid_t = phase + np.arange(k_start, k_end + 1) * beat_sec
            grid_idx = np.clip(
                np.rint(grid_t * fps).astype(int), 0, len(smooth_onset) - 1
            )
            score = float(smooth_onset[grid_idx].sum())
            half_t = grid_t + 0.5 * beat_sec
            half_t = half_t[half_t <= active_end]
            if len(half_t):
                half_idx = np.clip(
                    np.rint(half_t * fps).astype(int), 0, len(smooth_onset) - 1
                )
                score += 0.35 * float(smooth_onset[half_idx].sum())
            if score > best_score:
                best_score = score
                best_phase = phase

    # Anchor first beat near active_start while staying aligned to best_phase.
    earliest = max(0.0, active_start - 0.15 * beat_sec)
    k0 = math.ceil((earliest - best_phase) / beat_sec)
    t0 = max(0.0, best_phase + k0 * beat_sec)
    if t0 < 0.015:
        t0 = 0.0
    if t0 >= active_end:
        t0 = max(0.0, active_start)

    offset = -round(t0, 3)
    if offset == 0.0:
        offset = 0.0

    remaining = max(beat_sec * 0.5, active_end - t0)
    beats = max(1, min(max_beats, math.ceil(remaining * bpm / 60.0 - 0.15)))
    return offset, beats, t0, active_end


def _detect_subdivision(
    onset_env: np.ndarray,
    times: np.ndarray,
    t0: float,
    beats: int,
    bpm: float,
    difficulty_constant: float | None,
) -> str:
    beat_sec = 60.0 / bpm
    fps = (
        1.0 / (times[1] - times[0]) if len(times) > 1 else (ANALYSIS_SAMPLE_RATE / _HOP)
    )
    smooth = np.convolve(onset_env, np.array([0.2, 0.6, 0.2]), mode="same")
    if float(smooth.max(initial=0.0)) <= 1e-6:
        return "16"

    def grid_score(divisions_per_beat: int) -> float:
        # Compare off-beat grid points only (exclude beat downbeats shared by 12 and 16).
        offsets = [
            t0 + (beat + sub / divisions_per_beat) * beat_sec
            for beat in range(beats)
            for sub in range(1, divisions_per_beat)
        ]
        if not offsets:
            return 0.0
        arr = np.array(offsets, dtype=np.float64)
        arr = arr[arr <= times[-1]]
        if not len(arr):
            return 0.0
        indices = np.clip(np.rint(arr * fps).astype(int), 0, len(smooth) - 1)
        return float(smooth[indices].mean())

    score_12 = grid_score(3)
    score_16 = grid_score(4)
    if score_12 > score_16 * 1.18 and score_12 > float(smooth.mean()) * 1.1:
        if difficulty_constant is not None and difficulty_constant >= 9.0:
            return "24"
        return "12"
    if difficulty_constant is not None and difficulty_constant <= 3.5:
        return "8"
    return "16"


def _analyze_sections_and_style(
    rms: np.ndarray,
    onset_env: np.ndarray,
    centroid: np.ndarray,
    hf_ratio: np.ndarray,
    times: np.ndarray,
    t0: float,
    beats: int,
    bpm: float,
) -> tuple[tuple[str, ...], str]:
    measures = (beats + BEATS_PER_MEASURE - 1) // BEATS_PER_MEASURE
    beat_sec = 60.0 / bpm
    peak_rms = float(rms.max(initial=0.0))
    if peak_rms < 1e-5:
        return ("low",) * measures, "complex"

    fps = (
        1.0 / (times[1] - times[0]) if len(times) > 1 else (ANALYSIS_SAMPLE_RATE / _HOP)
    )
    onset_p75 = float(np.percentile(onset_env, 75))
    peak_threshold = max(onset_p75 * 1.15, float(onset_env.mean()) * 1.3, 1e-4)

    # Find local onset peaks across the whole track.
    is_peak = np.zeros(len(onset_env), dtype=bool)
    if len(onset_env) >= 3:
        is_peak[1:-1] = (
            (onset_env[1:-1] > onset_env[:-2])
            & (onset_env[1:-1] >= onset_env[2:])
            & (onset_env[1:-1] >= peak_threshold)
        )

    bar_rms = np.zeros(measures, dtype=np.float64)
    bar_flux = np.zeros(measures, dtype=np.float64)
    bar_peak_rate = np.zeros(measures, dtype=np.float64)
    bar_hf = np.zeros(measures, dtype=np.float64)
    silent = np.zeros(measures, dtype=bool)

    silence_floor = max(0.004, peak_rms * 0.05)
    for bar in range(measures):
        start_t = t0 + bar * BEATS_PER_MEASURE * beat_sec
        bar_beats = min(BEATS_PER_MEASURE, beats - bar * BEATS_PER_MEASURE)
        end_t = start_t + bar_beats * beat_sec
        lo = max(0, math.floor(start_t * fps))
        hi = min(len(rms), max(lo + 1, math.ceil(end_t * fps)))
        if lo >= len(rms):
            silent[bar] = True
            continue
        seg_rms = float(np.sqrt(np.mean(rms[lo:hi] ** 2)))
        bar_rms[bar] = seg_rms
        bar_flux[bar] = float(onset_env[lo:hi].mean())
        bar_hf[bar] = float(hf_ratio[lo:hi].mean())
        seg_duration = max(0.1, (hi - lo) / fps)
        bar_peak_rate[bar] = float(is_peak[lo:hi].sum()) / seg_duration
        if seg_rms < silence_floor:
            silent[bar] = True

    active_bars = ~silent
    if not active_bars.any():
        return ("low",) * measures, "complex"

    p90_rms = float(np.percentile(bar_rms[active_bars], 90))
    p90_flux = float(np.percentile(bar_flux[active_bars], 90))
    norm_rms = np.clip(bar_rms / max(p90_rms, 1e-6), 0.0, 1.3)
    norm_flux = np.clip(bar_flux / max(p90_flux, 1e-6), 0.0, 1.3)
    # Compare detected onset rate against eighth-note rate (2 onsets per beat).
    eighth_rate = max(2.0, bpm / 30.0)
    onset_factor = np.clip(bar_peak_rate / eighth_rate, 0.0, 1.4)

    activity = 0.45 * norm_rms + 0.30 * norm_flux + 0.25 * onset_factor
    activity[silent] = 0.0

    # Gently smooth across adjacent bars so sections feel musical rather than jittery.
    if measures >= 4:
        smoothed = np.convolve(activity, np.array([0.2, 0.6, 0.2]), mode="same")
        smoothed[0] = 0.75 * activity[0] + 0.25 * activity[1]
        smoothed[-1] = 0.25 * activity[-2] + 0.75 * activity[-1]
        smoothed[silent] = 0.0
    else:
        smoothed = activity

    # Global genre/intensity profile determines baseline energy level.
    active_frame_mask = rms >= silence_floor
    mean_hf = (
        float(hf_ratio[active_frame_mask].mean()) if active_frame_mask.any() else 0.0
    )
    mean_rate_per_beat = float(bar_peak_rate[active_bars].mean()) / max(1.0, bpm / 60.0)
    global_intensity = 0.55 * min(1.3, mean_rate_per_beat / 1.4) + 0.45 * min(
        1.3, mean_hf / 0.22
    )

    active_scores = smoothed[active_bars]
    dynamic_span = (
        float(np.percentile(active_scores, 85) - np.percentile(active_scores, 15))
        if len(active_scores) >= 2
        else 0.0
    )

    pressures: list[str] = []
    if measures >= 2 and dynamic_span >= 0.16:
        # Distinct musical sections: combine relative dynamics with global intensity bias.
        p33 = float(np.percentile(active_scores, 33))
        p68 = float(np.percentile(active_scores, 68))
        # Shift thresholds slightly by overall genre intensity (calm tracks stay lighter,
        # intense tracks push choruses to high).
        bias = (0.62 - global_intensity) * 0.14
        low_cut = max(0.18, p33 + bias)
        high_cut = max(low_cut + 0.12, p68 + bias)
        for bar in range(measures):
            if silent[bar] or smoothed[bar] < low_cut:
                pressures.append("low")
            elif smoothed[bar] >= high_cut and bar_rms[bar] >= p90_rms * 0.55:
                pressures.append("high")
            else:
                pressures.append("mid")
    else:
        # Uniform clip (e.g. steady voice note or constant loop): pick by genre intensity.
        if global_intensity < 0.42:
            level = "low"
        elif global_intensity >= 0.78:
            level = "high"
        else:
            level = "mid"
        pressures = ["low" if silent[bar] else level for bar in range(measures)]

    # Genre-driven style selection:
    # High spectral variety / melodic/vocal variation -> complex;
    # Steady driving low-end rhythm -> stamina.
    if active_frame_mask.any():
        active_centroid = centroid[active_frame_mask]
        centroid_cv = float(active_centroid.std()) / (
            float(active_centroid.mean()) + 1.0
        )
    else:
        centroid_cv = 0.5
    offbeat_ratio = _offbeat_ratio(is_peak, times, t0, bpm)
    style = (
        "stamina"
        if (centroid_cv < 0.34 and offbeat_ratio < 0.36 and mean_hf < 0.18)
        else "complex"
    )
    return tuple(pressures), style


def _offbeat_ratio(
    is_peak: np.ndarray, times: np.ndarray, t0: float, bpm: float
) -> float:
    peak_times = times[is_peak]
    peak_times = peak_times[peak_times >= t0]
    if len(peak_times) < 4:
        return 0.5
    beat_sec = 60.0 / bpm
    phases = ((peak_times - t0) / beat_sec) % 1.0
    # Distance from straight quarter/eighth grid (0.0 or 0.5).
    dist = np.minimum(np.minimum(phases, 1.0 - phases), np.abs(phases - 0.5))
    return float((dist > 0.14).mean())


def analyze_pcm(
    pcm: np.ndarray,
    sample_rate: int,
    *,
    bpm: float | None = None,
    default_bpm: float = 160.0,
    difficulty_constant: float | None = None,
    max_beats: int = MAX_AUDIO_BEATS,
    truncated: bool = False,
) -> AudioAnalysis:
    if sample_rate <= 0 or len(pcm) < max(1, int(sample_rate * 0.1)):
        raise AudioAnalysisError("音频过短或为空，无法生成谱面。")

    duration = len(pcm) / sample_rate
    rms, onset_env, centroid, hf_ratio, times = _stft_features(pcm, sample_rate)
    fps = sample_rate / _HOP

    if bpm is None:
        resolved_bpm = _estimate_bpm(onset_env, fps, default_bpm)
        bpm_detected = True
    else:
        resolved_bpm = float(bpm)
        bpm_detected = False

    offset, beats, t0, _ = _estimate_offset_and_beats(
        duration, rms, onset_env, times, resolved_bpm, max_beats
    )
    bar_pressures, style = _analyze_sections_and_style(
        rms, onset_env, centroid, hf_ratio, times, t0, beats, resolved_bpm
    )
    subdivision = _detect_subdivision(
        onset_env, times, t0, beats, resolved_bpm, difficulty_constant
    )
    return AudioAnalysis(
        duration=duration,
        bpm=resolved_bpm,
        bpm_detected=bpm_detected,
        offset=offset,
        beats=beats,
        bar_pressures=bar_pressures,
        style=style,
        subdivision=subdivision,
        truncated=truncated,
    )


def analyze_audio(
    audio_path: Path,
    *,
    bpm: float | None = None,
    default_bpm: float = 160.0,
    difficulty_constant: float | None = None,
    max_seconds: float = MAX_AUDIO_SECONDS,
    max_beats: int = MAX_AUDIO_BEATS,
    encoder: str | None = None,
) -> AudioAnalysis:
    pcm, truncated = decode_mono_pcm(
        audio_path,
        sample_rate=ANALYSIS_SAMPLE_RATE,
        max_seconds=max_seconds,
        encoder=encoder,
    )
    return analyze_pcm(
        pcm,
        ANALYSIS_SAMPLE_RATE,
        bpm=bpm,
        default_bpm=default_bpm,
        difficulty_constant=difficulty_constant,
        max_beats=max_beats,
        truncated=truncated,
    )
