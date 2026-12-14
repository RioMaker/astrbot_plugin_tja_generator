from __future__ import annotations

import itertools
import math
import subprocess
import wave
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from shutil import which

import numpy as np

from .chart import BEATS_PER_MEASURE
from .tempo import percussion_flux, track_bars

ANALYSIS_SAMPLE_RATE = 22050
MAX_AUDIO_SECONDS = 180.0
MAX_AUDIO_BEATS = 720
MIN_MODEL_BPM = 120.0
MAX_MODEL_BPM = 240.0
_N_FFT = 1024
_HOP = 256

RHYTHM_ROLES = ("sparse", "eighth", "triplet", "straight", "stream24", "mixed48")
ROLE_TO_SUBDIVISION = {
    "sparse": 4,
    "eighth": 8,
    "triplet": 12,
    "straight": 16,
    "stream24": 24,
    "mixed48": 48,
}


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
    bar_styles: tuple[str, ...]
    bar_subdivisions: tuple[int, ...]
    bar_rhythm_roles: tuple[str, ...]
    bar_bpms: tuple[float, ...]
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
            "-threads",
            "1",
            "-i",
            str(audio_path),
            "-map",
            "0:a:0",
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
    pcm: np.ndarray, sample_rate: int, *, percussion: bool = False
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
    if percussion and frame_count > 1:
        attacks = percussion_flux(spectrum, sample_rate)
        if attacks.max() > 0.05:
            # Keep some broadband evidence for tracks without a prominent kick.
            raw_flux = attacks + 0.1 * np.clip(
                raw_flux / max(0.05, float(np.percentile(raw_flux, 98))), 0, 2
            )

    # Adaptive local-mean subtraction emphasizes percussive/rhythmic onsets.
    fps = sample_rate / _HOP
    win = min(frame_count, max(5, round(0.25 * fps) | 1))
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
        if lag // 2 >= 2:
            score += 0.30 * float(acf[lag // 2])
        # Mild perceptual prior centered near 160 BPM to avoid 2/3 subharmonic traps.
        prior = math.exp(-0.5 * ((math.log2(cand_bpm / 160.0)) / 0.6) ** 2)
        weighted = score * (0.72 + 0.28 * prior)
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
    coarse = _fold_bpm_to_model_range(60.0 * fps / refined_lag)
    # A one-frame lag error accumulates across an entire track. Compare nearby
    # integer tempos at successive beat multiples using the same autocorrelation.
    candidates = np.arange(
        max(MIN_MODEL_BPM, coarse - 3), min(MAX_MODEL_BPM, coarse + 3) + 1
    )
    count = min(32, int(len(centered) * candidates[0] / (120 * fps)))
    if count < 8:
        return coarse
    lags = np.arange(1, count + 1) * (60 * fps / candidates[:, None])
    scores = np.interp(lags, np.arange(len(acf)), acf).mean(axis=1)
    return float(candidates[scores.argmax()]) if scores.max() > 0.04 else coarse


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
        # Flux in frame i compares i to i-1. The onset lies in the rising
        # part of its Hann window, later than the frame's start timestamp.
        delay = (_N_FFT + _HOP) / (2 * _HOP * float(fps))
        best_phase = (best_phase + delay) % beat_sec
        if best_phase > beat_sec - 0.015:
            best_phase = 0.0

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
    if len(active_indices):
        # The phase search includes a short tail. Do not turn that padding into
        # an extra empty beat (and potentially an extra section) at the end.
        last_active = float(times[active_indices[-1]]) + _N_FFT / (_HOP * fps)
        beats = min(beats, max(1, math.ceil((last_active - t0) / beat_sec)))
    return offset, beats, t0, active_end


def _sample_grid_energy(
    smooth_onset: np.ndarray,
    fps: float,
    start_t: float,
    bar_beats: int,
    beat_sec: float,
    sub_positions: tuple[float, ...],
) -> float:
    if not len(smooth_onset) or bar_beats <= 0:
        return 0.0
    points = [
        start_t + (beat + sub) * beat_sec
        for beat in range(bar_beats)
        for sub in sub_positions
    ]
    arr = np.array(points, dtype=np.float64)
    max_t = (len(smooth_onset) - 1) / fps
    arr = arr[(arr >= 0.0) & (arr <= max_t)]
    if not len(arr):
        return 0.0
    indices = np.clip(np.rint(arr * fps).astype(int), 0, len(smooth_onset) - 1)
    return float(smooth_onset[indices].mean())


def _offbeat_ratio_slice(peak_times: np.ndarray, t0: float, bpm: float) -> float:
    if len(peak_times) < 3:
        return 0.45
    beat_sec = 60.0 / bpm
    phases = ((peak_times - t0) / beat_sec) % 1.0
    dist = np.minimum(np.minimum(phases, 1.0 - phases), np.abs(phases - 0.5))
    return float((dist > 0.14).mean())


def _segment_bars(measures: int, features: np.ndarray) -> list[tuple[int, int]]:
    """Split bars into musical sections aligned to 2- or 4-bar phrases."""
    if measures <= 2:
        return [(0, measures)]
    if measures < 8:
        best_split = -1
        best_dist = 0.0
        for split in range(2, measures - 1):
            dist = float(
                np.linalg.norm(
                    features[:split].mean(axis=0) - features[split:].mean(axis=0)
                )
            )
            if dist > best_dist:
                best_dist = dist
                best_split = split
        if best_split != -1 and best_dist >= 0.7:
            return [(0, best_split), (best_split, measures)]
        return [(0, measures)]

    # Start from 4-bar musical phrases (merging a 1-2 bar tail into the last phrase).
    boundaries = list(range(0, measures, 4))
    if measures - boundaries[-1] <= 2 and len(boundaries) > 1:
        boundaries.pop()
    boundaries.append(measures)

    sections: list[tuple[int, int]] = []
    for start, end in itertools.pairwise(boundaries):
        length = end - start
        if length == 4:
            dist = float(
                np.linalg.norm(
                    features[start : start + 2].mean(axis=0)
                    - features[start + 2 : end].mean(axis=0)
                )
            )
            if dist >= 1.05:
                sections.append((start, start + 2))
                sections.append((start + 2, end))
                continue
        sections.append((start, end))
    return sections


def _choose_section_rhythm(
    *,
    pressure: str,
    silent: bool,
    const: float,
    onset_per_beat: float,
    q_score: float,
    e_score: float,
    t12_score: float,
    s16_score: float,
    s24_score: float,
    rapid_ratio: float,
    is_peak_section: bool,
) -> str:
    if silent:
        return "sparse"

    triplet_energy = 0.65 * t12_score + 0.35 * s24_score
    base_floor = max(q_score * 0.24, 1e-4)

    # Very sparse / quiet intro or outro: quarter-note spacing.
    if (
        pressure == "low"
        and onset_per_beat < 0.75
        and e_score < q_score * 0.45
        and s16_score < q_score * 0.35
        and triplet_energy < q_score * 0.35
        and const <= 6.5
    ):
        return "sparse"

    # Strong triplet / shuffle / 6-tuplet section.
    if triplet_energy > s16_score * 1.12 and triplet_energy > base_floor:
        if const >= 6.8 and (
            (
                pressure == "high"
                and (
                    s24_score >= t12_score * 0.48 or rapid_ratio >= 0.16 or const >= 7.8
                )
            )
            or s24_score >= t12_score * 0.85
        ):
            return "stream24"
        return "triplet"

    # Mixed duple + triplet section (16th + 12th/24th coexisting): unlock full 48th grid.
    if (
        s16_score > base_floor
        and triplet_energy > base_floor
        and 0.80 <= triplet_energy / max(s16_score, 1e-6) <= 1.25
        and pressure in ("mid", "high")
        and const >= 7.2
    ):
        return "mixed48"

    # Intense / climax section: allow 24th streams or 48th mixed bursts beyond 16th.
    if pressure == "high":
        if const < 4.5:
            return "eighth" if const < 3.5 else "straight"
        if const < 6.0:
            return "straight"
        if s24_score > s16_score * 0.90 or triplet_energy > s16_score * 0.95:
            return "stream24"
        if rapid_ratio >= 0.20:
            return "mixed48" if const >= 7.5 else "stream24"
        if is_peak_section and const >= 8.2:
            return "mixed48"
        if is_peak_section and const >= 7.0:
            return "stream24"
        return "straight"

    # Calm / gentle low-energy section:
    # Only lock to 8th grid at lower constants (< 6.0); for 6.0+ keep 16th grid
    # with low pressure so the model writes musical 16th triplets + rests instead of 8th ox loops.
    if pressure == "low":
        if const < 4.5:
            return "eighth"
        if const < 6.0 and s16_score < max(e_score, q_score) * 0.45:
            return "eighth"
        return "straight"

    # Mid-energy section with rapid rolls or high chart constant.
    if const <= 4.0:
        return "eighth"
    if rapid_ratio >= 0.32 and const >= 8.5:
        return "mixed48"
    return "straight"


def _analyze_sections_and_rhythms(
    rms: np.ndarray,
    onset_env: np.ndarray,
    centroid: np.ndarray,
    hf_ratio: np.ndarray,
    times: np.ndarray,
    t0: float,
    beats: int,
    bpm: float,
    difficulty_constant: float | None,
    bar_bpms: tuple[float, ...] | None = None,
) -> tuple[tuple[str, ...], tuple[str, ...], tuple[int, ...], tuple[str, ...]]:
    measures = (beats + BEATS_PER_MEASURE - 1) // BEATS_PER_MEASURE
    rates = np.asarray(bar_bpms or (bpm,) * measures)
    peak_rms = float(rms.max(initial=0.0))
    if peak_rms < 1e-5:
        return (
            ("low",) * measures,
            ("complex",) * measures,
            (8,) * measures,
            ("eighth",) * measures,
        )

    fps = (
        1.0 / (times[1] - times[0]) if len(times) > 1 else (ANALYSIS_SAMPLE_RATE / _HOP)
    )
    onset_p75 = float(np.percentile(onset_env, 75))
    peak_threshold = max(onset_p75 * 1.15, float(onset_env.mean()) * 1.3, 1e-4)

    is_peak = np.zeros(len(onset_env), dtype=bool)
    if len(onset_env) >= 3:
        is_peak[1:-1] = (
            (onset_env[1:-1] > onset_env[:-2])
            & (onset_env[1:-1] >= onset_env[2:])
            & (onset_env[1:-1] >= peak_threshold)
        )
    smooth_onset = np.convolve(onset_env, np.array([0.2, 0.6, 0.2]), mode="same")

    bar_rms = np.zeros(measures, dtype=np.float64)
    bar_flux = np.zeros(measures, dtype=np.float64)
    bar_peak_rate = np.zeros(measures, dtype=np.float64)
    bar_hf = np.zeros(measures, dtype=np.float64)
    bar_centroid_cv = np.zeros(measures, dtype=np.float64)
    bar_offbeat = np.zeros(measures, dtype=np.float64)
    bar_q = np.zeros(measures, dtype=np.float64)
    bar_e = np.zeros(measures, dtype=np.float64)
    bar_t12 = np.zeros(measures, dtype=np.float64)
    bar_s16 = np.zeros(measures, dtype=np.float64)
    bar_s24 = np.zeros(measures, dtype=np.float64)
    bar_rapid = np.zeros(measures, dtype=np.float64)
    silent = np.zeros(measures, dtype=bool)

    silence_floor = max(0.004, peak_rms * 0.05)
    end_t = t0
    for bar in range(measures):
        beat_sec = 60.0 / rates[bar]
        start_t = end_t if bar_bpms else t0 + bar * BEATS_PER_MEASURE * beat_sec
        bar_beats = min(BEATS_PER_MEASURE, beats - bar * BEATS_PER_MEASURE)
        end_t = start_t + bar_beats * beat_sec
        lo = max(0, math.floor(start_t * fps))
        hi = min(len(rms), max(lo + 1, math.ceil(end_t * fps)))
        if lo >= len(rms) or end_t <= 0:
            silent[bar] = True
            continue
        seg_rms = float(np.sqrt(np.mean(rms[lo:hi] ** 2)))
        bar_rms[bar] = seg_rms
        bar_flux[bar] = float(onset_env[lo:hi].mean())
        bar_hf[bar] = float(hf_ratio[lo:hi].mean())
        seg_duration = max(0.1, (hi - lo) / fps)
        seg_peaks = times[lo:hi][is_peak[lo:hi]]
        bar_peak_rate[bar] = len(seg_peaks) / seg_duration
        if len(seg_peaks) >= 2:
            gaps = np.diff(seg_peaks)
            # Faster than a straight 16th note (0.25 beat) indicates 24th/48th bursts.
            bar_rapid[bar] = float((gaps < 0.21 * beat_sec).mean())
        bar_offbeat[bar] = _offbeat_ratio_slice(
            seg_peaks, start_t if bar_bpms else t0, rates[bar]
        )
        seg_cent = centroid[lo:hi]
        bar_centroid_cv[bar] = (
            float(seg_cent.std()) / (float(seg_cent.mean()) + 1.0)
            if len(seg_cent) > 1
            else 0.4
        )
        bar_q[bar] = _sample_grid_energy(
            smooth_onset, fps, start_t, bar_beats, beat_sec, (0.0,)
        )
        bar_e[bar] = _sample_grid_energy(
            smooth_onset, fps, start_t, bar_beats, beat_sec, (0.5,)
        )
        bar_t12[bar] = _sample_grid_energy(
            smooth_onset, fps, start_t, bar_beats, beat_sec, (1.0 / 3.0, 2.0 / 3.0)
        )
        bar_s16[bar] = _sample_grid_energy(
            smooth_onset, fps, start_t, bar_beats, beat_sec, (0.25, 0.75)
        )
        bar_s24[bar] = _sample_grid_energy(
            smooth_onset, fps, start_t, bar_beats, beat_sec, (1.0 / 6.0, 5.0 / 6.0)
        )
        if seg_rms < silence_floor:
            silent[bar] = True

    active_bars = ~silent
    if not active_bars.any():
        return (
            ("low",) * measures,
            ("complex",) * measures,
            (8,) * measures,
            ("eighth",) * measures,
        )

    p90_rms = float(np.percentile(bar_rms[active_bars], 90))
    p90_flux = float(np.percentile(bar_flux[active_bars], 90))
    norm_rms = np.clip(bar_rms / max(p90_rms, 1e-6), 0.0, 1.3)
    norm_flux = np.clip(bar_flux / max(p90_flux, 1e-6), 0.0, 1.3)
    eighth_rate = np.maximum(2.0, rates / 30.0)
    onset_factor = np.clip(bar_peak_rate / eighth_rate, 0.0, 1.4)

    activity = 0.45 * norm_rms + 0.30 * norm_flux + 0.25 * onset_factor
    activity[silent] = 0.0

    if measures >= 4:
        smoothed = np.convolve(activity, np.array([0.2, 0.6, 0.2]), mode="same")
        smoothed[0] = 0.75 * activity[0] + 0.25 * activity[1]
        smoothed[-1] = 0.25 * activity[-2] + 0.75 * activity[-1]
        smoothed[silent] = 0.0
    else:
        smoothed = activity

    # Segment bars using energy, flux, brightness, triplet ratio, and onset density.
    triplet_pref = (0.65 * bar_t12 + 0.35 * bar_s24) / (bar_s16 + 1e-4)
    triplet_feat = np.clip(np.log2(np.clip(triplet_pref, 0.25, 4.0)), -1.5, 1.5)
    seg_features = np.column_stack(
        (
            norm_rms,
            norm_flux,
            np.clip(bar_hf * 4.0, 0.0, 1.5),
            triplet_feat,
            onset_factor,
        )
    )
    sections = _segment_bars(measures, seg_features)

    # Determine pressure thresholds from track-wide dynamics and genre intensity.
    active_frame_mask = rms >= silence_floor
    mean_hf = (
        float(hf_ratio[active_frame_mask].mean()) if active_frame_mask.any() else 0.0
    )
    rates_per_beat = bar_peak_rate / np.maximum(1.0, rates / 60.0)
    mean_rate_per_beat = float(rates_per_beat[active_bars].mean())
    global_intensity = 0.55 * min(1.3, mean_rate_per_beat / 1.4) + 0.45 * min(
        1.3, mean_hf / 0.22
    )
    active_scores = smoothed[active_bars]
    dynamic_span = (
        float(np.percentile(active_scores, 85) - np.percentile(active_scores, 15))
        if len(active_scores) >= 2
        else 0.0
    )

    if measures >= 2 and dynamic_span >= 0.16:
        p33 = float(np.percentile(active_scores, 33))
        p68 = float(np.percentile(active_scores, 68))
        bias = (0.62 - global_intensity) * 0.14
        low_cut = max(0.18, p33 + bias)
        high_cut = max(low_cut + 0.12, p68 + bias)
        dynamic_sections = True
    else:
        low_cut = high_cut = 0.0
        dynamic_sections = False

    # Identify peak energy section(s) for climax rhythm treatment.
    section_means = [float(smoothed[s:e].mean()) for s, e in sections]
    max_section_energy = max(section_means) if section_means else 0.0
    const = float(difficulty_constant) if difficulty_constant is not None else 7.5

    bar_pressures = ["mid"] * measures
    bar_styles = ["complex"] * measures
    bar_roles = ["straight"] * measures
    bar_subdivisions = [16] * measures

    for (start, end), sec_energy in zip(sections, section_means):
        sec_silent = bool(silent[start:end].all())
        sec_rms = float(bar_rms[start:end].mean())
        sec_hf = float(bar_hf[start:end].mean())
        sec_cv = float(bar_centroid_cv[start:end].mean())
        sec_offbeat = float(bar_offbeat[start:end].mean())
        sec_onset_per_beat = float(rates_per_beat[start:end].mean())

        if sec_silent:
            sec_pressure = "low"
        elif dynamic_sections:
            if sec_energy < low_cut:
                tier = 0
            elif sec_energy >= high_cut and sec_rms >= p90_rms * 0.52:
                tier = 2
            else:
                tier = 1
            # Calibrate section pressure against the global difficulty constant so the
            # native Transformer model carries most of the song-wide difficulty naturally.
            if const < 5.0:
                sec_pressure = "mid" if tier == 2 else "low"
            elif const < 6.8:
                sec_pressure = "low" if tier == 0 else "mid"
            elif const >= 9.4:
                sec_pressure = "mid" if tier == 0 else "high"
            else:
                sec_pressure = ("low", "mid", "high")[tier]
        else:
            if const < 5.0:
                sec_pressure = "low"
            elif const >= 9.6:
                sec_pressure = "high"
            elif global_intensity < 0.42:
                sec_pressure = "low"
            elif global_intensity >= 0.78:
                sec_pressure = "high"
            else:
                sec_pressure = "mid"

        sec_style = (
            "stamina"
            if (sec_cv < 0.34 and sec_offbeat < 0.36 and sec_hf < 0.18)
            else "complex"
        )
        is_peak_section = (
            len(sections) >= 2
            and not sec_silent
            and sec_energy >= max_section_energy * 0.92
            and dynamic_span >= 0.16
        )
        sec_role = _choose_section_rhythm(
            pressure=sec_pressure,
            silent=sec_silent,
            const=const,
            onset_per_beat=sec_onset_per_beat,
            q_score=float(bar_q[start:end].mean()),
            e_score=float(bar_e[start:end].mean()),
            t12_score=float(bar_t12[start:end].mean()),
            s16_score=float(bar_s16[start:end].mean()),
            s24_score=float(bar_s24[start:end].mean()),
            rapid_ratio=float(bar_rapid[start:end].mean()),
            is_peak_section=is_peak_section,
        )
        sec_subdiv = ROLE_TO_SUBDIVISION[sec_role]

        for bar in range(start, end):
            if silent[bar]:
                bar_pressures[bar] = "low"
                bar_styles[bar] = sec_style
                bar_roles[bar] = "sparse"
                bar_subdivisions[bar] = 4
            else:
                bar_pressures[bar] = sec_pressure
                bar_styles[bar] = sec_style
                bar_roles[bar] = sec_role
                bar_subdivisions[bar] = sec_subdiv

    # Upgrade transition fill-in bar right before entering a high-energy climax section.
    if const >= 6.5 and measures >= 4:
        for idx in range(len(sections) - 1):
            cur_start, cur_end = sections[idx]
            next_start, _ = sections[idx + 1]
            fill_bar = cur_end - 1
            if (
                not silent[fill_bar]
                and bar_pressures[fill_bar] in ("low", "mid")
                and bar_pressures[next_start] == "high"
                and (
                    bar_flux[fill_bar]
                    >= float(bar_flux[cur_start:cur_end].mean()) * 0.95
                    or bar_rms[fill_bar]
                    >= float(bar_rms[cur_start:cur_end].mean()) * 0.95
                )
            ):
                if bar_roles[next_start] in ("triplet", "stream24"):
                    bar_roles[fill_bar] = "stream24"
                    bar_subdivisions[fill_bar] = 24
                else:
                    bar_roles[fill_bar] = "mixed48"
                    bar_subdivisions[fill_bar] = 48

    return (
        tuple(bar_pressures),
        tuple(bar_styles),
        tuple(bar_subdivisions),
        tuple(bar_roles),
    )


def analyze_pcm(
    pcm: np.ndarray,
    sample_rate: int,
    *,
    bpm: float | None = None,
    default_bpm: float = 160.0,
    difficulty_constant: float | None = None,
    max_beats: int = MAX_AUDIO_BEATS,
    fixed_beats: int | None = None,
    fixed_offset: float | None = None,
    truncated: bool = False,
    follow_tempo: bool = False,
) -> AudioAnalysis:
    if sample_rate <= 0 or len(pcm) < max(1, int(sample_rate * 0.1)):
        raise AudioAnalysisError("音频过短或为空，无法生成谱面。")
    if not np.isfinite(pcm).all():
        raise AudioAnalysisError("音频包含无效采样，请更换音频。")

    duration = len(pcm) / sample_rate
    follow_tempo = follow_tempo and fixed_offset is None
    rms, onset_env, centroid, hf_ratio, times = _stft_features(
        pcm, sample_rate, percussion=follow_tempo
    )
    fps = sample_rate / _HOP

    if bpm is None:
        resolved_bpm = _estimate_bpm(onset_env, fps, default_bpm)
        bpm_detected = True
    else:
        resolved_bpm = float(bpm)
        bpm_detected = False

    est_offset, est_beats, est_t0, _ = _estimate_offset_and_beats(
        duration, rms, onset_env, times, resolved_bpm, max_beats
    )
    if fixed_offset is not None:
        offset = float(fixed_offset)
        t0 = -offset
    else:
        offset = est_offset
        t0 = est_t0
    beats = fixed_beats if fixed_beats is not None else est_beats
    bar_bpms = None
    if follow_tempo and bpm is None:
        active = np.flatnonzero(rms >= max(0.004, rms.max() * 0.06))
        if len(active):
            tracked = track_bars(
                onset_env,
                fps,
                (_N_FFT + _HOP) / (2 * sample_rate),
                float(times[active[0]]),
                float(times[active[-1]]) + _N_FFT / sample_rate,
                resolved_bpm,
                est_t0,
                max_beats,
                fixed_beats,
            )
            if tracked is not None:
                offset, beats, bar_bpms = tracked
                t0, resolved_bpm = -offset, bar_bpms[0]

    bar_pressures, bar_styles, bar_subdivisions, bar_roles = (
        _analyze_sections_and_rhythms(
            rms,
            onset_env,
            centroid,
            hf_ratio,
            times,
            t0 - (_N_FFT + _HOP) / (2 * sample_rate),
            beats,
            resolved_bpm,
            difficulty_constant,
            bar_bpms,
        )
    )
    dominant_style = Counter(bar_styles).most_common(1)[0][0]
    dominant_subdiv = str(Counter(bar_subdivisions).most_common(1)[0][0])
    return AudioAnalysis(
        duration=duration,
        bpm=resolved_bpm,
        bpm_detected=bpm_detected,
        offset=offset,
        beats=beats,
        bar_pressures=bar_pressures,
        bar_styles=bar_styles,
        bar_subdivisions=bar_subdivisions,
        bar_rhythm_roles=bar_roles,
        bar_bpms=bar_bpms or (resolved_bpm,) * len(bar_pressures),
        style=dominant_style,
        subdivision=dominant_subdiv,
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
    fixed_beats: int | None = None,
    fixed_offset: float | None = None,
    encoder: str | None = None,
    follow_tempo: bool = False,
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
        fixed_beats=fixed_beats,
        fixed_offset=fixed_offset,
        truncated=truncated,
        follow_tempo=follow_tempo,
    )
