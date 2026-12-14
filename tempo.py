"""Optional R4 beat tracker. All times are in audio seconds until TJA export."""

from __future__ import annotations

import numpy as np


def percussion_flux(spectrum: np.ndarray, sample_rate: int) -> np.ndarray:
    """Prefer bass attacks and broadband transients over moving harmonic peaks."""
    freqs = np.linspace(0, sample_rate / 2, spectrum.shape[1])
    flux = np.zeros(len(spectrum))
    for low, high, weight in (
        (40, 175, 0.40),
        (175, 400, 0.20),
        (400, 3000, 0.08),
        (3000, 10500, 0.32),
    ):
        a, b = np.searchsorted(freqs, [low, high])
        if b <= a:
            continue
        # A vibrato or vowel transition often moves a peak one frequency bin.
        # Suppress these movements without suppressing a new wideband attack.
        band = spectrum[:, a:b].astype(np.float32)
        prev = band[:-1].copy()
        if low > 40:
            np.maximum(prev[:, :-1], band[:-1, 1:], out=prev[:, :-1])
            np.maximum(prev[:, 1:], band[:-1, :-1], out=prev[:, 1:])
        attack = np.log1p(np.maximum(band[1:] - prev, 0)).mean(axis=1)
        # No unit gain for bands containing only numerical noise / leakage.
        scale = max(0.04, float(np.percentile(attack, 98)))
        flux[1:] += weight * np.minimum(attack / scale, 2.5)
    return flux


def _beat_path(pulse: np.ndarray, fps: float, bpm: float) -> np.ndarray:
    """Viterbi path over frame and beat period. Permit sustained tempo jumps."""
    lags = np.arange(int(fps * 0.25), int(np.ceil(fps * 0.5)) + 1)
    lags = np.maximum(lags, 1)
    states = np.arange(len(lags))
    # Free to alternate between the two integer lags of a fractional period.
    change = np.maximum(0, np.abs(lags[:, None] - lags) - 1)
    penalty = np.minimum(1.4, (change * (38 / fps)) ** 2)
    prior = 0.04 * np.minimum(1, np.abs(lags - fps * 60 / bpm) / (0.1 * fps))
    values = np.full((len(pulse), len(lags)), -np.inf)
    back = np.zeros(values.shape, np.int16)
    # An offbeat snare should support the surrounding beat grid instead of
    # pulling the phase forward by half a beat for an entire verse.
    padded = np.pad(pulse, (int(lags[-1]), 0))
    halves = lags[-1] - lags // 2
    thirds = lags[-1] - lags // 3
    two_thirds = lags[-1] - 2 * lags // 3
    for i, value in enumerate(pulse):
        scores = values[i - lags] - penalty
        parent = scores.argmax(axis=1)
        best = scores[states, parent]
        if i < lags[-1]:
            best = np.where(i < lags, 0, best)
        triplet = np.minimum(padded[i + thirds], padded[i + two_thirds])
        support = np.maximum(0.48 * padded[i + halves], 0.7 * triplet)
        values[i] = best + value + np.minimum(value, support) - 0.32 - prior
        back[i] = parent
    end = np.where(
        np.arange(lags[-1], 0, -1)[:, None] <= lags, values[-lags[-1] :], -np.inf
    )
    i, lag = np.unravel_index(end.argmax(), end.shape)
    i += len(pulse) - lags[-1]
    path = []
    while i >= 0:
        path.append(i)
        i, lag = i - lags[lag], back[i, lag]
    return np.array(path[::-1])


def _bar_tempos(times, beats):
    """Approximate the beat curve by linear sections anchored on bar lines.

    Merge straight stretches within 14 ms to avoid BPM changes for frame jitter.
    Extrapolate the last beat or a requested tail using the final observed pace.
    """
    edges = np.r_[np.arange(0, beats, 4), beats]
    indices = np.arange(len(times))
    end_gap = np.median(np.diff(times[-5:]))
    seconds = (
        np.interp(edges, indices, times) + np.maximum(edges - indices[-1], 0) * end_gap
    )
    segments = [(0, len(edges) - 1)]
    rates = np.empty(len(edges) - 1)
    while segments:
        a, b = segments.pop()
        step = (seconds[b] - seconds[a]) / (edges[b] - edges[a])
        error = np.abs(
            seconds[a : b + 1] - seconds[a] - step * (edges[a : b + 1] - edges[a])
        )
        split = a + int(error.argmax())
        if error.max() > 0.014 and a < split < b:
            segments.extend(((a, split), (split, b)))
        else:
            rates[a:b] = np.clip(60 / step, 120, 240)
    return tuple(float(x) for x in np.round(rates, 5))


def track_bars(
    onsets, fps, delay, start, end, bpm, fixed_start, max_beats, fixed_beats
):
    """Use a variable grid only with sustained evidence against the fixed clock."""
    if end - start < 3 or len(onsets) < fps * 3 or onsets.max() < 1e-4:
        return None
    # Normalize against the local level, never amplify a quiet break to full scale.
    smooth = np.convolve(onsets, [0.12, 0.26, 0.36, 0.26, 0.12], mode="same")
    width = round(3 * fps)
    blocks = np.arange(0, len(smooth), width)
    peaks = np.maximum.reduceat(smooth, blocks)
    scale = np.interp(np.arange(len(smooth)), blocks + width / 2, peaks)
    pulse = np.minimum(1, smooth / np.maximum(scale, 0.25 * peaks.max()))
    lo = max(0, int((start - delay - 0.04) * fps))
    hi = min(len(pulse), int((end - delay) * fps) + 1)
    path = lo + _beat_path(pulse[lo:hi], fps, bpm)
    reliable = pulse[path] >= 0.38
    if reliable.sum() < 8 or reliable.mean() < 0.55:
        return None
    fixed = (np.arange(fixed_start, end, 60 / bpm) - delay) * fps
    if not len(fixed):
        return None
    fixed_levels = np.interp(fixed, np.arange(len(pulse)), pulse)
    fixed_score = fixed_levels.mean()
    # 120 and 240 share the same beat lattice. Only double if the intervening
    # attacks are as regular and nearly as strong as the quarter notes.
    if bpm == 120 and len(fixed) >= 6:
        halves = np.interp(fixed[:-1] + fps / 4, np.arange(len(pulse)), pulse)
        if (
            fixed_score > 0.5
            and np.median(halves) > 0.72 * np.median(fixed_levels)
            and (halves > 0.4).mean() > 0.85
        ):
            beats = fixed_beats or min(
                max_beats, max(1, int(np.ceil((end - fixed_start) * 4)))
            )
            return -round(fixed_start, 3), beats, (240.0,) * ((beats + 3) // 4)
    if pulse[path].mean() < max(fixed_score + 0.13, np.median(pulse) + 0.22):
        return None

    # Interpolate supported peaks to sub-frame precision. Bridge weak beats
    # with a straight line rather than following every syllable or dropout.
    good = np.flatnonzero(reliable)
    at = path[good].clip(1, len(pulse) - 2)
    left, mid, right = smooth[at - 1], smooth[at], smooth[at + 1]
    delta = (right - left) / np.maximum(2 * (2 * mid - left - right), 1e-8)
    anchors = (at + delta.clip(-0.5, 0.5)) / fps + delay
    times = np.interp(np.arange(len(path)), good, anchors)
    for side in (0, -1):
        gap = np.median(
            np.diff(anchors[:5] if not side else anchors[-5:])
            / np.diff(good[:5] if not side else good[-5:])
        )
        extra = np.arange(good[0]) if not side else np.arange(good[-1] + 1, len(times))
        times[extra] = anchors[side] + (extra - good[side]) * gap
    times = times[times >= max(-0.025, start - 0.08)]
    if len(times) < 8:
        return None
    # A missing transient at sample zero is common with an unpadded STFT.
    step = np.median(np.diff(times[:5]))
    if times[0] - step >= max(-0.025, start - 0.06):
        times = np.r_[times[0] - step, times]
    if abs(times[0]) < 0.015:
        times[0] = 0.0
    times[0] = max(0.0, times[0])
    beats = fixed_beats if fixed_beats is not None else min(len(times), max_beats)
    return -round(float(times[0]), 4), beats, _bar_tempos(times, beats)
