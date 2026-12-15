"""Audio8 R5. Shared bar features for training and song-wide inference."""

from __future__ import annotations

from itertools import pairwise
from typing import NamedTuple

import numpy as np

from .first8 import CELLS


class Song(NamedTuple):
    inputs: np.ndarray
    scores: np.ndarray
    valid: np.ndarray
    novelty: np.ndarray
    repeat: np.ndarray
    peak: np.ndarray
    silent: np.ndarray


def phrase_features(timbre, pulse):
    """Compare aligned four-bar phrases, excluding overlapping matches."""
    n = len(timbre)
    signature = np.column_stack([timbre, pulse * 0.45])
    padded = np.pad(signature, ((2, 2), (0, 0)), mode="edge")
    before = (padded[:-4] + padded[1:-3]) / 2
    after = (padded[2:-2] + padded[3:-1]) / 2
    novelty = np.sqrt(np.mean((after - before) ** 2, axis=1))
    phrase = np.column_stack([padded[i : i + n] for i in range(1, 5)])
    norm = np.sum(phrase**2, axis=1)
    distance = (norm[:, None] + norm - 2 * (phrase @ phrase.T)) / phrase.shape[1]
    index = np.arange(n)
    distance[np.abs(index[:, None] - index) < 4] = np.inf
    match = np.argmin(distance, axis=1)
    best = np.sqrt(np.maximum(0, distance[index, match]))
    repeat = np.where(best < 0.4, match, -1)
    return novelty, repeat, np.minimum(best, 2.0)


def describe(windows, chart, cond):
    """No reference notes, section markers or song identity enter the network."""
    n = chart.measures
    scores = np.zeros((n, CELLS), np.float32)
    centers = np.zeros((n, CELLS, 85), np.float32)
    for w in windows:
        span = slice(w.start, w.start + len(w.scores))
        scores.ravel()[span] = w.scores
        centers.reshape(-1, 85)[span] = w.frames[0, : len(w.scores), 85:170]
    valid = centers[:, :, -1] > 0
    scores *= valid
    mel = centers[:, :, :80].reshape(n, CELLS, 10, 8).mean(axis=3)
    flux, rms = centers[:, :, 80:83], centers[:, :, 83]
    timbre = mel.mean(axis=1)
    pulse = flux.reshape(n, 16, 3, 3).max(axis=2).mean(axis=2)
    novelty, repeat, distance = phrase_features(timbre, pulse)
    p = scores[:, ::3]
    mass = p.mean(axis=1)
    pressure = mass + 0.5 * (p[:, 1:] * p[:, :-1]).mean(axis=1)
    typical = np.median(pressure[valid.any(axis=1)]) if valid.any() else 0.0
    index = np.arange(n)
    fraction = (index + 0.5) / n
    bpm = 240 / np.diff(chart.bar_starts)
    inputs = np.column_stack(
        [
            mass,
            (p[:, 1:] * p[:, :-1]).sum(axis=1) / 15,
            (bpm - 180) / 60,
            np.tile(cond[0, 1:], (n, 1)),
            valid.mean(axis=1),
            fraction,
            np.exp(-index / 4),
            np.exp(-(n - 1 - index) / 4),
            timbre,
            mel.std(axis=1),
            rms.mean(axis=1),
            rms.std(axis=1),
            rms.max(axis=1),
            flux.mean(axis=1),
            flux.max(axis=1),
            pulse.reshape(n, 4, 4).mean(axis=1),
            novelty,
            np.roll(novelty, -1),
            distance,
            (repeat >= 0) & (repeat < index),
            repeat > index,
            p,
            (p > 0.5).mean(axis=1),
            pressure - typical,
            pressure / max(0.1, typical),
            np.full(n, typical),
        ]
    ).astype(np.float32)
    # Digital silence can still have high model scores on strong beats.
    peak = np.where(valid, rms, -np.inf).max(axis=1)
    silent = (peak < 0) & (np.ptp(rms, axis=1) < 1e-3) & (flux.max(axis=(1, 2)) <= 0)
    return Song(inputs, scores, valid, novelty, repeat, peak, silent)


def predict(session, inputs):
    (plan,) = session.run(None, {"bars": inputs[None]})
    if plan.shape != (1, len(inputs), 5) or not np.isfinite(plan).all():
        raise ValueError("Audio8 乐段模型输出异常")
    counts, fast, rest, gogo, relief = plan[0].T
    probabilities = 1 / (1 + np.exp(-np.clip([rest, gogo, relief], -60, 60)))
    return np.clip(counts, 0, 16), np.clip(fast, 0, 15), *probabilities


def boundaries(pressure, gogo, novelty):
    """Minimum within-section variance with cheaper cuts at musical changes."""
    n = len(pressure)
    if n < 4:
        return [0, n]
    signal = np.column_stack([pressure / 3, 1.8 * gogo]).astype(np.float64)
    sums = np.vstack([np.zeros(2), signal.cumsum(axis=0)])
    squares = np.r_[0, (signal**2).sum(axis=1).cumsum()]
    costs = np.full(n + 1, np.inf)
    costs[0] = 0
    back = np.zeros(n + 1, int)
    penalty = 3.4 - np.clip(novelty * 2.5, 0, 2.6)
    penalty[0] = 0
    for end in range(2, n + 1):
        starts = np.arange(max(0, end - 16), end - 1)
        error = (
            squares[end]
            - squares[starts]
            - ((sums[end] - sums[starts]) ** 2).sum(axis=1) / (end - starts)
        )
        candidates = costs[starts] + penalty[starts] + error
        best = np.argmin(candidates)
        costs[end], back[end] = candidates[best], starts[best]
    result = [n]
    while result[-1]:
        result.append(int(back[result[-1]]))
    return result[::-1]


def rest_mask(song, count, rest, relief):
    """Sustained, quiet breaks can span windows. Protect isolated accents."""
    # The start/end of a clip may be a cut through an active passage.
    index = np.arange(len(count))
    sparse = (
        (index >= 4)
        & (index < len(count) - 4)
        & (count < 3)
        & (relief > 0.88)
        & (rest > 0.34)
        & (song.peak < 0.18)
        & (song.scores[:, ::3].sum(axis=1) < 3)
    )
    pair = sparse[1:] & sparse[:-1]
    sustained = np.r_[pair, False] | np.r_[False, pair]
    isolated = (rest > 0.80) & (count < 1.6) & (song.peak < -0.15)
    return song.silent | sustained | isolated


def arrange(session, song, chart, eligible):
    """Return bar budgets and ranked candidates in the user's actual grid."""
    count, fast, rest, gogo, relief = predict(session, song.inputs)
    silent = rest_mask(song, count, rest, relief)
    pressure = (count + 0.5 * fast) / np.diff(chart.bar_starts)
    pressure[silent] = 0
    cuts = boundaries(pressure, gogo, song.novelty)
    typical = np.median(pressure[~silent]) if not silent.all() else 0
    contrast = np.zeros(len(count))
    for start, end in pairwise(cuts):
        contrast[start:end] = np.clip((pressure[start:end].mean() - typical) / 3, -1, 1)
    # Keep a common pulse in a returning phrase without flattening a reprise.
    previous = song.repeat
    echo = (previous >= 0) & (previous < np.arange(len(count)))
    count += np.where(echo, np.clip(count[previous] - count, -2, 2) * 0.15, 0)
    p = song.scores[:, ::3]
    mass = p.sum(axis=1)
    prior_fast = (p[:, 1:] * p[:, :-1]).sum(axis=1)
    target = 0.80 * count + 0.20 * mass + 0.25 * contrast
    target -= np.clip((relief - 0.55) * 2, 0, 0.5)
    # The network learned 16th-note equivalents. Respect coarser grids and
    # truncated measures, without moving a hit off its allowed subdivision.
    scores = song.scores * eligible
    available = scores.sum(axis=1)
    delta = np.clip(target - mass, -3, 2.5) * np.minimum(
        1, available / np.maximum(mass, 1)
    )
    delta *= song.valid.mean(axis=1)
    # Weak subdivisions are the main opportunity to add a fast pair.
    weak = np.arange(CELLS) % 6 != 0
    bias = np.clip((fast - prior_fast) * 0.09 + contrast * 0.12, -0.35, 0.35)
    scores = scores + scores * (1 - scores) * bias[:, None] * weak
    confident = (scores >= 0.5).sum(axis=1)
    budgets = np.rint(0.90 * (available + delta) + 0.10 * confident).astype(int)
    budgets[(available > 1.2) & (budgets < 1)] = 1
    budgets = np.clip(budgets, 0, eligible.sum(axis=1))
    budgets[silent] = 0
    if not budgets.any() and np.any(available[~song.silent] > 0.5):
        budgets[np.argmax(np.where(song.silent, 0, available))] = 1
    return scores, budgets, cuts, gogo


def summary(cuts, chart, bars):
    """Report actual output, including contiguous rests across plan boundaries."""
    counts = np.array([len(bar) - bar.count("0") for bar in bars])
    fast = []
    for i, bar in enumerate(bars):
        beats = chart.last_measure_beats if i == len(bars) - 1 else 4
        ticks = [k for k, digit in enumerate(bar) if digit != "0"]
        fast.append(sum((b - a) * 4 * beats <= len(bar) for a, b in pairwise(ticks)))
    active = counts > 0
    average = (counts.sum() + 0.5 * sum(fast)) / chart.duration
    changes = np.flatnonzero(active[1:] != active[:-1]) + 1
    edges = sorted(
        set(changes.tolist()) | {i for i in cuts[:-1] if active[i]} | {0, len(bars)}
    )
    result = []
    for a, b in pairwise(edges):
        seconds = chart.seconds_at(min(b, chart.beats / 4)) - chart.seconds_at(a)
        hits = int(counts[a:b].sum())
        pairs = sum(fast[a:b])
        rate = (hits + 0.5 * pairs) / seconds
        pressure = (
            "low" if rate < 0.8 * average else "high" if rate > 1.2 * average else "mid"
        )
        result.append(
            {
                "first": a + 1,
                "last": b,
                "hits": hits,
                "nps": round(hits / seconds, 2),
                "seconds": round(seconds, 2),
                "fast_pairs": pairs,
                "pressure": pressure,
            }
        )
    return result


def bar_pressures(result, default):
    if not result.get("sections"):
        return default
    return tuple(
        section["pressure"]
        for section in result["sections"]
        for _ in range(section["last"] - section["first"] + 1)
    )
