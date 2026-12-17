"""R6. Select a bounded bar-budget adjustment from a learned bandit policy."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from itertools import pairwise

import numpy as np

from .first8 import CELLS

# Rate changes in a highlighted phrase and in the surrounding verse, in hits/s.
ACTIONS = (
    (0, 0),
    (-1.3, -0.85),
    (-0.55, -0.4),
    (0.0, -0.5),
    (0.55, -0.3),
    (1.1, -0.15),
    (1.75, 0.0),
    (2.5, 0.15),
    (3.5, 0.4),
)


@dataclass(frozen=True)
class State:
    context: np.ndarray
    activity: np.ndarray
    emphasis: np.ndarray
    seconds: np.ndarray
    target: float
    ideal_hits: int
    roles: tuple


def describe(chart, target, base, anchors, cuts, gogo, repeat):
    """Measure the unmodified R5 plan in real seconds, including tempo changes."""
    ticks = np.flatnonzero(base)
    starts = np.asarray(chart.bar_starts)
    seconds = np.diff(starts)
    counts = base.sum(axis=1)
    active = counts > 0
    if not len(ticks):
        return None
    times = np.array([chart.seconds_at(t / CELLS) for t in ticks])
    duration = max(1, times[-1] - times[0])
    density = len(times) / duration
    window = (np.searchsorted(times, times + 2) - np.arange(len(times))) / 2
    peak = window.max()
    constants, average, bursts = np.asarray(anchors).T
    mean_goal = np.interp(target, constants, average)
    peak_goal = np.interp(target, constants, bursts)
    nps = counts / seconds
    median = np.median(nps[active])
    # GoGo is only a cue. Combine it with recurring timbres and local rhythm.
    # Keep a loud, unique instrumental bridge eligible for the peak.
    cues = nps + 1.3 * gogo + 0.55 * (repeat >= 0)
    phrases = np.zeros(len(counts))
    for start, end in pairwise(cuts):
        phrases[start:end] = cues[start:end].mean()
    level = 0.65 * phrases + 0.35 * cues
    lo, hi = np.percentile(level[active], [35, 85])
    emphasis = np.clip((level - lo) / max(hi - lo, 0.6), 0, 1)
    roles = np.where(emphasis >= 0.65, "chorus", "verse")
    roles[~active] = "rest"
    # Every eligible song has a four-bar focus, even when the GRU predicts a
    # single long section. Preserve inactive measures in and around it.
    focus = int(np.argmax(np.convolve(level * active, np.ones(4), mode="valid")))
    emphasis[focus : focus + 4] = 1
    roles[focus : focus + 4] = np.where(active[focus : focus + 4], "chorus", "rest")
    emphasis[~active] = 0
    activity = np.clip((nps - 0.5) / max(median - 0.5, 1), 0, 1)
    activity *= np.clip((counts - 1) / 3, 0, 1)
    activity[-1] *= chart.last_measure_beats / 4
    context = np.array(
        [
            target,
            60 * chart.beats / chart.duration,
            density,
            peak,
            np.convolve(nps, np.ones(4) / 4, mode="valid").max(),
            mean_goal - density,
            peak_goal - peak,
            np.mean(np.diff(ticks) <= 3) if len(ticks) > 1 else 0,
            np.mean(emphasis),
            np.log1p(duration),
        ]
    )
    return State(
        context,
        activity,
        emphasis,
        seconds,
        target,
        round(mean_goal * duration),
        tuple(roles.tolist()),
    )


def target_bar_counts(state, action, base):
    """Compute per-bar target hit counts for R6/R8 without touching empty bars."""
    counts = base.sum(axis=1)
    if action == 0 or state is None:
        return counts
    burst, verse = ACTIONS[action]
    weight = state.activity * state.seconds
    delta = (verse + (burst - verse) * state.emphasis) * weight
    # Total stamina depends on active duration. Balance lower-pressure bars
    # first, so a longer intro cannot dilute or inflate the hardest phrase.
    flexible = weight * (1 - state.emphasis)
    deficit = state.ideal_hits - counts.sum() - delta.sum()
    delta += flexible * np.clip(deficit / max(flexible.sum(), 1), -0.9, 0.55)
    cap = np.ceil(counts * 0.40)
    delta = np.clip(delta, -np.minimum(cap, 3), np.minimum(cap, 5))
    steps = np.rint(np.cumsum(delta)).astype(int)
    change = np.diff(steps, prepend=0)
    return np.where(counts > 0, np.maximum(1, counts + change), 0)


def adjust(state, action, base, eligible, scores, select):
    """Keep rests, use the same audio-ranked grid, limit long uninterrupted streams."""
    if action == 0 or state is None:
        return base
    counts = base.sum(axis=1)
    change = target_bar_counts(state, action, base) - counts
    result = base.copy()
    for i in np.flatnonzero(change < 0):
        keep = max(1, counts[i] + change[i])
        result[i] = False
        result[i, select(scores[i], base[i], keep)] = True
    # Only reinforce subdivisions already permitted. Check both neighbors even
    # across a bar boundary. Never insert off-grid sixteenth notes into triplets.
    flat = result.ravel()
    limit = int(np.interp(state.target, [4, 7, 8, 9, 10, 11], [3, 7, 12, 20, 34, 48]))
    for i in np.flatnonzero(change > 0):
        choices = np.flatnonzero(eligible[i] & ~base[i])
        if not len(choices):
            continue
        rank = scores[i, choices]
        for k in choices[np.argsort(-rank, kind="stable")]:
            t = i * CELLS + k
            if (t and flat[t - 1]) or (t + 1 < flat.size and flat[t + 1]):
                continue
            # A 48-cell grid can represent both straight and triplet notes.
            # Don't force rapid 24ths into a slow, straight passage.
            if k % 3 and scores[i, k] < 0.06:
                continue
            run = 1
            for direction in (-1, 1):
                j = t
                while run <= limit:
                    j += 2 * direction
                    if not 0 <= j < flat.size:
                        break
                    if not flat[j]:
                        j += direction
                        if not 0 <= j < flat.size or not flat[j]:
                            break
                    run += 1
            if run > limit:
                continue
            flat[t] = True
            change[i] -= 1
            if change[i] == 0:
                break
    return result


def add_bursts(state, chart, options, grids, notes, song, curve):
    """Turn selected 16th triples into 24th bursts between the same two accents."""
    mixed = options.auto_sections and options.bar_subdivisions
    allowed = options.allowed_subdivisions
    if (not mixed and 48 not in grids) or (
        allowed and not {24, 48}.intersection(allowed)
    ):
        return notes
    ratio = np.interp(state.target, *np.asarray(curve).T)
    if ratio <= 0:
        return notes
    ticks = np.flatnonzero(notes)
    short = np.diff(ticks) == 2
    covered = np.count_nonzero(np.r_[False, short] | np.r_[short, False])
    budget = round((len(ticks) * ratio - covered) / 4)
    if budget <= 0:
        return notes
    choices = []
    for i, grid in enumerate(grids):
        if grid != 48 and not (mixed and grid in (16, 24)):
            continue
        if state.emphasis[i] <= 0 or state.activity[i] < 0.5:
            continue
        for start in range(0, CELLS - 6, 6):
            # Keep both accents, protect cut-off bars and avoid very fast sextuplets.
            if chart.bpm_at(i + start / CELLS) > 200:
                continue
            if (
                not song.valid[i, start : start + 7].all()
                or not notes[i, start : start + 7 : 3].all()
            ):
                continue
            p = song.scores[i]
            strength = (
                p[start + 2]
                + p[start + 4]
                - 0.3 * p[start + 3]
                + 0.2 * state.emphasis[i]
            )
            choices.append((strength, i, start))
    result = notes.copy()
    used = set()
    for _, i, start in sorted(choices, reverse=True):
        if i in used:
            continue
        result[i, start + 3] = False
        result[i, start + 2 : start + 5 : 2] = True
        used.add(i)
        if len(used) == budget:
            break
    return result


def choose(policy, context):
    x = np.clip((context - policy["mean"]) / policy["scale"], -4, 4)
    hidden = np.tanh(x @ policy["w1"] + policy["b1"])
    return int(np.argmax(hidden @ policy["w2"] + policy["b2"]))


def alternatives(plan):
    """At most two neighboring intensities, with the original seed and clock."""
    error = plan["target"] - plan["peak"]
    if abs(error) < 0.25:
        return []
    current = plan["action"] or 3
    step = 1 if error > 0 else -1
    return [i for i in (current + step, current + step * 2) if 1 <= i < len(ACTIONS)]


def cost(result):
    plan = result["calibration"]
    return abs(plan["peak"] - plan["target"]) + abs(
        result["hits"] / max(1, plan["ideal_hits"]) - 1
    )


def load(path, digest):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("Audio8 定数策略校验失败")
    data = json.loads(raw)
    if data["actions"] != [list(x) for x in ACTIONS]:
        raise ValueError("Audio8 定数策略动作不匹配")
    policy = {key: np.asarray(values, float) for key, values in data["policy"].items()}
    if not all(np.isfinite(x).all() for x in policy.values()) or np.any(
        policy["scale"] <= 0
    ):
        raise ValueError("Audio8 定数策略参数异常")
    return policy
