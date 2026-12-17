"""Sequence features shared by the offline trainer and the CPU decoder."""

from __future__ import annotations

import json
import math
from itertools import product

import numpy as np

BUCKETS = (0, 1, 2, 3, 4, 5, 6, 7, 9, 11, 15)
FEATURES = 103
STYLES = ("stamina", "balanced", "complex")
BIASES = (0.0, -0.45, 0.45, -0.9, 0.9)


def burst_bounds(ticks: np.ndarray):
    """Hit-index intervals [start, stop) separated by more than a sixteenth."""
    edges = np.flatnonzero(np.diff(ticks) > 3) + 1
    return zip(np.r_[0, edges], np.r_[edges, len(ticks)])


def structure(
    ticks: np.ndarray, context: np.ndarray, condition: np.ndarray
) -> np.ndarray:
    """Look ahead at the selected times only. Never expose future note labels."""
    gaps = np.minimum(13, np.diff(ticks))
    prev, nxt = np.r_[13, gaps], np.r_[gaps, 13]
    index = np.arange(len(ticks))
    before = index - np.maximum.accumulate(np.where(prev > 3, index, 0))
    after = (
        np.minimum.accumulate(np.where(nxt > 3, index, len(ticks))[::-1])[::-1] - index
    )

    def one(values, width):
        return np.eye(width, dtype=np.float32)[values]

    return np.concatenate(
        [
            context,
            np.broadcast_to(condition, (len(ticks), 3)),
            one(ticks % 12, 12),
            one((ticks // 12) % 4, 4),
            one(prev, 14),
            one(np.searchsorted(BUCKETS, before), 12),
            one(before % 4, 4),
            one(nxt, 14),
            one(np.searchsorted(BUCKETS, after), 12),
            one(after % 4, 4),
        ],
        axis=1,
    )


def read_palette(data: bytes, run: str):
    payload = json.loads(data)
    if payload["source"] != run:
        raise ValueError("配色统计与模型批次不一致")
    targets = np.array(payload["targets"], dtype=np.float64)
    if targets.shape != (3,) or not 0 <= targets[0] < targets[1] < targets[2] <= 1:
        raise ValueError("无效的换色率目标")
    # Smoothed conditional prior for a prefix of a 3/5/7-hit phrase.
    table = np.zeros((8, 128, 2), dtype=np.float64)
    for length in (3, 5, 7):
        counts = np.asarray(payload["counts"][str(length)], dtype=np.float64)
        if (
            counts.shape != (2**length, 2)
            or not np.isfinite(counts).all()
            or (counts < 0).any()
        ):
            raise ValueError("无效的配色统计")
        total = counts.sum(1)
        table[length, : len(total), 0] = 0.5 * total / (total + 20)
        table[length, : len(total), 1] = 0.5 * counts[:, 1] / (total + 20)
    return table, targets


def _select(candidates, groups, targets):
    """Jointly assign the five candidates. Prefer distinct ordered rates when possible."""
    pairs = np.concatenate([np.arange(a + 1, b) for a, b in groups])
    changes = candidates[:, pairs] != candidates[:, pairs - 1]
    rates = changes.mean(axis=1)
    # A long constant or perfectly alternating string is rarely desirable.
    penalty = np.zeros(len(rates))
    if len(pairs) >= 5:
        consecutive = pairs[4:] - pairs[:-4] == 4
        sliding = np.lib.stride_tricks.sliding_window_view(changes, 5, axis=1)
        penalty = 0.04 * ((sliding.all(-1) | ~sliding.any(-1)) & consecutive).mean(1)
    # In sparse sections a single change can swing the rate by 50 points.
    # Keep the unbiased lane there instead of forcing an extra switch.
    sparse = len(pairs) < 8
    distinct = min(3, len(set(rates)))
    cost = (rates[:, None] - targets) ** 2 + penalty[:, None]
    cost[1:, 1] += 0.01
    return min(
        (
            ids
            for ids in product(range(len(rates)), repeat=3)
            if rates[ids[0]] <= rates[ids[1]] <= rates[ids[2]]
            and (ids[1] == 0 if sparse else len({rates[i] for i in ids}) == distinct)
        ),
        key=lambda ids: sum(cost[i, j] for j, i in enumerate(ids)),
    )


def _sigmoid(x: float) -> float:
    return 1 / (1 + math.exp(-max(-80.0, min(80.0, x))))


def recolor(
    ticks,
    context,
    original,
    condition,
    color,
    palette,
    gru,
    *,
    seed,
    first_draws,
    temperature,
    style,
    color_lm=None,
):
    """Return only note types. Original timing and size cannot be changed here."""
    table, targets = palette
    n = len(ticks)
    eligible = np.zeros(n, bool)
    lengths = np.zeros(n, int)
    burst_lengths = np.zeros(n, int)
    starts = np.zeros(n, bool)
    windows = {}
    for a, b in burst_bounds(ticks):
        k = b - a
        if k < 3:
            continue
        starts[a] = True
        eligible[a:b] = True
        # Assign by onset to keep runs spanning two 8-bar windows in one piece.
        windows.setdefault(ticks[a] // 384, []).append((a, b))
        if ticks[b - 1] - ticks[a] == 3 * (k - 1):
            burst_lengths[a:b] = k
            if k in (3, 5, 7):
                lengths[a:b] = k

    size = 2 * (original >= 3).astype(np.int64)
    lanes = len(BIASES)
    draws = np.stack(
        [first_draws]
        + [
            np.random.default_rng(seed + 1000 * i).random((int(ticks[-1]) + 1, 2))[
                ticks, 0
            ]
            for i in range(1, lanes)
        ]
    )
    bits = np.zeros((lanes, n), dtype=np.int64)
    history = np.zeros((lanes, 4), dtype=np.int64)
    prefix = [1] * lanes
    burst_start = 0
    # The ONNX gaps input is int64 even when NumPy defaults to int32 on Windows.
    times = np.r_[np.full(4, -13, dtype=np.int64), ticks]
    if gru is not None:
        features = structure(ticks, context, condition)
        state = np.zeros((1, lanes, 48), np.float32)
        previous = np.zeros((lanes, 1), np.int64)
    for j, t in enumerate(ticks):
        if starts[j]:
            prefix = [1] * lanes
            burst_start = j
        count = lanes if eligible[j] else 1
        if gru is not None:
            raw, state = gru.run(
                None,
                {
                    "features": np.broadcast_to(features[j], (lanes, 1, FEATURES)),
                    "previous": previous,
                    "hidden": state,
                },
            )
            if (
                raw.shape != (lanes, 1)
                or state.shape != (1, lanes, 48)
                or not np.isfinite(raw).all()
                or not np.isfinite(state).all()
            ):
                raise ValueError("Audio8 GRU 配色网络输出异常")
            logits = raw[:, 0]
        else:
            # The original ONNX graph takes one history. Equal histories share work.
            memo = {}
            logits = []
            gaps = np.minimum(t - times[j : j + 4], 13)[None, :]
            for i in range(count):
                key = history[i].tobytes()
                if key not in memo:
                    (v,) = color.run(
                        None,
                        {
                            "context": context[j : j + 1],
                            "history": history[i : i + 1],
                            "gaps": gaps,
                            "difficulty": condition[:, 2:3],
                        },
                    )
                    memo[key] = v[0, 0]
                logits.append(memo[key])
        for i in range(count):
            prob = _sigmoid(float(logits[i]) / temperature)
            if lengths[j] and not starts[j]:
                weight, blue = table[lengths[j], prefix[i]]
                prob = prob * (1 - weight) + blue
            elif color_lm is not None and eligible[j] and not starts[j]:
                w_scale = color_lm["weight"]
                if w_scale > 0:
                    blen = burst_lengths[j]
                    prefixes = color_lm.get("prefixes", {})
                    if blen in prefixes and prefix[i] < len(prefixes[blen]):
                        c0, c1 = prefixes[blen][prefix[i]]
                    else:
                        order = min(4, j - burst_start)
                        ctx = 0
                        for prev_b in bits[i, j - order : j]:
                            ctx = (ctx << 1) | int(prev_b)
                        c0, c1 = color_lm["orders"][order][ctx]
                    tot = float(c0 + c1)
                    if tot > 0:
                        w = w_scale * tot / (tot + 20.0)
                        blue = w_scale * float(c1) / (tot + 20.0)
                        prob = prob * (1 - w) + blue
            if i and not starts[j]:
                ratio = math.exp((1 - 2 * bits[i, j - 1]) * BIASES[i])
                prob = prob * ratio / (1 - prob + prob * ratio)
            value = int(draws[i, j] < prob)
            bits[i, j] = value
            if lengths[j] or (
                color_lm is not None
                and burst_lengths[j] in color_lm.get("prefixes", ())
            ):
                prefix[i] = 2 * prefix[i] + value
        if count == 1:
            bits[1:, j] = bits[0, j]
        if gru is not None:
            previous = 1 + bits[:, j, None]
        else:
            history[:, :-1] = history[:, 1:]
            history[:, -1] = 1 + bits[:, j] + size[j]
    result = bits[0].copy()
    for groups in windows.values():
        chosen = _select(bits, groups, targets)[STYLES.index(style)]
        for a, b in groups:
            result[a:b] = bits[chosen, a:b]
    return 1 + size + result
