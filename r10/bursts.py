"""Protect intact motifs and long runs before rescoring pairs and triples."""

import numpy as np

from .. import coloring
from .palette import chunks, playable, word_bits


def pairs(z, exact=False):
    t = np.asarray(z).reshape(-1, 8, 48)
    if not exact:
        t = t > 0
    return (t[:, 1:] == t[:, :-1]).all(2) & t[:, 1:].any(2)


def covered(adjacent):
    bars = np.pad(adjacent, ((0, 0), (0, 1))) | np.pad(adjacent, ((0, 0), (1, 0)))
    return np.repeat(bars, 48, axis=1)


def long_mask(z):
    v = np.zeros(z.size, bool)
    v[chunks(z)[2]] = True
    return v.reshape(z.shape)


def guard(proposal, refined, bpm):
    """Keep repeated rhythm pairs from both stages and avoid erasing exact copies."""
    a, b = (np.asarray(x).reshape(-1, 384) for x in (proposal, refined))
    if a.shape != b.shape or len(a) != np.size(bpm):
        raise ValueError("incompatible inputs")
    # Restore timing only. Leave shared colors at their most recent values.
    z = np.where(covered(pairs(a)) & ((a > 0) != (b > 0)), a, b).astype(np.int8)
    exact = covered(pairs(b, True))
    # Also restore size and color on earlier identical pairs when newly broken.
    lost = covered(pairs(a, True) & ~pairs(z, True))
    pin = exact | ((b > 0) & long_mask(b))
    z = np.where(lost & ~pin, a, z).astype(np.int8)
    for i in np.flatnonzero(((a > 0) != (b > 0)).any(1) & (z >= 3).any(1)):
        blocked = (z[i] >= 3) & ~playable(z[i] > 0, np.asarray(bpm).ravel()[i])
        z[i, blocked] -= 2
    # An old pair may overlap a different, already complete new pair. In a conflict
    # prefer the current playable chart and leave the whole eight-bar window intact.
    conflict = ((pairs(b) & ~pairs(z)) | (pairs(a) & ~pairs(z))).any(1)
    conflict |= (exact & (z != b)).any(1)
    z[conflict] = b[conflict]
    return z.reshape(refined.shape)


def protected(base, refined):
    # Freeze existing identical copies, including color and size, and all existing long bursts.
    return (covered(pairs(base, True)) | covered(pairs(refined, True))).reshape(
        base.shape
    ) | long_mask(refined)


def conditional(net, z, ctx, c):
    """Use four GRU lanes for all two-note prefixes, the fifth for the unedited history."""
    ticks = np.flatnonzero(z)
    table = np.zeros((384, 7), np.float32)
    if not len(ticks):
        return table
    f = coloring.structure(ticks, ctx[0, ticks], c[0])
    _, gru = net.r8._colors
    state = np.zeros((1, 5, 48), np.float32)
    previous = np.zeros((5, 1), np.int64)
    positions = np.zeros(len(ticks), int)
    starts = np.r_[0, np.flatnonzero(np.diff(ticks) != 3) + 1]
    for first, end in zip(starts, np.r_[starts[1:], len(ticks)]):
        if 2 <= end - first <= 3:
            positions[first:end] = np.arange(1, end - first + 1)
    for j, tick in enumerate(ticks):
        point = positions[j]
        if point == 1:
            state = np.repeat(state[:, 4:5], 5, axis=1)
            previous[:4] = previous[4]
        logits, state = gru.run(
            None,
            {
                "features": np.broadcast_to(f[j], (5, 1, 103)),
                "previous": previous,
                "hidden": state,
            },
        )
        previous[:, 0] = 1 + int(z[tick] % 2 == 0)
        if point == 1:
            table[tick, 0] = logits[4, 0]
            previous[:4, 0] = [1, 1, 2, 2]
        elif point == 2:
            table[ticks[j - 1], 1:3] = logits[[0, 2], 0]
            previous[:4, 0] = [1, 2, 1, 2]
        elif point == 3:
            table[ticks[j - 2], 3:] = logits[:4, 0]
    return table


def context_logp(paths, bits, temp=1.0):
    prefix = np.zeros(len(bits), int)
    total = np.zeros((len(paths), len(bits)), float)
    for j in range(bits.shape[1]):
        logit = paths[:, prefix].astype(float) / temp
        total += -np.logaddexp(0.0, logit * (1 - 2 * bits[:, j]))
        prefix = 2 * prefix + 1 + bits[:, j]
    return total


def fields(z, locked, mel, mean, paths, tables):
    work = {}
    for loc in chunks(z)[:2]:
        loc = loc[~locked.ravel()[loc].any(1)]
        n = loc.shape[1]
        bits = word_bits(n)
        now = (z.ravel()[loc] % 2 == 0).astype(int)
        ids = now @ (1 << np.arange(n - 1, -1, -1))
        count = np.abs(np.diff(bits, axis=1)).sum(1)
        lp = tables["exact"][3][1] if n == 3 else np.zeros(len(bits))
        work[n] = {
            "loc": loc,
            "bits": bits,
            "ids": ids,
            "logprior": lp,
            "switches": count,
            "zig": (count == 2).astype(int),
            "distance": np.sum(bits[None, :, :] != now[:, None, :], 2),
            "mel": mel.ravel()[loc].astype(float) @ bits.T / 8.0,
            "mean": mean.ravel()[loc].astype(float) @ bits.T,
            "blue": bits.sum(1),
            "conditional": context_logp(paths.reshape(-1, 7)[loc[:, 0]], bits),
        }
    return work


def scores(
    d,
    *,
    history=1.0,
    prior=0.0,
    mean=0.0,
    mel=0.0,
    bias=0.0,
    change=0.0,
    zig=0.0,
    keep=0.0,
    gap=0.0,
):
    return (
        history * d["conditional"]
        + prior * d["logprior"]
        + mean * d["mean"]
        + mel * d["mel"]
        + bias * d["blue"]
        + change * d["switches"]
        + zig * d["zig"]
        - keep * d["distance"]
        - gap * (d["distance"] > 0)
    )


def choose(d, **opt):
    s = scores(d, **opt)
    top = s.argmax(1)
    i = np.arange(len(s))
    return np.where(s[i, top] > s[i, d["ids"]], top, d["ids"])


def pressure(z, raw, settings):
    """Only uncertain choices are adjusted when the local rate is far from the style estimate."""
    n = z.size // 384
    before = z.reshape(-1, 384)[:, ::3]
    colored = raw.reshape(-1, 384)[:, ::3]
    active = (before[:, 1:] > 0) & (before[:, :-1] > 0)
    denom = active.sum(1)
    changes = (((colored[:, 1:] % 2) != (colored[:, :-1] % 2)) & active).sum(1)
    matches = np.zeros(n, float)
    for k, loc in enumerate(chunks(z)[:2], start=2):
        matches += (0.55 - 0.42 if k == 2 else 2 * (0.30 - 0.42)) * np.bincount(
            loc[:, 0] // 384, minlength=n
        )
    local = 0.42 * denom + matches
    target = (
        local * (1.0 - settings["global_mix"]) + 0.36 * denom * settings["global_mix"]
    )
    distance = (target - changes) / np.maximum(denom, 8)
    return (
        settings["gain"]
        * np.sign(distance)
        * np.maximum(0.0, abs(distance) - settings["slack"])
    )


def paint(z, work, settings):
    out = z.ravel().copy()
    for n, d in work.items():
        opt = settings.get(str(n))
        if not opt:
            continue
        ix = d["loc"]
        out[ix] = 1 + d["bits"][choose(d, **opt)] + 2 * (out[ix] >= 3)
    policy = settings.get("local")
    if policy:
        shift = pressure(z, out, policy)
        for n, d in work.items():
            opt = settings.get(str(n))
            if not opt:
                continue
            ix = d["loc"]
            s = scores(d, **opt)
            tilt = np.clip(shift[ix[:, 0] // 384], -policy["limit"], policy["limit"])
            top = (s + tilt[:, None] * d["switches"]).argmax(1)
            out[ix] = 1 + d["bits"][top] + 2 * (out[ix] >= 3)
    return out.reshape(z.shape)
