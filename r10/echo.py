"""Compare predicted motifs and reject unplayable copies or excessive loops."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Move:
    indices: tuple
    symbols: tuple
    left: int
    right: int
    bars: int
    tail: int
    distance: float
    peak: float
    risk: float
    debt: float
    flips: int
    colors: int
    whole: bool
    contrast: float
    support: float
    salience: float


def runs(h):
    """Mark every member of a 3+ hit run, including cross-bar runs."""
    a = np.pad(h, (2, 2))
    return h & ((a[:-4] & a[1:-3]) | (a[1:-3] & a[3:-1]) | (a[3:-1] & a[4:]))


def adjacent(h):
    x = h.reshape(8, 4, 4)
    return int(((x[1:] == x[:-1]).all(-1) & x[1:].any(-1)).sum())


def loops(x):
    v = x.reshape(8, 16)
    a = (v[1:] == v[:-1]).all(1) & v[1:].any(1)
    b = (v[2:] == v[:-2]).all(1) & v[2:].any(1)
    # Any alignment of AAA or ABABAB, including one bar off a two-bar boundary.
    return np.r_[a[1:] & a[:-1], b[:-3] & b[1:-2] & b[2:-1] & b[3:]]


def barriers(z):
    """Pin the timing of established pairs, colors of exact pairs, and entire fast runs."""
    h = z > 0
    keep = runs(h)
    rhythm = keep | np.r_[keep[1:], False] | np.r_[False, keep[:-1]] | (z >= 3)
    color = keep | (z >= 3)
    v = z.reshape(8, 16)
    for step in (1, 2, 4):
        a, b = v[:-step], v[step:]
        same = ((a > 0) == (b > 0)).all(1) & a.any(1)
        tint = same & (a % 2 == b % 2).all(1)
        for mask, matches in ((rhythm, same), (color, tint)):
            ix = np.flatnonzero(matches)
            view = mask.reshape(8, 16)
            view[ix] = view[ix + step] = True
    return rhythm, color, keep


def layout():
    # Two- and four-bar blocks and their aligned subphrases. Compare the last
    # two beats independently, so a fill can stay untouched at either end.
    result = []
    for lag in (2, 4):
        for bars in (1, 2, 4):
            if bars > lag:
                continue
            for i in range(0, 9 - lag - bars, bars):
                for tail in (0, 4, 8) if bars > 1 else (0,):
                    result.append((i, i + lag, bars, tail))
    return tuple(result)


LAYOUT = layout()


def distance(frames, prob, k):
    """Per-beat distance in onset probabilities, Mel, spectral flux and loudness."""

    def d(x):
        return np.abs(x[:-k] - x[k:]).reshape(8 - k, 4, -1).mean(-1)

    return (
        0.52 * d(prob) / 0.10
        + 0.22 * d(frames[..., 85:165]) / 0.65
        + 0.17 * d(frames[..., 165:168]) / 0.52
        + 0.09 * d(frames[..., 168]) / 0.15
    )


def legal(z, before, keep, bpm):
    h = z > 0
    if not np.array_equal(runs(h), keep):
        return False
    if (z >= 3).any():
        idx = np.flatnonzero(h)
        g = np.diff(idx, prepend=-128, append=256)
        gap = np.minimum(g[:-1], g[1:])[z[idx] >= 3]
        if (gap <= 1).any() or (gap * 15.0 / bpm < 0.105).any():
            return False

    # Do not make a new isolated offbeat sixteenth.
    def lone(a):
        return a[1::2] & ~a[::2] & ~np.r_[a[2::2], False]

    return not (lone(h) & ~lone(before)).any()


def propose(
    base, prob, frames, eligible, blue, bpm, center=0.405, direction=0.0, last_bar=False
):
    """Prepare candidate changes for a single window, independently of any selection threshold."""
    z = np.asarray(base).reshape(384)[::3].copy()
    h = z > 0
    p = np.asarray(prob, float).reshape(384)[::3]
    f = np.asarray(frames, float).reshape(8, 4, 12, 255)
    live = np.asarray(eligible, bool).reshape(384)[::3]
    odds = np.asarray(blue, float).reshape(384)[::3]
    if np.any(h & ~live) or np.count_nonzero(base) != h.sum():
        raise ValueError("unplayable input")
    lock, pinned, keep = barriers(z)
    ds = {k: distance(f, p.reshape(8, 16), k) for k in (1, 2, 4)}
    merged = {}
    for k in (2, 4):
        lag = k * 16
        a, b = np.arange(128 - lag), np.arange(lag, 128)
        agree = h[a] == h[b]
        # Resolve discrepancies with both acoustic predictions. An existing protected
        # attack/rest wins. Discard candidates with contradictory locks below.
        hit = np.where(
            agree,
            h[a],
            np.where(
                lock[a], h[a], np.where(lock[b], h[b], (p[a] + p[b]) / 2 >= center)
            ),
        )
        invalid = (
            ((hit != h[a]) & lock[a])
            | ((hit != h[b]) & lock[b])
            | (hit & ~(live[a] & live[b]))
        )
        # In a shared position choose one existing color. In a new position inherit
        # the other bar's color, with no new large notes. Never recolor pinned runs.
        ca, cb = z[a] % 2, z[b] % 2
        wanted = np.where(
            ca == cb, ca, (odds[a] + odds[b] + direction * (1 - 2 * ca)) < 0
        )
        wanted = np.where(~h[a], cb, np.where(~h[b], ca, wanted))
        wanted = np.where(pinned[a], ca, np.where(pinned[b], cb, wanted))

        def paint(ix, hit=hit, wanted=wanted):
            return np.where(hit, np.where(pinned[ix], z[ix], 2 - wanted), 0).astype(
                np.int8
            )

        merged[k] = (paint(a), paint(b), invalid)
    choices = []
    for left, right, bars, tail in LAYOUT + ((0, 4, 4, 16),) if last_bar else LAYOUT:
        k = right - left
        a, b = 16 * left, 16 * right
        n = bars * 16 - tail
        x, y, bad = merged[k]
        if bad[a : a + n].any():
            continue
        u, v = x[a : a + n], y[a : a + n]
        if np.array_equal(z[a : a + n], u) and np.array_equal(z[b : b + n], v):
            continue
        if not (
            h[a : a + 16 * bars].reshape(bars, 16).any(1).all()
            and h[b : b + 16 * bars].reshape(bars, 16).any(1).all()
        ):
            continue
        dist = ds[k][left : left + bars].ravel()
        body = dist[: n // 4]
        # Let each closing fill survive when its onset or timbre departs from the body.
        end_beats = max(2, tail // 4)
        contrast = float(dist[-end_beats:].mean() - dist[:-end_beats].mean())
        if tail:
            end1, end2 = z[a + n : a + 16 * bars], z[b + n : b + 16 * bars]
            if np.array_equal(
                np.minimum(end1, 1), np.minimum(end2, 1)
            ) and np.array_equal(end1 % 2, end2 % 2):
                continue
        if body.mean() > 1.21:
            continue
        out = z.copy()
        out[a : a + n], out[b : b + n] = u, v
        edits = np.flatnonzero(out != z)
        flip = edits[h[edits] != (out[edits] > 0)]
        tint = edits[h[edits] & (out[edits] > 0)]
        if len(flip) > min(7, bars * 3) or len(tint) > 4 * bars:
            continue
        if not (
            out[a : a + 16 * bars].reshape(bars, 16).any(1).all()
            and out[b : b + 16 * bars].reshape(bars, 16).any(1).all()
        ):
            continue
        risk = np.where(h[flip], p[flip] - center, center - p[flip])
        loss = (1 - 2 * (z[tint] % 2)) * odds[tint]
        if len(flip) and not legal(out, h, keep, bpm):
            continue
        # Reward agreement in the rest of the musical block for a single-bar fallback.
        neighbor = ds[k][left // 2 * 2 : left // 2 * 2 + 2].mean()
        support = float(body.mean() - neighbor) if bars == 1 else 0.0
        # A motif of period k should fit better than competing shorter periods
        # over the same span. This distinguishes actual recurrence from a drone.
        other = min(
            ds[period][left : right + bars - period].mean()
            for period in ds
            if period < k
        )
        salience = 1.0 - float(body.mean()) / max(0.01, float(other))
        choices.append(
            Move(
                tuple(edits.tolist()),
                tuple(out[edits].tolist()),
                left,
                right,
                bars,
                tail,
                float(body.mean()),
                float(body.max()),
                float(risk.max(initial=0)),
                float(risk.sum() + 0.05 * loss.sum()),
                len(flip),
                len(tint),
                bool((u % 2 == v % 2).all()),
                contrast,
                support,
                salience,
            )
        )
    return z, keep, float(bpm), choices


def apply(
    packet,
    *,
    limit,
    risk,
    ending,
    extra,
    cadence,
    budget=6,
    report=None,
    phrase_first=False,
    reserve=0,
    local_limit=0.0,
    period=0.0,
):
    """Choose compatible whole units, leave fills and all protected attacks untouched."""
    z, keep, bpm, choices = packet
    h = z > 0
    ordered = []
    for j, m in enumerate(choices):
        if m.risk > risk:
            continue
        # Similar average alone is insufficient when a contrasting local accent is present.
        if m.peak > 1.95 or (not m.tail and m.contrast > ending):
            continue
        score = (
            m.distance
            - 0.16 * m.support
            + 0.035 * m.flips / m.bars
            + 0.012 * m.colors / m.bars
            + 0.32 * m.debt / m.bars
            + 0.045 * (not m.whole)
        )
        if m.tail:
            score += 0.035 - 0.13 * np.clip(m.contrast, -0.2, 0.6)
        if period:
            # Do not manufacture a long loop from uniform accompaniment.
            if m.bars == 4 and m.salience <= 0 and adjacent(h) >= 14:
                continue
            score -= period * np.clip(m.salience, -0.5, 0.5)
        if score > limit - (local_limit if m.bars == 1 else 0.0):
            continue
        # Prefer a whole block to disconnected changes, unless the music or the
        # candidate colors suggest a change of direction in the last beat or two.
        rank = score - 0.14 * m.bars - 0.075 * m.whole
        if m.tail:
            rank += 0.007 * m.tail - cadence * (m.contrast + 0.24)
        if phrase_first:
            rank -= 0.20 * (m.bars - 1)
        ordered.append((rank, j, m))
    now = z.copy()
    used = set()
    original = adjacent(h)
    # No extra same-beat echoes when the adjacent bars already share half the beats.
    allowance = min(extra, max(0, 14 - original))
    old_loops = [loops(q) for q in (h, np.where(h, 2 - z % 2, 0), z)]
    flips = changes = count = 0
    for _, _, m in sorted(ordered):
        region = set(range(m.left, m.left + m.bars)) | set(
            range(m.right, m.right + m.bars)
        )
        if (
            used & region
            or flips + m.flips > budget
            or changes + m.colors > 10
            or count >= 3
        ):
            continue
        out = now.copy()
        out[list(m.indices)] = m.symbols
        hits = out > 0
        if m.flips:
            if not legal(out, h, keep, bpm):
                continue
            # When a multi-bar phrase is internally diverse, allow modest headroom
            # for matching it, still capped at 12 of 28 adjacent beats for this exception.
            room = original + allowance
            if m.bars > 1 and m.distance < 0.85:
                room = max(room, min(12, original + reserve))
            if (
                period
                and m.bars == m.right - m.left
                and m.salience >= 0.25
                and m.distance < 0.8
            ):
                # A distinctly periodic phrase may introduce one extra repeated beat.
                room = max(room, original + 1)
            if adjacent(hits) > room:
                continue
        variants = (hits, np.where(hits, 2 - out % 2, 0), out)
        if any((loops(q) & ~prior).any() for q, prior in zip(variants, old_loops)):
            continue
        used.update(region)
        count += 1
        now = out
        flips += m.flips
        changes += m.colors
        if report is not None:
            report.append(m)
    grid = np.zeros(384, np.int8)
    grid[::3] = now
    return grid
