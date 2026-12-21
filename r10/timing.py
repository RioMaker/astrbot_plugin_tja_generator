"""Score weak attacks, preserving whole repeats and strong musical onsets."""

import numpy as np


def _neighbor(x, offset):
    # No wraparound between a window's last and first bar.
    y = np.roll(x, offset, axis=1)
    y[:, 0 if offset > 0 else -1] = 0
    return y


def vary(
    hits,
    prob,
    eligible,
    *,
    floor=0.4,
    center=0.46,
    slack=0.0,
    max_edits=4,
    protect=0.0,
    join=None,
):
    """At most one flip per beat. Rank by audio evidence with downbeat/weak-tick safeguards."""
    shape = hits.shape
    h = (np.asarray(hits).reshape(-1, 384)[:, ::3] > 0).reshape(-1, 8, 4, 4)
    a = h.copy()
    n = len(a)
    batch = np.arange(n)
    p = np.asarray(prob).reshape(-1, 384)[:, ::3].reshape(n, 8, 4, 4)
    live = np.asarray(eligible).reshape(-1, 384)[:, ::3].reshape(n, 8, 4, 4)
    bars = a.any((2, 3))
    gap = (a[:, 1:] != a[:, :-1]).sum((2, 3))
    frozen = np.zeros((n, 8), bool)
    frozen[:, 1:] |= gap == 0
    frozen[:, :-1] |= gap == 0
    # Optionally complete one nearly identical pair, but only when the local prediction
    # conflicts with the acoustic evidence and flipping does not break any old echo.
    if join is not None:
        single = np.zeros_like(a)
        for shift in (1, -1):
            other = _neighbor(a, shift)
            diff = other != a
            single |= (
                diff
                & (diff.sum((2, 3), keepdims=True) == 1)
                & _neighbor(bars, shift)[:, :, None, None]
            )
        possible = single & live & ~frozen[:, :, None, None] & bars[:, :, None, None]
        score = np.where(possible, np.where(a, 0.5 - p, p - 0.5), -10.0).reshape(n, -1)
        pick = score.argmax(1)
        mask = score[batch, pick] >= join
        a.reshape(n, -1)[batch[mask], pick[mask]] ^= True
        same = (a[:, 1:] == a[:, :-1]).all((2, 3))
        frozen[:, 1:] |= same
        frozen[:, :-1] |= same
    shifts = np.array([8, 4, 2, 1], np.int16)
    used = np.zeros((n, 8, 4), bool)
    for _ in range(max_edits):
        code = (a * shifts).sum(3)
        active = code > 0
        prev = _neighbor(code, 1)
        nxt = _neighbor(code, -1)
        count = ((code == prev) & active).sum((1, 2))
        denom = ((active[:, 1:]) | (active[:, :-1])).sum((1, 2))
        # Do not force sparse/non-repetitive windows to hit a global percentage.
        budget = count - np.floor(denom * floor + 0.5).astype(int)
        if not (budget > 0).any():
            break
        mult = (code == prev).astype(int) + (code == nxt)
        permitted = (
            active
            & ~frozen[:, :, None]
            & ~used
            & (mult > 0)
            & (mult <= budget[:, None, None])
        )
        alternatives = code[:, :, :, None] ^ shifts
        no_new = (alternatives == 0) | (
            (alternatives != prev[:, :, :, None]) & (alternatives != nxt[:, :, :, None])
        )
        keep_bar = (alternatives != 0) | (active.sum(2)[:, :, None, None] > 1)
        # Don't orphan an offbeat 16th or insert an isolated weak hit.
        flat = a.reshape(n, 128)
        left = np.pad(flat, ((0, 0), (2, 0)))[:, :128]
        right = np.pad(flat, ((0, 0), (0, 2)))[:, 2:]
        near = np.pad(flat, ((0, 0), (1, 1)))
        before, after = near[:, :128], near[:, 2:]
        weak = np.arange(128) % 2 == 1
        orphan = ((~flat) & weak & ~(before | after)) | (
            flat & ~weak & ((before & ~left) | (after & ~right))
        )
        ok = (
            permitted[:, :, :, None]
            & live
            & no_new
            & keep_bar
            & ~orphan.reshape(a.shape)
        )
        strength = np.where(a, center - p, p - center)
        strength[:, :, 0, :] -= protect
        strength[:, :, :, 0] -= protect * 0.5
        score = np.where(ok, strength, -10.0).reshape(n, -1)
        pick = score.argmax(1)
        take = score[batch, pick] >= -slack
        if not take.any():
            break
        a.reshape(n, -1)[batch[take], pick[take]] ^= True
        used.reshape(n, -1)[batch[take], pick[take] // 4] = True
    if not np.array_equal(bars, a.any((2, 3))) or (a & ~live).any():
        raise ValueError("invalid bar edit")
    if np.any((gap == 0) & (a[:, 1:] != a[:, :-1]).any((2, 3))):
        raise ValueError("whole-bar copy broken")
    out = np.zeros((n, 384), bool)
    out[:, ::3] = a.reshape(n, 128)
    return out.reshape(shape)


def _context(edges):
    padded = np.pad(edges, ((0, 0), (1, 1)), mode="edge")
    return 0.5 * edges + 0.25 * (padded[:, :-2] + padded[:, 2:])


def features(prob, frames, eligible, constant):
    """Phrase continuity, shape (windows, 7 boundaries, 4 beats). No chart targets."""
    p = np.asarray(prob, dtype=np.float64).reshape(-1, 384)[:, ::3].reshape(-1, 8, 4, 4)
    live = (
        np.asarray(eligible, dtype=bool).reshape(-1, 384)[:, ::3].reshape(-1, 8, 4, 4)
    )
    p = p * live
    x = np.asarray(frames).reshape(-1, 8, 4, 12, 255)
    before, after = p[:, :-1], p[:, 1:]
    # Probability that a shared uniform draw yields identical Bernoulli decisions,
    # conditioned on at least one active hit. Used as a similarity (not a calibrated rate).
    silent = (1.0 - np.maximum(before, after)).prod(3)
    joint = np.clip((1.0 - np.abs(before - after)).prod(3) - silent, 0.0, 1.0)
    same = joint / np.maximum(1.0 - silent, 1e-8)
    boundary = joint.sum(2) / np.maximum((1.0 - silent).sum(2), 1e-8)
    echo = joint.sum((1, 2)) / np.maximum((1.0 - silent).sum((1, 2)), 1e-8)

    # Middle 85-D slice of each 255-D frame. Include onset and energy changes.
    def diff(left, right):
        a = x[..., left:right].astype(np.float64)
        return np.abs(a[:, 1:] - a[:, :-1]).mean((3, 4))

    flux = diff(165, 168)
    rms = diff(168, 169)
    mel = diff(85, 165)
    novelty = (
        0.4 * np.clip((flux - 0.53) / 0.26, -1.5, 1.5)
        + 0.35 * np.clip((rms - 0.17) / 0.15, -1.5, 1.5)
        + 0.25 * np.clip((mel - 0.68) / 0.27, -1.5, 1.5)
    )
    supports = (live[:, :-1] & live[:, 1:]).all(-1)
    beat = (
        0.50 * (same - 0.59)
        + 0.25 * (boundary[:, :, None] - 0.59)
        + 0.25 * (_context(boundary)[:, :, None] - 0.59)
    )
    adjacency = np.clip(beat - 0.12 * novelty, -0.75, 0.60)
    density = p.mean((1, 2, 3))
    return {
        "p": p,
        "live": live,
        "continuity": echo,
        "novelty": novelty.mean((1, 2)),
        "affinity": adjacency,
        "density": density,
        "constant": np.asarray(constant, dtype=float).reshape(-1),
        "usable": supports,
    }


def target(feat, *, level, dependence, energy, difficulty, density):
    x = (
        level
        + dependence * (feat["continuity"] - 0.59)
        - energy * feat["novelty"]
        - difficulty * np.clip(feat["constant"] - 8.0, -2.5, 2.5)
        + density * (feat["density"] - 0.46)
    )
    return np.clip(x, 0.18, 0.63)


def adapt(
    previous,
    feat,
    *,
    goal,
    pull=0.65,
    slack=0.1,
    local=0.16,
    max_edits=3,
    center=0.415,
    deadband=0.02,
    restore=0.0,
):
    """Keep whole repetitions intact. Allow both selective reconciliation and variation."""
    original = previous.shape
    a = (np.asarray(previous).reshape(-1, 384)[:, ::3] > 0).reshape(-1, 8, 4, 4)
    n = len(a)
    p, live = feat["p"], feat["live"]
    if a.shape != p.shape or (a & ~live).any():
        raise ValueError("bad pulse mask")
    init = a.copy()
    filled = a.any((2, 3))
    codebits = np.array([8, 4, 2, 1], np.int16)
    row = np.arange(n)
    aim = target(feat, **goal)

    def stats(c):
        keep = (c[:, 1:] != 0) | (c[:, :-1] != 0)
        pair = (c[:, 1:] == c[:, :-1]) & keep
        return pair.sum((1, 2)), keep.sum((1, 2))

    num, den = stats((a * codebits).sum(-1))
    rate = num / np.maximum(den, 1)
    gap = aim - rate
    # Small changes within the tolerance leave the window alone. Rates remain free within it.
    limit = rate + pull * np.sign(gap) * np.maximum(np.abs(gap) - deadband, 0.0)
    used = np.zeros((n, 8, 4), bool)
    protected = (a[:, 1:] == a[:, :-1]).all((2, 3))
    for _ in range(max_edits):
        code = (a * codebits).sum(3)
        total, div = stats(code)
        now = total / np.maximum(div, 1)
        exact = (code[:, 1:] == code[:, :-1]).all(2)
        freeze = np.zeros((n, 8), bool)
        freeze[:, 1:] |= exact
        freeze[:, :-1] |= exact
        old = code[:, :, :, None]
        new = old ^ codebits
        # Evaluate every candidate single flip on both adjacent boundaries.
        up = np.zeros_like(a, np.int8)
        down = np.zeros_like(a, np.int8)
        dd = np.zeros_like(a, np.int8)
        sim = np.zeros_like(a, dtype=float)
        safe = np.ones_like(a)
        for here, there in (
            (slice(1, None), slice(None, -1)),
            (slice(None, -1), slice(1, None)),
        ):
            near = old[:, there]
            q0, q1 = old[:, here], new[:, here]
            gain = (q1 == near) & (near > 0)
            loss = (q0 == near) & (near > 0)
            up[:, here] += gain
            down[:, here] += loss
            dd[:, here] += ((q1 > 0) | (near > 0)).astype(np.int8) - (
                (q0 > 0) | (near > 0)
            )
            sim[:, here] += (gain.astype(int) - loss) * feat["affinity"][:, :, :, None]
            safe[:, here] &= feat["usable"][:, :, :, None] | ~(gain | loss)
        delta = up - down
        newrate = (total[:, None, None, None] + delta) / np.maximum(
            1, div[:, None, None, None] + dd
        )
        progress = abs(now - limit)[:, None, None, None] - abs(
            newrate - limit[:, None, None, None]
        )
        ok = (progress > 1.0e-9) & ((up == 0) ^ (down == 0)) & safe
        ok &= (
            live
            & ~freeze[:, :, None, None]
            & ~used[:, :, :, None]
            & filled[:, :, None, None]
        )
        ok &= (new != 0) | ((code > 0).sum(-1)[:, :, None, None] > 1)
        flat = a.reshape(n, -1)
        pad = np.pad(flat, ((0, 0), (2, 2)))
        weak = np.arange(128) % 2 == 1
        left, right = pad[:, 1:-3], pad[:, 3:-1]
        orphan = (~flat & weak & ~(left | right)) | (
            flat & ~weak & ((left & ~pad[:, :-4]) | (right & ~pad[:, 4:]))
        )
        ok &= ~orphan.reshape(a.shape)
        strength = np.where(a, center - p, p - center)
        # Never overturn a confident attack or silence, even under strong repetition pressure.
        ok &= strength >= -0.20
        strength += local * sim / np.maximum(1, np.abs(delta))
        strength -= 0.03 * ((np.arange(4) == 0)[None, None, :, None])
        strength -= 0.02 * ((np.arange(4) == 0)[None, None, None, :])
        strength += restore * (up > 0)
        score = np.where(ok, strength + 0.12 * progress, -10.0).reshape(n, -1)
        pos = score.argmax(1)
        select = score[row, pos] >= -slack
        if not select.any():
            break
        a.reshape(n, -1)[row[select], pos[select]] ^= True
        used.reshape(n, -1)[row[select], pos[select] // 4] = True
    if not np.array_equal(filled, a.any((2, 3))) or (a & ~live).any():
        raise ValueError("invalid edit")
    for side in (slice(None, -1), slice(1, None)):
        if not np.array_equal(a[:, side][protected], init[:, side][protected]):
            raise ValueError("changed protected bar")
    out = np.zeros((n, 384), bool)
    out[:, ::3] = a.reshape(n, -1)
    return out.reshape(original)


def events(previous, feat):
    z = (np.asarray(previous).reshape(-1, 384)[:, ::3] > 0).reshape(-1, 8, 4, 4)
    n = len(z)
    if z.shape != feat["p"].shape or np.any(z & ~feat["live"]):
        raise ValueError("invalid prediction")
    bit = np.array([8, 4, 2, 1], np.int16)
    codes = (z * bit).sum(3)
    active = codes != 0
    same = codes[:, 1:] == codes[:, :-1]
    whole = same.all(2)
    protected = np.pad(whole, ((0, 0), (1, 0))) | np.pad(whole, ((0, 0), (0, 1)))
    triple = np.pad(whole[:, :-1] & whole[:, 1:], ((0, 0), (1, 1)))
    denom = (active[:, 1:] | active[:, :-1]).sum((1, 2))
    count = (same & active[:, 1:]).sum((1, 2))
    rate = count / np.maximum(1, denom)
    cur = codes[:, :, :, None]
    nxt = cur ^ bit
    losses = np.zeros_like(z, np.int8)
    gains = np.zeros_like(z, np.int8)
    valid = feat["live"].copy() & active.any(2)[:, :, None, None]
    for here, near in (
        (slice(1, None), slice(None, -1)),
        (slice(None, -1), slice(1, None)),
    ):
        lost = (cur[:, here] == cur[:, near]) & (cur[:, near] != 0)
        won = (nxt[:, here] == cur[:, near]) & (cur[:, near] != 0)
        losses[:, here] += lost
        gains[:, here] += won
        valid[:, here] &= feat["usable"][:, :, :, None] | ~(lost | won)
    # Never strand a 16th note, turn a rest into a new phrase or empty an existing bar.
    flat = z.reshape(n, 128)
    pad = np.pad(flat, ((0, 0), (2, 2)))
    left, right = pad[:, 1:-3], pad[:, 3:-1]
    weak = np.arange(128) % 2 == 1
    orphan = (~flat & weak & ~(left | right)) | (
        flat & ~weak & ((left & ~pad[:, :-4]) | (right & ~pad[:, 4:]))
    )
    valid &= ~orphan.reshape(z.shape)
    valid &= (nxt != 0) | (active.sum(2)[:, :, None, None] > 1)
    # A copy recurring three or more times can also occur in a two-bar cycle.
    cycle = (
        (codes[:, :, None, :] == codes[:, None, :, :]).all(3).sum(2) >= 3
    ) & protected
    valid &= ~(protected & ~cycle)[:, :, None, None]
    p = feat["p"]
    # In a long loop consider weaker but audible subdivisions. Keep strong attacks intact.
    valid &= np.where(z, p <= 0.56, p >= 0.12)
    # R8 often assigns a uniform pair of eighths when several patterns are plausible.
    common = (cur == 10).astype(float) - (nxt == 10).astype(float)
    rest = (nxt == 0).astype(float) - (cur == 0).astype(float)
    strong = (
        0.022 * (np.arange(4) == 0)[None, None, None, :]
        + 0.018 * (np.arange(4) == 0)[None, None, :, None]
    )
    # Interpolate local preference. A high-continuity dense run should keep more repeats.
    cont = np.clip((feat["continuity"] - 0.60) / 0.10, 0, 1)
    dense = np.clip((feat["density"] - 0.48) / 0.10, 0, 1)
    return {
        "shape": previous.shape,
        "base": z,
        "p": p,
        "valid": valid,
        "common": common,
        "rest": rest,
        "triple": triple,
        "cycle": cycle,
        "loss": losses - gains,
        "protect": strong,
        "rate": rate,
        "den": denom,
        "cont": cont,
        "dense": dense,
        "codes": cur,
        "nxt": nxt,
    }


def correct(
    evt,
    *,
    cap=0.43,
    pressure=0.12,
    eighth=0.08,
    cost=0.12,
    center=0.405,
    silence=0.04,
    dense_guard=0.8,
    max_edits=4,
    bridge=False,
    fill=0.0,
    join=0.0,
    quiet=0.0,
    loop=0.16,
    release=False,
    guard=0.0,
):
    z = evt["base"]
    n = len(z)
    valid = evt["valid"].copy()
    if not bridge:
        valid &= ~evt["triple"][:, :, None, None]
    if not release:
        valid &= ~(evt["cycle"] & ~evt["triple"])[:, :, None, None]

    def expand(x):
        return x[:, None, None, None]

    sparse = 1.0 - dense_guard * evt["dense"]
    high = evt["cont"]
    valid &= (evt["loss"] >= 0) | expand(evt["rate"] < join)
    valid &= (
        z
        | (evt["p"] >= 0.235)
        | ((evt["loss"] > 0) & expand((high > 0.5) & (evt["rate"] > 0.48)))
    )
    valid &= z | (evt["p"] >= loop)
    valid &= ~evt["cycle"][:, :, None, None] | expand(
        (high > 0.5) & (evt["rate"] > 0.48)
    )
    overflow = evt["rate"] - cap - 0.06 * evt["dense"]
    demand = np.clip(overflow / 0.14, 0.0, 1.0) * (0.15 + 0.85 * high) * sparse
    # Avoid turning acoustic clean-up into more uniform eighths. Protect the backbeat.
    quality = np.where(z, center - evt["p"], evt["p"] - center) - evt["protect"]
    gain = evt["loss"]
    valid &= (gain <= 0) | expand(evt["rate"] >= guard)
    eighth_score = evt["common"] * eighth
    score = quality + eighth_score + silence * evt["rest"] + fill * (evt["nxt"] == 15)
    score -= 0.03 * (evt["triple"][:, :, None, None])
    ceiling = expand(np.maximum(0.0, np.floor(overflow * evt["den"] + 0.5)))
    impact = np.clip(gain, -1, 1) * pressure * expand(demand)
    # First priority is to avoid creating new echoes in an over-repeated passage.
    payment = np.where(gain > ceiling, 0.0, impact)
    score += payment
    score -= 0.055 * (gain > 0) * expand(np.clip((0.39 - evt["rate"]) / 0.10, 0.0, 1.0))
    score -= 0.055 * (gain < 0) * expand(np.clip((evt["rate"] - 0.41) / 0.12, 0.0, 1.0))
    # Allow cleanup of very weak 16ths outside loops. Never increase an overfull loop.
    clean = z & (evt["p"] < quiet) & (evt["nxt"] == 10) & expand(evt["rate"] < 0.43)
    score = np.where(clean, np.maximum(quality - 0.03, score), score)
    score = np.where(valid, score - cost, -10.0).reshape(n, 128)
    result = z.copy().reshape(n, 128)
    row = np.arange(n)
    beats = np.arange(128) // 4
    bars = beats // 4
    spent = np.zeros(n, int)
    for _ in range(max_edits):
        pick = score.argmax(1)
        live = score[row, pick] > 0
        if not live.any():
            break
        subset = row[live]
        result[subset, pick[live]] ^= True
        before = spent.copy()
        spent += np.where(live, gain.reshape(n, -1)[row, pick], 0)
        # One edit per bar. Keep edits on immediately adjacent beats independent.
        close = (bars == bars[pick, None]) | (np.abs(beats - beats[pick, None]) <= 1)
        # If a shared position changed, do not change its other copy as well.
        close |= np.abs(beats - beats[pick, None]) == 4
        score[close] = -10.0
        paid = ceiling.reshape(n, 1)
        g = gain.reshape(n, 128)
        score -= np.where(
            (g + spent[:, None] > paid) & (g + before[:, None] <= paid) & (g > 0),
            payment.reshape(n, 128),
            0.0,
        )
    output = np.zeros((n, 384), bool)
    output[:, ::3] = result
    return output.reshape(evt["shape"])
