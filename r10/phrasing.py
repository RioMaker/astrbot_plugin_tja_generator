"""Use independent Mel support for phrase reuse, endings and density repair."""

from dataclasses import dataclass, replace

import numpy as np

from .echo import Move, adjacent, apply, barriers, legal, propose
from .palette import forward


def blind(net, frames, condition):
    # Keep all 48 positions per bar unknown, including off-grid slots. Setting
    # off-grid slots to silence here strongly biases the joint network to hits.
    c = np.asarray(condition, np.float32).reshape(29).copy()
    c[21:] = -1
    scores = forward(net.session, frames, c, np.full(384, 5, np.int64))[::3]
    margin = np.logaddexp.reduce(scores[:, 1:], axis=1) - scores[:, 0]
    blue = np.logaddexp(scores[:, 2], scores[:, 4]) - np.logaddexp(
        scores[:, 1], scores[:, 3]
    )
    return np.stack([margin, blue])


def evidence(prob, probe):
    p = np.asarray(prob, float).reshape(384)[::3]
    q = 1.0 / (1.0 + np.exp(-np.clip(probe[0].astype(float) / 3.0, -16.0, 16.0)))
    return 0.55 * p + 0.45 * q


def correlation(a, b):
    x = a.reshape(len(a), -1)
    y = b.reshape(len(b), -1)
    x = x - x.mean(1, keepdims=True)
    y = y - y.mean(1, keepdims=True)
    den = np.sqrt((x * x).sum(1) * (y * y).sum(1))
    return np.clip((x * y).sum(1) / np.maximum(den, 1.0e-8), -1.0, 1.0)


def beat_distance(frames, q, lag):
    """Compare the contour within each beat, robust to changes in overall gain."""
    shift = lag * 4
    spec = frames.reshape(32, 12, 255)
    x = q.reshape(32, 4)
    delta = np.abs(x[:-shift] - x[shift:])

    def corr(start, end):
        return correlation(spec[:-shift, :, start:end], spec[shift:, :, start:end])

    return (
        0.34 * delta.mean(1) / 0.085
        + 0.12 * delta.max(1) / 0.22
        + 0.30 * (1.0 - corr(85, 165)) / 0.55
        + 0.17 * (1.0 - corr(165, 168)) / 0.32
        + 0.07 * (1.0 - corr(168, 169)) / 0.35
    )


@dataclass(frozen=True)
class Evidence:
    move: Move
    cost: float
    loss: float
    fill: float
    ending: float
    contrast: float
    stable: float


def analyze(packet, frames, q):
    z, _, _, choices = packet
    beats = {
        k: beat_distance(frames, q, k) for k in {m.right - m.left for m in choices}
    }
    entries = []
    for m in choices:
        lag = m.right - m.left
        start = m.left * 4
        seg = beats[lag][start : start + m.bars * 4]
        length = len(seg) - m.tail // 4
        body = seg[:length]
        # Check the weakest bar as well as the overall match so one similar
        # measure does not authorize copying a different second measure.
        worst = max(seg[j : min(length, j + 4)].mean() for j in range(0, length, 4))
        cost = 0.50 * float(body.mean()) + 0.25 * float(worst) + 0.25 * m.distance
        indices = np.array(m.indices)
        deleted = indices[np.array(m.symbols) == 0]
        added = indices[z[indices] == 0]
        loss = float(q[deleted].max(initial=0.0))
        fill = float(q[added].min(initial=1.0))
        # Compare the final one or two beats, or the final bar of a four-bar unit.
        # A fill is considered only if there really are differing attacks or colors.
        tail = m.tail // 4 if m.tail else min(2, len(seg) // 2)
        end = seg[-tail:]
        head = seg[:-tail]
        ending = float(0.65 * end.mean() + 0.35 * end.max())
        contrast = ending - float(head.mean())
        stable = float(body.mean())
        entries.append(Evidence(m, cost, loss, fill, ending, contrast, stable))
    return entries


def prepare(
    base, prob, frames, eligible, blue, bpm, probe, recipe, mix=0.0, center=0.37
):
    q = evidence(prob, probe)
    guided = np.array(prob, dtype=float, copy=True).reshape(384)
    guided[::3] += mix * (q - guided[::3])
    packet = propose(
        base,
        guided,
        frames,
        eligible,
        blue,
        bpm,
        **dict(recipe["preparation"], center=center),
    )
    entries = analyze(packet, np.asarray(frames, float), q)
    return packet, entries, q


def select(context, recipe, gate, cadence=None, report=None):
    """Re-rank only valid moves. Use the previous exact edit, loop and playability guards."""
    packet, entries, _ = context
    if gate is None:
        return apply(packet, report=report, **recipe["selection"])
    allowed = []
    for e in entries:
        m = e.move
        # A phrase with a distinctive period can tolerate more variation in timbre.
        # Never trade away an attack independently supported by both models.
        support = min(0.5, max(-0.3, m.salience - 0.2))
        if (
            e.loss > gate["protect"]
            or e.fill < gate["min_add"]
            or e.cost > gate["limit"] + 0.18 * support
        ):
            continue
        adjustment = gate["blend"] * (e.cost - m.distance - 0.12)
        if cadence and m.bars >= 2:
            if m.tail:
                if e.ending < cadence["floor"] or e.contrast < cadence["gap"]:
                    continue
                adjustment -= cadence["bonus"] * min(0.65, max(-0.5, e.contrast))
            elif e.contrast > cadence["veto"] and e.ending > 1.0:
                continue
        allowed.append(replace(m, distance=float(m.distance + adjustment)))
    return apply((*packet[:3], allowed), report=report, **recipe["selection"])


@dataclass
class Choices:
    base: np.ndarray
    keep: np.ndarray
    bpm: float
    active: int
    candidates: list


def echoes(h):
    v = h.reshape(8, 16)
    return np.concatenate(
        [((v[:-k] == v[k:]).all(1) & v[:-k].any(1)) for k in (1, 2, 4)]
    )


def locked(z, moves):
    protection, _, keep = barriers(z)
    for m in moves:
        for i in (m.left, m.right):
            protection[16 * i : 16 * (i + m.bars)] = True
    # Preserve any shared phrase body including both existing endings, even
    # when it was already present and the decoder did not need to act on it.
    h = z > 0
    for k in (2, 4):
        for i in range(0, 9 - 2 * k, k):
            j = i + k
            n = 16 * k - (8 if k == 2 else 16)
            if h[i * 16 : i * 16 + n].any() and np.array_equal(
                h[i * 16 : i * 16 + n], h[j * 16 : j * 16 + n]
            ):
                protection[i * 16 : (j + k) * 16] = True
    return protection, keep


def options(before, moves, prob, eligible, bpm, q, probe, constant=8.0):
    z = np.asarray(before)[::3].copy()
    occupied = z > 0
    pin, keep = locked(z, moves)
    live = np.asarray(eligible).reshape(384)[::3].astype(bool)
    p = np.asarray(prob).reshape(384)[::3] * live
    bar = occupied.reshape(8, 16).sum(1)
    # A local excess is measured against the expected attacks from both
    # networks. Damp the correction if they already predict a busy bar.
    expected = (0.7 * p + 0.3 * q * live).reshape(8, 16).sum(1)
    excess = bar - expected
    pressure = np.clip(0.32 * excess + 0.055 * excess.sum(), -1.0, 1.0)
    pitch = np.tile([0.03, -0.03, 0.0, -0.03], 32)
    score = q + pitch
    available = ~pin & live & np.repeat(bar > 0, 16)
    candidates = []
    shape = p.reshape(8, 16)
    similarity = abs(shape[:, None, :] - shape[None, :, :]).mean(2)
    np.fill_diagonal(similarity, np.inf)
    nearest = similarity.argmin(1)
    codes = echoes(occupied)
    count = adjacent(occupied)
    for j in np.flatnonzero(
        available & np.where(occupied, score < 0.57, score > 0.425)
    ):
        i = j // 16
        if occupied[j] and bar[i] <= 1:
            continue
        note = 0 if occupied[j] else 1 + int(probe[1, j] > 0.0)
        x = z.copy()
        x[j] = note
        if not legal(x, occupied, keep, bpm) or not np.array_equal(
            codes, echoes(x > 0)
        ):
            continue
        impact = adjacent(x > 0) - count
        if impact > 0 and (impact > 1 or count >= 13):
            continue
        partner = q[nearest[i] * 16 + j % 16]
        other = (q[j % 16 :: 16].sum() - q[j]) / 7.0
        support = 0.65 * partner + 0.35 * other - 0.5
        # Difficulty can justify additional subdivisions. A recurring
        # attack at the same phase protects a weak hit from deletion.
        level = np.clip((float(constant) - 8.0) / 2.0, -1.0, 1.0)
        hint = (p[j] - q[j]) * 0.25 + 0.09 * level if note else 0.30 * support
        hint -= 0.065 * (j % 2)
        candidates.append(
            (
                int(j),
                int(note),
                float(score[j]),
                float(pressure[i]),
                int(impact),
                float(hint),
            )
        )
    return Choices(z, keep, float(bpm), count, candidates)


def correct(work, drop, add, local, repeat, maximum=2, report=None, contextual=0.0):
    z = work.base.copy()
    order = []
    for j, note, strength, surplus, impact, hint in work.candidates:
        s = strength - local * surplus + contextual * hint
        margin = (s - add if note else drop - s) - repeat * impact
        if margin > 0:
            order.append((-margin, j, note))
    selected = set()
    for _, j, note in sorted(order):
        if j // 16 in selected:
            continue
        x = z.copy()
        x[j] = note
        if selected and (
            not legal(x, work.base > 0, work.keep, work.bpm)
            or not np.array_equal(echoes(x > 0), echoes(work.base > 0))
            or adjacent(x > 0) > work.active + 1
        ):
            continue
        z = x
        selected.add(j // 16)
        if report is not None:
            report.append((j * 3, note))
        if len(selected) == maximum:
            break
    out = np.zeros(384, np.int8)
    out[::3] = z
    return out


def prepare_tint(previous, corrected, moves, blue, probe):
    v = previous[::3]
    w = corrected[::3]
    changed = (v != w).reshape(8, 16).any(1)
    if not changed.any():
        return corrected, None
    pin, _ = locked(w, moves)
    available = (w > 0) & (w < 3) & ~pin
    earlier = (v > 0) & (v % 2 != w % 2)
    local = np.repeat(changed, 16)
    near = np.repeat(
        changed | np.r_[False, changed[:-1]] | np.r_[changed[1:], False], 16
    )
    opposite = 2 * (w % 2).astype(float) - 1.0
    return corrected, (
        available,
        earlier,
        local,
        near,
        opposite * blue[::3],
        opposite * probe[1],
    )


def tint(prepared, weight, threshold, area, maximum=2, report=None):
    base, evidence = prepared
    if evidence is None:
        return base
    available, earlier, local, near, gru, mel = evidence
    context = {"bar": local, "near": near, "window": True, "previous": False}[area]
    support = gru + weight * mel
    # A prior color is one vote, never sufficient by itself. No propagation
    # across locked phrases. Keep edits sparse and separate in time.
    eligible = available & (
        (earlier & (support > 0)) | (context & (support > threshold))
    )
    score = support + threshold * earlier
    ids = np.flatnonzero(eligible)
    out = base.copy()
    used = set()
    for j in ids[np.argsort(-score[ids], kind="stable")]:
        if j // 16 in used:
            continue
        out[3 * j] = 3 - out[3 * j]
        if report is not None:
            report.append(int(3 * j))
        used.add(j // 16)
        if len(used) == maximum:
            break
    return out
