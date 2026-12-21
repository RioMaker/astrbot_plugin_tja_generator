"""Fuse Audio8-M margins with R8 history, burst priors and a run-level color model."""

import numpy as np

from .. import coloring


def forward(session, frames, cond, tokens):
    (out,) = session.run(
        ["logits"],
        {
            "audio_frames": np.asarray(frames, np.float32).reshape(1, 384, 255),
            "cond": np.asarray(cond, np.float32).reshape(1, 29),
            "chart_tokens": np.asarray(tokens, np.int64).reshape(1, 384),
        },
    )
    return out[0]


def playable(hits, bpm):
    """Keep big notes away from sixteenths and intervals shorter than 105 ms."""
    pos = np.flatnonzero(hits)
    d = np.diff(pos, prepend=-384, append=768)
    g = np.minimum(d[1:], d[:-1])
    valid = np.zeros(384, bool)
    valid[pos] = (g > 3) & (g * 5.0 / bpm >= 0.105)
    return valid


def margins(z):
    """Independent margins for blue vs red and big vs small, excluding rest."""
    return (
        np.logaddexp(z[..., 2], z[..., 4]) - np.logaddexp(z[..., 1], z[..., 3]),
        np.logaddexp(z[..., 3], z[..., 4]) - np.logaddexp(z[..., 1], z[..., 2]),
    )


def paint_one(
    skeleton,
    color_margin,
    size_margin,
    bpm,
    tables,
    *,
    grammar=4.0,
    size_threshold=-2.0,
    restraint=0.0,
    prior=0.0,
):
    active = skeleton > 0
    onset = np.flatnonzero(active)
    out = np.zeros(384, np.int8)
    if not len(onset):
        return out
    scores = np.asarray(color_margin, dtype=float).copy()
    if prior:
        scores[active] += prior * np.where(skeleton[active] % 2 == 0, 1.0, -1.0)
    out[onset] = 1 + (scores[onset] > 0).astype(np.int8)
    if grammar:
        edges = np.flatnonzero(np.diff(onset) > 3) + 1
        for pos in np.split(onset, edges):
            if len(pos) not in tables:
                continue
            bits, logp = tables[len(pos)]
            joint = bits @ scores[pos] + grammar * logp
            out[pos] = 1 + bits[np.argmax(joint)]
    rank = size_margin + restraint * (skeleton >= 3)
    big = playable(active, bpm) & (rank >= size_threshold)
    out[big] += 2
    return out


def normal(session, frames, cond, bpm, src, old, palette, tables):
    active = src > 0
    c = np.asarray(cond, np.float32).reshape(29).copy()
    c[21:] = active.reshape(8, 48).sum(1) / 16.0
    logits = forward(session, frames, c, np.where(active, 5, 0))
    color, size = margins(logits)
    args = palette.copy()
    w = args.pop("prior")
    adjusted = color + np.where(old > 0, np.where(old % 2 == 0, w, -w), 0.0)
    sub = {j: tables[j] for j in args.pop("lengths")}
    z = paint_one(src, adjusted, size, bpm, sub, **args)
    return z, color


def gru_scores(net, src, context, cond, seed):
    pos = np.flatnonzero(src)
    out = np.zeros(384, np.float32)
    if not len(pos):
        return out
    _, gru = net.r8._colors
    features = coloring.structure(pos, context[0, pos], cond[0])
    state = np.zeros((1, 5, 48), np.float32)
    previous = np.zeros((5, 1), np.int64)
    # Stratified uniforms give history diversity without drawing from any reference colors.
    rng = np.random.default_rng(int(seed) ^ 0xA89)
    u = rng.random((len(pos), 1))
    for j, t in enumerate(pos):
        raw, state = gru.run(
            None,
            {
                "features": np.broadcast_to(features[j], (5, 1, 103)),
                "previous": previous,
                "hidden": state,
            },
        )
        prob = 1.0 / (1.0 + np.exp(-np.clip(raw[:, 0], -40.0, 40.0)))
        avg = np.clip(float(prob.mean()), 0.02, 0.98)
        out[t] = np.log(avg / (1.0 - avg))
        draws = (rng.permutation(5) + u[j]) / 5.0
        previous[:, 0] = 1 + (draws < prob)
    return out


def blended(delta, logits, weight):
    return np.asarray(delta, dtype=np.float64) + weight * logits.astype(np.float64)


def chunks(z):
    """Indices of 2/3-note bursts and padded index matrix for 4+ note runs."""
    z = np.asarray(z).reshape(-1, 384)
    hits = np.flatnonzero(z)
    cuts = (np.diff(hits) != 3) | (np.diff(hits // 384) != 0)
    first = np.flatnonzero(np.r_[True, cuts]) if len(hits) else np.array([], int)
    length = np.diff(np.r_[first, len(hits)])

    def positions(n):
        return hits[first[length == n, None] + np.arange(n)]

    lengths = length[length >= 4]
    col = np.arange(lengths.max(initial=0))
    mat = hits[first[length >= 4, None] + np.minimum(col, lengths[:, None] - 1)]
    return positions(2), positions(3), mat, lengths


def word_bits(n):
    return (np.arange(1 << n)[:, None] >> np.arange(n - 1, -1, -1)) & 1


def priors(net):
    """Frozen training-set counts. Color 0 is red, color 1 is blue."""
    lm = net.r8._rhythm["color_lm"]
    four = lm["orders"][3].reshape(-1).astype(float) + 0.5
    f = four / four.sum()
    bits = word_bits(4)
    p = float((f @ bits).mean())
    # Excess whole-motif probability over independent choices of its same color mix.
    contrast = np.log(f) - np.log(np.where(bits == 1, p, 1.0 - p)).sum(1)
    exact = net.tables.copy()
    for n in (4, 6, 8):
        counts = lm["prefixes"][n][2 ** (n - 1) :].reshape(-1).astype(float) + 1.0
        exact[n] = (word_bits(n), np.log(counts / counts.sum()))
    return {"exact": exact, "contrast": contrast, "word_freq": f}


def motif_factor(tables, opt):
    bits = word_bits(4)
    transitions = np.count_nonzero(np.diff(bits, axis=1), axis=1)
    return (
        opt["lm"] * tables["contrast"]
        + opt["blue_run"] * (bits.sum(1) == 4)
        + opt["alternate"] * (transitions == 3)
    )


def dynamic(scores, lengths, motif, switch):
    """Exact max-sum dynamic program. Each state stores the previous three colors."""
    batch, width = scores.shape
    if not batch:
        return np.empty((0, 0), int)
    hist = word_bits(3)
    dp = scores[:, :3] @ hist.T + switch * np.abs(np.diff(hist, axis=1)).sum(1)
    nxt = np.arange(8)
    even = nxt // 2
    odd = even + 4
    bonus = switch * ((nxt % 2) != ((nxt // 2) % 2))
    back = []
    for i in range(3, width):
        left = dp[:, even] + motif[:8]
        right = dp[:, odd] + motif[8:]
        v = np.maximum(left, right) + bonus + scores[:, i, None] * (nxt % 2)
        dp = np.where((lengths > i)[:, None], v, dp)
        back.append(np.where(right > left, odd, even))
    state = dp.argmax(1)
    index = np.arange(batch)
    bits = np.zeros((batch, width), np.int8)
    for i in range(width - 1, 2, -1):
        bits[:, i] = state % 2
        state = np.where(lengths > i, back[i - 3][index, state], state)
    bits[:, :3] = hist[state]
    return bits


def extended(scores, lengths, motif, switch, continuation):
    """Keep the last four colors so a new four-note motif and its extension can score differently."""
    batch, width = scores.shape
    hist = word_bits(4)
    dp = scores[:, :4] @ hist.T + switch * np.abs(np.diff(hist, axis=1)).sum(1) + motif
    nxt = np.arange(16)
    even = nxt // 2
    odd = even + 8
    bonus = switch * ((nxt % 2) != ((nxt // 2) % 2)) + motif
    back = []
    for i in range(4, width):
        left = dp[:, even] + continuation[:16]
        right = dp[:, odd] + continuation[16:]
        v = np.maximum(left, right) + bonus + scores[:, i, None] * (nxt % 2)
        dp = np.where((lengths > i)[:, None], v, dp)
        back.append(np.where(right > left, odd, even))
    state = dp.argmax(1)
    index = np.arange(batch)
    bits = np.zeros((batch, width), np.int8)
    for i in range(width - 1, 3, -1):
        bits[:, i] = state % 2
        state = np.where(lengths > i, back[i - 4][index, state], state)
    bits[:, :4] = hist[state]
    return bits


def long_colors(margins, lengths, tables, opt):
    emissions = margins + opt["blue"]
    motif = motif_factor(tables, opt)
    extension = np.zeros(32)
    extension[[0, 31]] = -opt.get("solid_cost", 0.0)
    extension[[10, 21]] = opt.get("alt_extension", 0.0)
    if extension.any():
        bits = extended(emissions, lengths, motif, opt["switch"], extension)
    else:
        bits = dynamic(emissions, lengths, motif, opt["switch"])
    if opt["phrase"]:
        # For length-specific priors, jointly score all legal short motifs.
        for n in range(4, 9):
            sel = lengths == n
            if not sel.any():
                continue
            colors, lp = tables["exact"][n]
            codes = np.lib.stride_tricks.sliding_window_view(colors, 4, axis=1) @ [
                8,
                4,
                2,
                1,
            ]
            score = (
                motif[codes].sum(1)
                + opt["switch"] * np.abs(np.diff(colors, axis=1)).sum(1)
                + opt["phrase"] * lp
            )
            if n >= 5:
                five = np.lib.stride_tricks.sliding_window_view(colors, 5, axis=1) @ [
                    16,
                    8,
                    4,
                    2,
                    1,
                ]
                score += extension[five].sum(1)
            ids = (emissions[sel, :n] @ colors.T + score).argmax(1)
            bits[sel, :n] = colors[ids]
    return bits


def adjusted(delta, old, weight):
    return delta.reshape(-1).astype(np.float64) + np.where(
        old.reshape(-1) > 0, np.where(old.reshape(-1) % 2 == 0, weight, -weight), 0.0
    )


def repaint(base, old, delta, tables, opt, indices=None):
    """Optional two-note, three-note and whole long-phrase passes on the same map."""
    out = base.copy().reshape(-1)
    pairs, triples, mat, lengths = chunks(base) if indices is None else indices

    def put(idx, values):
        out[idx] = 1 + values + 2 * (out[idx] >= 3)

    if len(mat) and opt.get("long"):
        settings = opt["long"]
        raw = adjusted(delta, old, settings["weight"])[mat]
        colors = long_colors(raw, lengths, tables, settings)
        live = np.arange(mat.shape[1]) < lengths[:, None]
        put(mat[live], colors[live])
    if opt.get("short"):
        cfg = opt["short"]
        margin = adjusted(delta, old, 8.0)
        for pos in (pairs, triples):
            n = pos.shape[1]
            if n == 3:
                b, lp = tables["exact"][3]
                score = cfg["prior"] * lp + cfg["triple_switch"] * np.abs(
                    np.diff(b, axis=1)
                ).sum(1)
                bias = cfg["triple_blue"]
            else:
                b = word_bits(2)
                score = cfg["pair_switch"] * (b[:, 0] != b[:, 1])
                bias = cfg["pair_blue"]
            ids = ((margin[pos] + bias) @ b.T + score).argmax(1)
            put(pos, b[ids])
    return out.reshape(base.shape)


def fuse(base, old, delta, context, tables, opt, idx=None):
    indices = chunks(base) if idx is None else idx
    pair, tri, mat, _ = indices
    weight = np.zeros(base.size, float)
    weight[mat.ravel()] = opt.get("long_gru", 0.0)
    weight[tri.ravel()] = opt.get("short_gru", 0.0)
    weight[pair.ravel()] = opt.get("short_gru", 0.0)
    margin = blended(delta, context, weight.reshape(base.shape))
    return repaint(base, old, margin, tables, opt, indices)


def signed(x):
    return np.where(x > 0, np.where(x % 2 == 0, 1.0, -1.0), 0.0)


def recolor(held, old, delta, context, tables, cfg, loc=None):
    mat, lengths = chunks(held)[2:] if loc is None else loc
    if not len(lengths):
        return held.copy()
    out = held.ravel().copy()
    # Use a small vote for the current color, without treating it as ground truth.
    margin = cfg["mel"] * delta.ravel()[mat] + 10.0 * context.ravel()[mat].astype(float)
    margin += cfg["vote"] * signed(old.ravel()[mat]) + cfg["hold"] * signed(out[mat])
    opt = {
        "blue": cfg["blue"],
        "lm": cfg["lm"],
        "switch": cfg["switch"],
        "blue_run": cfg["blue_run"],
        "alternate": cfg["alternate"],
        "solid_cost": cfg["solid"],
        "alt_extension": cfg.get("alt_extension", 0.0),
        "phrase": cfg.get("phrase", 0.0),
    }
    bits = long_colors(margin, lengths, tables, opt)
    live = np.arange(mat.shape[1]) < lengths[:, None]
    ix = mat[live]
    out[ix] = 1 + bits[live] + 2 * (out[ix] >= 3)
    return out.reshape(held.shape)
