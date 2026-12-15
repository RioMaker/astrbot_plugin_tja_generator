"""Learn a max-pooled difficulty scale from v2-labeled real charts on the train split."""

import argparse
import json
from dataclasses import replace
from importlib import import_module
from pathlib import Path

import numpy as np
from rating_feedback import SHA256, Rating
from section_data import PLUGIN, charts, manifests

peak = import_module(f"{PLUGIN.name}.peak")


def snippet(rating, chart, notes, start):
    # Compare local scores under a single common header. Calibrate their scale
    # on real passages of the same size instead of using the raw short-TJA score.
    clip = notes[start : start + peak.SPAN]
    beats = min(4 * peak.SPAN, chart.beats - start * 4)
    bars = ["".join(map(str, row)) for row in clip]
    if beats % 4:
        bars[-1] = bars[-1][: notes.shape[1] * (beats % 4) // 4]
    req = replace(
        chart,
        level=8,
        bpm=chart.bpm_at(start),
        beats=beats,
        offset=0,
        bar_bpms=chart.bar_bpms[start : start + peak.SPAN] if chart.bar_bpms else None,
        beat_bpms=chart.beat_bpms[start * 4 : start * 4 + beats]
        if chart.beat_bpms
        else None,
    )
    parsed = rating.read({"tja": req.render_tja(bars), "hits": np.count_nonzero(clip)})
    return rating.vector(parsed, "v2")


def extract(root, split, corpus):
    records = []
    for item, _, chart, _, valid, notes, _ in charts(root, split, corpus):
        starts, features = peak.windows(chart, notes, valid)
        if len(starts):
            records.append(
                (item["group"], item["constant"], chart, notes, starts, features)
            )
    return records


def fit(x, y):
    from scipy.optimize import nnls

    w, _ = nnls(x - x.mean(axis=0), y - y.mean())
    return np.r_[np.mean(y - x @ w), w]


def learn(records):
    # Multiple-instance regression. Each song supplies one label, assigned to
    # its hardest valid passage. Faster or denser playing cannot lower the score.
    y = np.array([r[1] for r in records])
    w = np.zeros(1 + len(peak.FEATURES))
    w[:5] = [0, 1, 0.3, 0.1, 0.2]
    best = (np.inf, None)
    for _ in range(16):
        x = np.stack([r[-1][(r[-1] @ w[1:]).argmax()] for r in records])
        w = fit(x, y)
        error = np.mean([(r[1] - w[0] - (r[-1] @ w[1:]).max()) ** 2 for r in records])
        if error < best[0]:
            best = (error, w)
    return best[1]


def run(args):
    from collect_feedback import save, snapshot, stamp

    dest = args.output / "runs" / (stamp() + "-peak")
    dest.mkdir(parents=True)
    snapshot(
        dest / "source",
        [
            "tools/fit_peak.py",
            "peak.py",
            "tools/section_data.py",
            "tools/rating_feedback.py",
        ],
    )
    rating = Rating(args.rating, ("v2",))
    info = {
        "run": dest.name,
        "manifests": manifests(args.root)[1],
        "judge": SHA256["v2"],
        "feature_order": peak.FEATURES,
        "bars": peak.SPAN,
        "level": 8,
        "splits": {},
    }
    for split in ("train", "val"):
        records = extract(args.root, split, args.corpus)
        if split == "train":
            weights = learn(records)
            info["weights"] = weights.tolist()
        vectors, rows = [], []
        for group, target, chart, notes, starts, x in records:
            k = np.argmax(x @ weights[1:])
            vectors.append(snippet(rating, chart, notes, starts[k]))
            rows.append(
                {
                    "group": group,
                    "target": target,
                    "start": int(starts[k]),
                    "features": x[k].tolist(),
                }
            )
        raw = rating.predict("v2", vectors)
        x = np.array([r["features"] for r in rows])
        y = np.array([r["target"] for r in rows])
        z = np.column_stack((x, raw))
        if split == "train":
            judge = fit(z, y)
            info["reward_weights"] = judge.tolist()
        pred = weights[0] + x @ weights[1:]
        graded = judge[0] + z @ judge[1:]
        for row, a, b, c in zip(rows, pred, graded, raw, strict=True):
            row.update(local=float(a), reward_grade=float(b), v2_clip=float(c))
        save(dest / (split + ".json"), rows)
        info["splits"][split] = {
            "groups": len({r["group"] for r in rows}),
            "charts": len(rows),
            "local_mae": float(abs(pred - y).mean()),
            "reward_mae": float(abs(graded - y).mean()),
            "raw_clip_mae": float(abs(raw - y).mean()),
            "peak_corr": float(np.corrcoef(pred, y)[0, 1]),
        }
    save(dest / "peak.json", info)
    print(json.dumps(info))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("rating", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--corpus", type=Path)
    run(parser.parse_args())
