"""Score C1 on held-out human charts and verify actual generated TJA crossings."""

import argparse
import json
from pathlib import Path

import numpy as np
from build_overtake import dataset, overtake
from score_audio8 import audio, benchmark_inputs, releases


def check_tja(chart, base, result):
    """Read back the exported digits and scroll state, independently of inference."""
    body = result["tja"].split("\n#START\n")[1].split("\n#END")[0]
    speed = 1.0
    scrolls = []
    raw = ""
    for line in body.splitlines():
        if line.startswith("#SCROLL "):
            speed = float(line.split()[1])
        elif not line.startswith("#"):
            raw += line
            scrolls.extend(speed for digit in line if digit in "1234")
    if raw != "".join(bar + "," for bar in base["bars"]) or speed != 1:
        raise ValueError("Chart changed or scroll not restored")
    np.testing.assert_array_equal(scrolls, result["hit_scrolls"])
    boosts = np.flatnonzero(np.asarray(scrolls) > 1)
    np.testing.assert_array_equal(boosts, result["overtake_hits"])
    notes = overtake.notes_in_bars(base["bars"], chart.last_measure_beats)
    crossings = []
    for i in boosts:
        first, second = notes[i][0], notes[i + 1][0]
        t1, t2 = chart.seconds_at(first), chart.seconds_at(second)
        v1, v2 = np.array(scrolls[i : i + 2]) * chart.bpm / 240
        t = (v1 * t1 - v2 * t2) / (v1 - v2)
        x = (t2 - t) * v2
        if not (-1.5 < t < t1 < t2 and 0.18 < x < 0.72 and v1 > v2):
            raise ValueError("Missing visible crossing")
        crossings.append(float(x))
    return crossings


def score(root, corpus, split, base_id):
    report, _, _, cases = benchmark_inputs(root, split)
    specialist = overtake.Overtake()
    base = audio.AudioEightModel(releases.RELEASES[base_id])
    x, y, _, stats = dataset(root, corpus, split)
    (scores,) = specialist.network.run(None, {"pairs": x})
    real = y > 0
    if real.any():
        # P(positive outranks negative), counting a tie as half.
        neg = np.sort(scores[~real, 0])
        pos = scores[real, 0]
        ranks = np.searchsorted(neg, pos) + np.searchsorted(neg, pos, side="right")
        target = np.minimum(y[real], 1)
        calibrated = np.log2(overtake.calibrated_ratio(scores[real, 1]))
        stats.update(
            roc_auc=round(float(ranks.mean() / (2 * len(neg))), 6),
            log2_ratio_mae=round(float(np.mean(np.abs(scores[real, 1] - y[real]))), 6),
            fixed_2x_log2_mae=round(float(np.mean(np.abs(1 - y[real]))), 6),
            capped_calibrated_log2_mae=round(
                float(np.mean(np.abs(calibrated - target))), 6
            ),
            capped_fixed_2x_log2_mae=round(float(np.mean(1 - target)), 6),
        )
    changed = hits = 0
    distances = []
    for mel, chart, options in cases():
        result = base.generate_features(mel, chart, options)
        generated = specialist.apply(chart, result, options.source_constant)
        measured = check_tja(chart, result, generated)
        changed += int(bool(measured))
        hits += result["hits"]
        distances.extend(measured)
    report.pop("versions")
    report.update(
        base=base.release.id,
        base_hashes=base.release.describe()["hashes"],
        base_hits=hits,
        windows_with_crossings=changed,
        verified_crossings=len(distances),
        min_distance_bars=round(min(distances), 6),
        max_distance_bars=round(max(distances), 6),
    )
    return {
        "run": specialist.run,
        "sha256": specialist.sha256,
        "raw_charts": stats,
        "generation": report,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--corpus", type=Path)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument(
        "--base", choices=tuple(releases.MEL_RELEASES), default="audio8-r2"
    )
    args = parser.parse_args()
    data = score(args.root, args.corpus, args.split, args.base)
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
        f.write("\n")
    print(json.dumps(data))
