"""Compare registered R4 and R5 on whole songs with the reference clock."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
from section_data import audio, charts, manifests, releases, relief_labels, targets


def measure(y, pred, valid):
    # Use only complete four-bar spans. Never splice together unrelated bars.
    def phrases(values):
        return np.lib.stride_tricks.sliding_window_view(values, 4)

    x, z = y[:, 0], pred[:, 0]
    f, g = y[:, 1], pred[:, 1]
    keep = phrases(valid).all(axis=1)
    a, b = (phrases(v)[keep].mean(axis=1) for v in (x, z))
    pressure, actual = (
        phrases(v)[keep].mean(axis=1) for v in (x + 0.5 * f, z + 0.5 * g)
    )
    varying = len(pressure) > 1 and np.ptp(pressure) > 0
    corr = np.corrcoef(pressure, actual)[0, 1] if varying and np.ptp(actual) > 0 else 0
    return [
        np.abs(x[valid] - z[valid]).sum(),
        np.abs(f[valid] - g[valid]).sum(),
        np.abs(a - b).sum(),
        np.abs(pressure - actual).sum(),
        keep.sum(),
        corr,
        varying,
    ]


def events(ref, actual):
    n, m = int(ref.sum()), int(actual.sum())
    common = int((ref & actual).sum())
    return {
        "reference": n,
        "generated": m,
        "common": common,
        "f1": round(2 * common / max(n + m, 1), 6),
    }


def score(root, corpus, split):
    models = [audio.AudioEightModel(r) for r in (releases.ADAPTIVE, releases.SECTIONAL)]
    for model in models:
        model.verify()
    groups, records = set(), []
    data = {model.release.id: [] for model in models}
    ordered = 0
    for item, mel, chart, opts, valid, notes, gogo in charts(root, split, corpus):
        from tja import courses, parse_course

        # Exclude bars outside the recording, matching the training loss.
        ticks = np.arange(chart.measures * 48) * 5 / chart.bpm - chart.offset
        valid &= (
            ((ticks >= 0) & (ticks * audio.FPS <= len(mel) - 1)).reshape(-1, 48).any(1)
        )
        groups.add(item["group"])
        y = targets(notes, gogo)
        relief = relief_labels(y, valid)
        inner = relief >= 0
        records.append((valid, y, inner))
        for model in models:
            result = model.generate_features(mel, chart, opts)
            grid = "".join(c + "00" for c in "".join(result["bars"]))
            parsed = parse_course(next(courses(result["tja"])))
            if grid != "".join(parsed.bars) or parsed.hits != result["hits"]:
                raise ValueError("TJA round-trip mismatch")
            pred = np.frombuffer(grid.encode(), np.uint8).reshape(-1, 48) - 48
            stats = targets(pred, gogo)
            rest, empty = y[:, 0] == 0, stats[:, 0] == 0
            pairs = inner[1:] & inner[:-1]
            data[model.release.id].append(
                (
                    measure(y, stats, valid),
                    (notes[valid] != 0, pred[valid] != 0),
                    (rest[inner], empty[inner]),
                    ((rest[1:] & rest[:-1])[pairs], (empty[1:] & empty[:-1])[pairs]),
                    (relief[inner] == 1, relief_labels(stats, valid)[inner] == 1),
                    (rest[valid], empty[valid]),
                )
            )
        totals = [
            models[1].generate_features(mel, chart, replace(opts, source_constant=c))[
                "hits"
            ]
            for c in (7.5, 8.5, 9.5)
        ]
        ordered += totals[0] < totals[1] < totals[2]
    count = sum(int(row[0].sum()) for row in records)
    report = {
        "split": split,
        "groups": len(groups),
        "charts": len(records),
        "bars": count,
        "interior_bars": sum(int(row[2].sum()) for row in records),
        "manifests": manifests(root)[1],
        "grid": 16,
        "seed": 17,
        "style": "balanced",
        "temperature": 0.75,
        "clock": "reference",
        "r5_strictly_increasing_hits_7.5_8.5_9.5": ordered,
        "versions": {},
    }
    for version, results in data.items():
        errors, *pairs = zip(*results)
        hits, fast, phrase, pressure, n, corr, m = np.sum(errors, axis=0)
        entry = {
            "hashes": releases.RELEASES[version].describe()["hashes"],
            "hits_mae": round(float(hits / count), 6),
            "fast_pairs_mae": round(float(fast / count), 6),
            "four_bar_spans": int(n),
            "phrase_hits_mae": round(float(phrase / n), 6),
            "phrase_pressure_mae": round(float(pressure / n), 6),
            "varying_charts": int(m),
            "pressure_correlation": round(float(corr / m), 6),
        }
        for name, values in zip(
            (
                "placement",
                "interior_empty",
                "interior_empty_pairs",
                "relief",
                "all_empty",
            ),
            pairs,
            strict=True,
        ):
            entry[name] = events(*(np.concatenate(v) for v in zip(*values)))
        report["versions"][version] = entry
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--corpus", type=Path)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    args = parser.parse_args()
    report = score(args.root.resolve(), args.corpus, args.split)
    with args.output.open("x", encoding="utf-8") as dest:
        json.dump(report, dest, indent=2)
        dest.write("\n")
    print(json.dumps(report))
