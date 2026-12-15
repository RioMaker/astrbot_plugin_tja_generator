"""Describe intact training charts on the matching Taiko Trace v4 timelines."""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from section_data import digest, manifests, rows

FEATURES = (
    "bpm_time_mean",
    "mean_tps",
    "local_2s_tps_p90",
    "local_2s_tps_max",
    "local_5s_tps_p90",
    "pattern_sixteenth_stream_note_ratio",
    "pattern_color_compound_note_ratio",
    "color_switch_ratio",
    "subdivision_24_note_ratio",
    "pattern_max_stream_length",
    "big_note_ratio",
    "rest_excess_ratio",
)


def reference(root: Path, rating: Path):
    paths, _ = manifests(root)
    labels = paths["labels"]
    info = json.loads((labels / "manifest.json").read_bytes())
    index = rating / "ml/artifacts/ese-index.v1.json"
    if digest(index) != info["sources_sha256"][index.name]:
        raise ValueError("Wrong reference index")
    excluded = {
        row["id"].rsplit("|", 1)[0]
        for row in rows(paths["dataset"], "excluded_windows")
        if row["reason"] == "cross_split_near_duplicate"
    }
    selected = {
        (
            r["path"],
            "edit" if r["course"] == "ura" else "oni",
            r["hits"],
            r["ese_stars"],
        ): r
        for r in rows(labels, "labels")
        if r["split"] == "train" and f"{r['path']}|{r['course']}" not in excluded
    }
    data = []
    for chart in json.loads(index.read_bytes())["charts"]:
        key = tuple(chart[k] for k in ("relativePath", "course", "totalNotes", "level"))
        if key in selected:
            row = selected.pop(key)
            data.append((row["constant"], *(chart["features"][k] for k in FEATURES)))
    if selected or not data:
        raise ValueError("Reference labels and chart features are not aligned")
    return np.asarray(data, float)


def profiles(data, step):
    bands = defaultdict(list)
    for constant, *x in data:
        bands[int(constant * step)].append(x)
    return [
        {
            "from": k / step,
            "to_exclusive": (k + 1) / step,
            "n": len(values),
            **{
                f"p{q}": dict(
                    zip(FEATURES, np.percentile(values, q, axis=0).round(4).tolist())
                )
                for q in (25, 50, 75)
            },
        }
        for k, values in sorted(bands.items())
    ]


def anchors(data):
    # A continuous, monotone density reference. Pool thin tails with nearby charts.
    result = []
    for target in np.arange(3.0, 11.1, 0.5):
        gap = np.abs(data[:, 0] - target)
        near = data[gap <= max(0.25, np.partition(gap, 14)[14])]
        medians = np.median(near[:, [2, 3]], axis=0)
        result.append([target, *medians])
    return np.maximum.accumulate(result, axis=0).round(4).tolist()
