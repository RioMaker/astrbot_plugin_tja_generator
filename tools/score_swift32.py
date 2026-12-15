"""Check Swift32 on raw charts and separately measure its effect on Audio8."""

import argparse
import json
from pathlib import Path

import numpy as np
from build_swift32 import dataset, swift
from score_audio8 import audio, benchmark_inputs, releases


def score(root, corpus, split, base_id):
    report, _, _, cases = benchmark_inputs(root, split)
    specialist = swift.Swift32()
    base = audio.AudioEightModel(releases.RELEASES[base_id])
    model = specialist.network
    x, y, stats = dataset(root, corpus, split)
    (logits,) = model.run(None, {"rhythm": x})
    real = y > 0
    # Class-balanced decision threshold, before density and spacing constraints.
    stats.update(
        true_positive=int((logits[real, 0] >= 0).sum()),
        false_positive=int((logits[~real, 0] >= 0).sum()),
        color_correct=int(((logits[real, 1] > 0) == (y[real] == 2)).sum()),
    )
    changed = added = hits = pairs = 0
    for mel, chart, options in cases():
        result = base.generate_features(mel, chart, options)
        generated = specialist.apply(chart, result, options.source_constant)
        original = swift._expanded(chart, result["bars"]).ravel()
        out = swift._expanded(chart, generated["bars"]).ravel()
        extra = np.flatnonzero((out > 0) & (original == 0))
        np.testing.assert_array_equal(original[original > 0], out[original > 0])
        if (
            np.any(extra % 6 != 3)
            or not np.array_equal(np.flatnonzero(out)[generated["added_hits"]], extra)
            or np.any(out[extra - 3] == 0)
            or np.any(out[extra] > 2)
            or len(extra) != generated["added_32"]
            or np.count_nonzero(out) != generated["hits"]
            or np.any(np.diff(np.flatnonzero(out)) < 3)
        ):
            raise ValueError("Invalid 32nd-note insertion")
        changed += int(bool(len(extra)))
        hits += result["hits"]
        added += len(extra)
        pairs += int((np.diff(np.flatnonzero(out)) == 3).sum())
    report.pop("versions")
    report.update(
        base=base.release.id,
        base_hashes=base.release.describe()["hashes"],
        base_hits=hits,
        windows_with_32=changed,
        inserted=added,
        adjacent_32=pairs,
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
