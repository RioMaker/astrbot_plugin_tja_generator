"""Re-read generated full songs with Taiko Trace. Never fit on these results."""

import argparse
import hashlib
import json
import multiprocessing as mp
from dataclasses import replace
from pathlib import Path

import numpy as np
from collect_feedback import save, snapshot, stamp
from fit_peak import peak, snippet
from rating_feedback import SHA256, Rating
from rating_profiles import FEATURES
from section_data import audio, charts, manifests, releases

TARGETS = (4.5, 5.5, 6.5, 7.5, 8.0, 8.5, 9.0, 9.5, 10.0, 10.5, 11.1)
MIXED_TARGETS = (9.5, 10.0, 10.5, 11.1)


def versions():
    return releases.STABLE, releases.SECTIONAL, releases.CALIBRATED


def init(rating):
    global models, judge
    models = [audio.AudioEightModel(release) for release in versions()]
    judge = Rating(rating)


def rate(rating, outputs):
    """Compare actual headers and, as a sensitivity check, one common 8-star header."""
    rows, v2, v3, clips = [], [], [], []
    release = releases.CALIBRATED
    policy = audio.calibration.load(
        audio.ASSETS / release.policy_run / "policy.json", release.policy
    )
    for meta, result, spec in outputs:
        chart = rating.read(result)
        if chart.level != meta["level"] or chart.course != meta["course"].lower():
            raise ValueError("Header changed")
        notes = peak.expand(spec, result["bars"])
        start, grade, x = peak.hardest(spec, notes, policy["peak"])
        clips.append(snippet(rating, spec, notes[:, ::2], start))
        plan = result.get("calibration")
        if plan and (start + 1 != plan["first"] or round(grade, 4) != plan["peak"]):
            raise ValueError("Reported peak mismatch")
        rows.append(
            {
                **meta,
                "peak": round(grade, 4),
                "first": start + 1,
                "last": start + peak.SPAN,
                "peak_features": x.tolist(),
                "plan": plan,
                "sections": result.get("sections", []),
                "version": result["model_version"],
                "hits": result["hits"],
                "sha256": hashlib.sha256(result["tja"].encode()).hexdigest(),
                **{k: chart.features[k] for k in FEATURES},
            }
        )
        v2.extend([rating.vector(chart, "v2"), rating.vector(chart, "v2", level=8)])
        v3.append(rating.vector(chart, "v3"))
    fixed = rating.predict("v2", v2).reshape(-1, 2)
    check = rating.predict("v3", v3)
    for row, (score, control), other, clip in zip(
        rows, fixed, check, rating.predict("v2", clips), strict=True
    ):
        weights = policy["clip"]
        row["v2_clip"] = float(clip)
        row["clip_grade"] = round(
            float(weights[0] + np.dot([*row["peak_features"], clip], weights[1:])), 4
        )
        row.update(v2=float(score), v2_fixed8=float(control), v3=float(other))
        for key in ("v2", "v3", "peak", "clip_grade"):
            row[key + "_error"] = round(row[key] - row["target"], 4)
    return rows


def generate(job):
    item, mel, chart, opts, valid, notes, _ = job
    outputs = []
    requests = [("source", min(11.1, item["constant"]))]
    requests.extend(("manual", c) for c in TARGETS)
    requests.extend(("mixed48", c) for c in MIXED_TARGETS)
    for request, target in requests:
        spec = replace(chart, level=min(10, int(target)))
        for model in models:
            result = model.generate_features(
                mel,
                spec,
                replace(
                    opts,
                    source_constant=target,
                    subdivision=48 if request == "mixed48" else 16,
                ),
            )
            meta = {
                "group": item["group"],
                "course": spec.course,
                "level": spec.level,
                "request": request,
                "target": target,
                "seed": opts.seed,
            }
            if request == "source":
                # Matched 16th grid. Ignore rolls and bars outside the recording.
                ticks = np.arange(spec.measures * 48) * 5 / spec.bpm - spec.offset
                use = valid & (
                    (ticks >= 0) & (ticks * audio.FPS <= len(mel) - 1)
                ).reshape(-1, 48).any(1)
                pred = np.zeros_like(notes, dtype=bool)
                pred[:, ::3] = np.array([list(bar) for bar in result["bars"]]) != "0"
                ref = notes != 0
                meta["placement"] = [int(a[use].sum()) for a in (ref, pred, ref & pred)]
            outputs.append((meta, result, spec))
    return rate(judge, outputs)


def stats(rows, key):
    errors = np.array([r[key + "_error"] for r in rows])
    return {
        "n": len(rows),
        "bias": round(float(errors.mean()), 5),
        "mae": round(float(abs(errors).mean()), 5),
        "within_0.5": int((abs(errors) <= 0.5).sum()),
        "below_0.5": int((errors < -0.5).sum()),
        "above_0.5": int((errors > 0.5).sum()),
        "p90_abs": round(float(np.percentile(abs(errors), 90)), 5),
    }


def summarize(rows):
    by_version = {}
    for release in versions():
        subset = [r for r in rows if r["version"] == release.id]
        requests = [r for r in subset if r["request"] == "manual"]
        cols = {"manual": requests}
        cols.update(
            {
                str(c): [r for r in requests if r["target"] == c]
                for c in sorted({r["target"] for r in requests})
            }
        )
        source = [r for r in subset if r["request"] == "source"]
        mixed = [r for r in subset if r["request"] == "mixed48"]
        if mixed:
            cols["mixed48"] = mixed
            for c in MIXED_TARGETS:
                cols[f"mixed48-{c}"] = [r for r in mixed if r["target"] == c]
        entry = {"hashes": release.describe()["hashes"]}
        if source:
            cols["source"] = source
            n, m, common = np.sum([r["placement"] for r in source], axis=0)
            entry["placement_f1"] = round(float(2 * common / (n + m)), 6)
        for judge_name in ("v2", "v3", "peak", "clip_grade"):
            entry[judge_name] = {k: stats(part, judge_name) for k, part in cols.items()}
        entry["profile"] = {
            k: {
                metric: round(float(np.mean([x[metric] for x in part])), 5)
                for metric in (
                    "mean_tps",
                    "local_2s_tps_p90",
                    "pattern_color_compound_note_ratio",
                    "subdivision_24_note_ratio",
                    "v2_fixed8",
                )
            }
            for k, part in cols.items()
        }
        by_version[release.id] = entry
    return by_version


def score(args):
    dest = args.output / "eval" / (stamp() + "-" + args.split)
    dest.mkdir(parents=True)
    snapshot(
        dest / "source",
        [
            "tools/score_calibration.py",
            "tools/fit_peak.py",
            "peak.py",
            "tools/rating_feedback.py",
            "tools/rating_profiles.py",
            "tools/section_data.py",
            "tools/collect_feedback.py",
            "audio8.py",
            "calibration.py",
            "releases.py",
        ],
    )
    rows = []
    with (
        mp.Pool(args.workers, init, (args.rating,)) as pool,
        (dest / "scores.jsonl").open("x", encoding="utf-8") as stream,
    ):
        tasks = charts(args.root, args.split, args.corpus)
        for batch in pool.imap(generate, tasks):
            rows.extend(batch)
            for row in batch:
                print(json.dumps(row, allow_nan=False), file=stream)
            stream.flush()
    report = {
        "split": args.split,
        "manifests": manifests(args.root)[1],
        "judges": SHA256,
        "seed": 17,
        "clock": "reference",
        "grid": 16,
        "temperature": 0.75,
        "style": "balanced",
        "targets": TARGETS,
        "mixed48_targets": MIXED_TARGETS,
        "groups": len({r["group"] for r in rows}),
        "charts": sum(
            r["request"] == "source" and r["version"] == releases.CALIBRATED.id
            for r in rows
        ),
        "versions": summarize(rows),
    }
    save(dest / (args.split + ".json"), report)
    print(dest, report["charts"])
    for name, v in report["versions"].items():
        print(
            name,
            v["peak"]["manual"],
            v["clip_grade"]["manual"],
            v["v2"]["manual"],
            v["v3"]["manual"],
            v["placement_f1"],
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("rating", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--corpus", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    score(parser.parse_args())
