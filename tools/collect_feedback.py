"""Collect full-information bandit rewards by scoring generated TJA files."""

import argparse
import json
import multiprocessing as mp
import shutil
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
from fit_peak import peak, snippet
from rating_feedback import SHA256, Rating
from rating_profiles import FEATURES, anchors, profiles, reference
from section_data import PLUGIN, audio, charts, digest, manifests, releases

calibration = audio.calibration
SEED = 20261215


class Explore(audio.AudioEightModel):
    def _action(self, state):
        self.context = state.context.tolist()
        return self.action


def init(rating_root, curve, peak_scale, bursts):
    global judge, model, scale
    scale = peak_scale
    judge = Rating(rating_root, ("v2",))
    model = Explore(replace(releases.SECTIONAL, policy="explore"))
    model._policy = {"anchors": curve, "bursts": bursts}


def rollout(job):
    group, course, mel, chart, opts = job
    samples, vectors, clips = [], [], []
    for action in range(len(calibration.ACTIONS)):
        model.action = action
        result = model.generate_features(mel, chart, opts)
        parsed = judge.read(result)
        vectors.append(judge.vector(parsed, "v2"))
        notes = peak.expand(chart, result["bars"])
        start, local, x = peak.hardest(chart, notes, scale["weights"])
        clips.append(snippet(judge, chart, notes[:, ::2], start))
        plan = result["calibration"]
        samples.append(
            {
                "action": action,
                "peak_start": start,
                "peak": local,
                "features": x.tolist(),
                "ideal_hits": plan["ideal_hits"],
                "hits": result["hits"],
                **{k: parsed.features[k] for k in FEATURES},
            }
        )
    weights = scale["reward_weights"]
    for sample, rating, clip in zip(
        samples, judge.predict("v2", vectors), judge.predict("v2", clips), strict=True
    ):
        sample["v2"] = float(rating)
        sample["v2_clip"] = float(clip)
        sample["clip_grade"] = float(
            weights[0] + np.dot([*sample["features"], clip], weights[1:])
        )
        sample["error"] = round(sample["peak"] - opts.source_constant, 4)
    return {
        "group": group,
        "course": course,
        "target": opts.source_constant,
        "level": chart.level,
        "grid": opts.subdivision,
        "seed": opts.seed,
        "context": model.context,
        "samples": samples,
    }


def jobs(root, corpus, split):
    rng = np.random.default_rng(SEED)
    for i, (item, mel, chart, opts, *_) in enumerate(charts(root, split, corpus)):
        if chart.measures <= audio.BARS:
            continue
        # A mix of native difficulty and manual requests, including integer
        # targets. Vary the difficulty independently of the reference song.
        target = min(11.1, item["constant"])
        if i % 3:
            target = float(rng.integers(40 if i % 3 == 1 else 75, 112)) / 10
        yield (
            item["group"],
            item["course"],
            mel,
            replace(chart, level=min(int(target), 10)),
            replace(
                opts,
                source_constant=target,
                seed=17 + i,
                subdivision=48 if i % 2 and target >= 8.5 else 16,
            ),
        )


def save(path, data):
    with path.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")


def stamp():
    return datetime.now(timezone(timedelta(hours=8))).strftime("%Y%m%d-%H%M%S")


def snapshot(folder, names):
    for name in names:
        dest = folder / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(PLUGIN / name, dest)


def collect(args):
    run = args.output / "runs" / (stamp() + "-feedback")
    run.mkdir(parents=True)
    data = reference(args.root, args.rating)
    curve = anchors(data)
    bands = profiles(data, 2)
    save(run / "profiles.json", {"charts": len(data), "bands": bands})
    save(run / "tenths.json", {"charts": len(data), "bands": profiles(data, 10)})
    upper = [b for b in bands if b["from"] >= 9 and b["n"] >= 10]
    bursts = np.maximum.accumulate(
        [
            [8.5, 0],
            *[[b["from"], b["p50"]["subdivision_24_note_ratio"]] for b in upper],
            [11.1, upper[-1]["p75"]["subdivision_24_note_ratio"]],
        ],
        axis=0,
    ).tolist()
    scale = json.loads(args.peak.read_bytes())
    if (
        scale["manifests"] != manifests(args.root)[1]
        or scale["judge"] != SHA256["v2"]
        or scale["feature_order"] != list(peak.FEATURES)
    ):
        raise ValueError("Peak model and dataset mismatch")
    sources = [
        "audio8.py",
        "first8.py",
        "sections.py",
        "chart.py",
        "coloring.py",
        "releases.py",
        "accents.py",
        "calibration.py",
        "peak.py",
        "tools/fit_peak.py",
        "tools/collect_feedback.py",
        "tools/section_data.py",
        "tools/rating_feedback.py",
        "tools/rating_profiles.py",
    ]
    snapshot(run / "source", sources)
    save(
        run / "config.json",
        {
            "base": releases.SECTIONAL.describe(),
            "manifests": manifests(args.root)[1],
            "judge_v2": SHA256["v2"],
            "grid": [16, 48],
            "peak": scale,
            "bursts": bursts,
            "style": "balanced",
            "temperature": 0.75,
            "actions": calibration.ACTIONS,
            "anchors": curve,
            "seed": SEED,
            "source_sha256": {name: digest(PLUGIN / name) for name in sources},
        },
    )
    print(run, flush=True)
    with mp.Pool(args.workers, init, (args.rating, curve, scale, bursts)) as pool:
        for split in ("train", "val"):
            groups = set()
            tasks = jobs(args.root, args.corpus, split)
            with (run / (split + ".jsonl")).open("x", encoding="utf-8") as stream:
                for count, row in enumerate(pool.imap(rollout, tasks), start=1):
                    groups.add(row["group"])
                    print(json.dumps(row, allow_nan=False), file=stream, flush=True)
            print(split, count, len(groups), flush=True)
            save(
                run / (split + ".json"),
                {
                    "split": split,
                    "charts": count,
                    "groups": len(groups),
                    "sha256": digest(run / (split + ".jsonl")),
                },
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("rating", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("peak", type=Path)
    parser.add_argument("--corpus", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    collect(parser.parse_args())
