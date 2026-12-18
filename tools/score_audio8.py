"""Score bundled Audio8 releases through the plugin's real ONNX paths.

Run Python -B tools/score_audio8.py MODEL_ROOT OUTPUT.json. Only aggregate values
are exported. No song names, features, chart excerpts or absolute paths.
"""

import argparse
import hashlib
import json
import sys
from dataclasses import replace
from fractions import Fraction
from importlib import import_module
from pathlib import Path

import numpy as np

PLUGIN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PLUGIN.parent))
audio = import_module(f"{PLUGIN.name}.audio8")
releases = import_module(f"{PLUGIN.name}.releases")
coloring = import_module(f"{PLUGIN.name}.coloring")
base_run = "20261212-152124-audio8"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def summarize(truth, pred):
    a, b = truth > 0, pred > 0
    both = a & b

    def ratio(x, y):
        return round(float(x) / max(int(y), 1), 7)

    def patterns(arr):
        pair_count = switch = 0
        four = np.zeros(16)
        for grid in arr:
            t = np.flatnonzero(grid)
            v = grid[t] % 2
            fast = np.diff(t) <= 3
            pair_count += fast.sum()
            switch += ((v[1:] != v[:-1]) & fast).sum()
            if len(t) >= 4:
                mask = fast[:-2] & fast[1:-1] & fast[2:]
                codes = np.lib.stride_tricks.sliding_window_view(v, 4)[mask] @ [
                    8,
                    4,
                    2,
                    1,
                ]
                four += np.bincount(codes, minlength=16)
        return ratio(switch, pair_count), four / max(1, four.sum())

    target, ref = patterns(truth)
    change, hist = patterns(pred)
    # An isolated 16th run in the prediction, with all its hits present in the reference.
    correct = (truth % 2) == (pred % 2)
    runs = {k: [] for k in (3, 5, 7)}
    for i, grid in enumerate(pred):
        pos = np.flatnonzero(grid)
        for start, end in coloring.burst_bounds(pos):
            group = pos[start:end]
            if (
                len(group) in runs
                and group[0] > 3
                and group[-1] < 380
                and group[-1] - group[0] == (len(group) - 1) * 3
                and both[i, group].all()
            ):
                runs[len(group)].append(correct[i, group].all())

    def f1(x, y):
        return ratio(2 * (x & y).sum(), x.sum() + y.sum())

    def size_stats(grid):
        inner = near = echo = 0
        for row in grid:
            hits = np.flatnonzero(row)
            gaps = np.diff(hits)
            pos = hits[1:-1]
            big = row[pos] >= 3
            inner += big.sum()
            near += (big & (np.minimum(gaps[:-1], gaps[1:]) <= 3)).sum()
            padded = np.pad(row >= 3, 48)
            echo += (big & (padded[pos] | padded[pos + 96])).sum()
        return {
            "big_rate": ratio((grid >= 3).sum(), (grid > 0).sum()),
            "big_near": ratio(near, inner),
            "big_repeat": ratio(echo, inner),
        }

    def rhythm_stats(grid):
        weights = 1 << np.arange(11, -1, -1, dtype=np.int64)
        beats = ((grid > 0).reshape(len(grid), 32, 12) @ weights).astype(np.int64)
        pairs = ((beats[:, :-1] << 12) | beats[:, 1:]).ravel()
        bars = beats.reshape(len(grid), 8, 4)
        prev_b, curr_b = bars[:, :-1], bars[:, 1:]
        active_pair = (prev_b > 0) | (curr_b > 0)
        bar_rep = ratio((active_pair & (prev_b == curr_b)).sum(), active_pair.sum())
        weak_ticks = np.zeros_like(grid, dtype=bool)
        weak_ticks[:, 3::6] = True
        padded = np.pad(grid > 0, ((0, 0), (3, 3)))
        isolated = ((grid > 0) & weak_ticks & ~padded[:, :-6] & ~padded[:, 6:]).sum()
        return beats.ravel(), pairs, bar_rep, ratio(isolated, (grid > 0).sum())

    def jsd_from_codes(c1, c2):
        codes = np.concatenate([c1, c2])
        _, inv = np.unique(codes, return_inverse=True)
        n = len(c1)
        m = inv.max() + 1 if len(inv) else 1
        p = np.bincount(inv[:n], minlength=m).astype(np.float64)
        q = np.bincount(inv[n:], minlength=m).astype(np.float64)
        p /= max(p.sum(), 1.0)
        q /= max(q.sum(), 1.0)
        mid = 0.5 * (p + q)
        mp, mq = p > 0, q > 0
        div = 0.5 * (
            np.sum(p[mp] * np.log2(p[mp] / mid[mp]))
            + np.sum(q[mq] * np.log2(q[mq] / mid[mq]))
        )
        return round(float(np.clip(div, 0.0, 1.0)), 7)

    t_beats, t_pairs, t_bar_rep, t_awk = rhythm_stats(truth)
    p_beats, p_pairs, p_bar_rep, p_awk = rhythm_stats(pred)

    return {
        **size_stats(pred),
        **{"target_" + key: value for key, value in size_stats(truth).items()},
        "big_f1": f1((truth >= 3) & both, (pred >= 3) & both),
        "big_all_f1": f1(truth >= 3, pred >= 3),
        "hits": int(b.sum()),
        "common": int(both.sum()),
        "triples": len(runs[3]),
        "onset": f1(a, b),
        "color": ratio((correct & both).sum(), both.sum()),
        "size": ratio((((truth >= 3) == (pred >= 3)) & both).sum(), both.sum()),
        "note_macro": round(
            sum(f1(truth == v, pred == v) for v in (1, 2, 3, 4)) / 4, 7
        ),
        "triple": ratio(sum(runs[3]), len(runs[3])) if runs[3] else None,
        "five_correct": int(sum(runs[5])),
        "fives": len(runs[5]),
        "seven_correct": int(sum(runs[7])),
        "sevens": len(runs[7]),
        "switch_rate": change,
        "target_switch": target,
        "tv4": round(float(abs(hist - ref).sum() / 2), 7),
        "rhythm_jsd": jsd_from_codes(t_beats, p_beats),
        "rhythm_bi_jsd": jsd_from_codes(t_pairs, p_pairs),
        "bar_repeat": p_bar_rep,
        "target_bar_repeat": t_bar_rep,
        "awkward_16th": p_awk,
        "target_awkward_16th": t_awk,
    }


def style_rates(model, mel, chart, options, balanced):
    ticks = np.flatnonzero(balanced)
    pairs = [
        np.arange(a + 1, b) for a, b in coloring.burst_bounds(ticks * 3) if b - a >= 3
    ]
    if sum(map(len, pairs)) < 8:
        return None
    pairs = np.concatenate(pairs)
    rates = []
    for style in coloring.STYLES:
        grid = balanced
        if style != options.style:
            other = model.generate_features(mel, chart, replace(options, style=style))
            grid = np.array([int(t) for bar in other["bars"] for t in bar])
            if not model.release.joint:
                np.testing.assert_equal(grid > 0, balanced > 0)
                np.testing.assert_equal(grid >= 3, balanced >= 3)
        if model.release.joint:
            cur_ticks = np.flatnonzero(grid)
            cur_pairs = [
                np.arange(a + 1, b)
                for a, b in coloring.burst_bounds(cur_ticks * 3)
                if b - a >= 3
            ]
            if not cur_pairs:
                return None
            idx = np.concatenate(cur_pairs)
            bits = grid[cur_ticks] % 2
            rates.append(float(np.mean(bits[idx] != bits[idx - 1])))
        else:
            bits = grid[ticks] % 2
            rates.append(float(np.mean(bits[pairs] != bits[pairs - 1])))
    if not model.release.joint and rates != sorted(rates):
        raise ValueError("Style ordering failed")
    return rates


def benchmark_inputs(root, split):
    sys.path.insert(0, str(root / "src"))
    from model import read_split
    from tja import load_json

    cfg = load_json(root / "runs" / base_run / "config.json")
    sets = root / "data" / "sets"
    meta = load_json(root / "weights" / base_run / "metadata.json")
    if any(
        digest(sets / cfg[k] / "manifest.json") != v
        for k, v in meta["manifest_sha256"].items()
    ):
        raise ValueError("dataset mismatch")
    rows = read_split(sets / cfg["dataset"], split)
    labels = {
        (r["path"], r["course"]): r
        for r in read_split(sets / cfg["labels"], "labels")
        if r["split"] == split
    }
    features = sets / cfg["audio"]
    manifest = load_json(features / "manifest.json")
    truth = np.array([[int(t) for t in r["grid"]] for r in rows], np.int8)
    report = {
        "split": split,
        "dataset": cfg["dataset"],
        "windows": len(rows),
        "groups": len({r["group"] for r in rows}),
        "grid": 16,
        "temperature": 0.75,
        "style": "balanced",
        "seed": 17,
        "reference_hits": int((truth > 0).sum()),
        "versions": {},
    }

    def cases():
        last = None
        for i, r in enumerate(rows):
            label = labels[r["path"], r["course"]]
            key = label["audio_sha256"]
            if key != last:
                file = features / (key + ".npy")
                if (
                    manifest["files"][key]["split"] != split
                    or digest(file) != manifest["files"][key]["sha256"]
                ):
                    raise ValueError("audio feature mismatch")
                mel = np.load(file, allow_pickle=False)
                last = key
            chart = audio.ChartRequest(
                "audio",
                "",
                "score",
                "Edit" if r["course"] == "ura" else "Oni",
                8,
                float(r["bpm"]),
                -float(Fraction(r["start_seconds"])),
                32,
                "",
                False,
            )
            options = audio.GenerationOptions(
                "mid",
                report["style"],
                16,
                label["constant"],
                report["seed"] + i,
                temperature=report["temperature"],
            )
            yield mel, chart, options

    return report, rows, truth, cases


def score(root, split, *, only=None, existing=None, ort_threads=1):
    report, rows, truth, cases = benchmark_inputs(root, split)
    import onnxruntime as ort
    from tja import load_json

    if existing is not None:
        report["versions"] = dict(existing.get("versions", {}))
        if "big_style" in existing:
            report["big_style"] = existing["big_style"]

    predictions = {}
    targets = (
        [releases.MEL_RELEASES[only]] if only else list(releases.MEL_RELEASES.values())
    )
    for release in targets:
        model = audio.AudioEightModel(release)
        if release.joint and ort_threads > 1:
            model.check_optional_files()
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = ort_threads
            opts.inter_op_num_threads = 1
            model.__dict__["_joint"] = ort.InferenceSession(
                (audio.ASSETS / release.directory / "audio8m.onnx").read_bytes(),
                sess_options=opts,
                providers=["CPUExecutionProvider"],
            )
        model.verify()
        results = []
        rates = []
        for mel, chart, options in cases():
            res = model.generate_features(mel, chart, options)
            results.append([int(t) for bar in res["bars"] for t in bar])
            if release.palette or release.joint:
                values = style_rates(model, mel, chart, options, np.array(results[-1]))
                if values is not None:
                    rates.append(values)
        pred = np.zeros_like(truth)
        pred[:, ::3] = np.array(results, np.int8)
        if release == releases.LEGACY:
            archive = load_json(root / "eval" / base_run / split / "predictions.json")
            if any(
                r["id"] != v["id"] or "".join(map(str, g)) != v["grid"]
                for r, v, g in zip(rows, archive, pred, strict=True)
            ):
                raise ValueError("R1 failed exact replay")
        predictions[release.id] = pred
        if release.adaptive:
            report["big_style"] = options.big_style
        entry = {
            "hashes": release.describe()["hashes"],
            "scores": summarize(truth, pred),
        }
        if rates:
            entry["scores"]["style_windows"] = len(rates)
            entry["scores"]["ordered"] = sum(
                row == sorted(row) and len(set(row)) == 3 for row in rates
            )
            for name, value in zip(
                coloring.STYLES, np.mean(rates, axis=0), strict=True
            ):
                entry["scores"][name] = round(float(value), 7)
        report["versions"][release.id] = entry
        print(release.id, entry["scores"], flush=True)
    if not only:
        baseline = predictions[releases.LEGACY.id]
        for base, adaptive in (
            (releases.STABLE, releases.ADAPTIVE),
            (releases.EXPERIMENTAL, releases.ADAPTIVE_GRU),
        ):
            old, new = predictions[base.id], predictions[adaptive.id]
            np.testing.assert_equal(old > 0, baseline > 0)
            np.testing.assert_equal(old >= 3, baseline >= 3)
            np.testing.assert_equal(new > 0, old > 0)
            np.testing.assert_equal(new % 2, old % 2)
        np.testing.assert_equal(
            predictions[releases.ADAPTIVE.id] >= 3,
            predictions[releases.ADAPTIVE_GRU.id] >= 3,
        )
        # The benchmark is one isolated window. Both song planners use R4 here.
        for release in (releases.SECTIONAL, releases.CALIBRATED):
            np.testing.assert_equal(
                predictions[release.id], predictions[releases.ADAPTIVE.id]
            )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--only", default=None)
    parser.add_argument("--merge", action="store_true")
    parser.add_argument("--ort-threads", type=int, default=1)
    args = parser.parse_args()
    existing = None
    if args.merge and args.output.is_file():
        existing = json.loads(args.output.read_text("utf-8"))
    data = score(
        args.root,
        args.split,
        only=args.only,
        existing=existing,
        ort_threads=args.ort_threads,
    )
    if args.merge:
        args.output.write_text(
            json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    else:
        with args.output.open("x", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
            f.write("\n")
