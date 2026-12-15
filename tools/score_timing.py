"""Compare fixed and adaptive clocks on original and time-warped ESE clips.

Usage: python -B tools/score_timing.py MODEL_ROOT ESE_ROOT [--split test] [--output PATH]
Only aggregate counts are exported. No generated music or training is involved.
"""

import argparse
import hashlib
import json
import sys
from fractions import Fraction
from importlib import import_module
from pathlib import Path

import numpy as np

PLUGIN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PLUGIN.parent))
analysis = import_module(f"{PLUGIN.name}.audio_analysis")
releases = import_module(f"{PLUGIN.name}.releases")
SR = analysis.ANALYSIS_SAMPLE_RATE
BEATS = 32
TOLERANCE_MS = 50


def read_rows(directory, split):
    manifest = json.loads((directory / "manifest.json").read_bytes())
    path = directory / f"{split}.jsonl"
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != manifest["checksums"][path.name]:
        raise ValueError(f"Incorrect checksum for {path.name}")
    return [json.loads(line) for line in raw.splitlines()]


def clips(model, ese, split):
    directory = model / "data/sets/ese-8bar-grid48-v1"
    audio = {row["path"]: row["audio"] for row in read_rows(directory, "files")}
    labels = {
        (r["path"], r["course"]): r["audio_sha256"]
        for r in read_rows(model / "data/sets/rt-v2-labels-1", "labels")
        if r["split"] == split
    }
    used = set()
    for row in read_rows(directory, split):
        bpm = float(row["bpm"])
        start = float(Fraction(row["start_seconds"]))
        if (
            row["group"] in used
            or not 120 <= bpm * 0.9 < bpm * 1.1 <= 240
            or start < 0.08
        ):
            continue
        digest = labels[row["path"], row["course"]]
        name = next(name for name, h in audio[row["path"]] if h == digest)
        path = (ese / name).resolve()
        if (
            not path.is_relative_to(ese.resolve())
            or hashlib.sha256(path.read_bytes()).hexdigest() != digest
        ):
            raise ValueError("ESE audio mismatch")
        end = start + BEATS * 60 / bpm
        pcm, _ = analysis.decode_mono_pcm(path, max_seconds=end + 0.1)
        if end * SR > len(pcm):
            continue
        used.add(row["group"])
        yield pcm[round((start - 0.08) * SR) : round(end * SR)], bpm


def compare(model, ese, split):
    # The same 32 known beat positions are deliberately retimed. Only the
    # waveform is given to either detector. A 50 ms window cannot span two beats.
    variants = {
        "original": np.ones(BEATS),
        "ramp": np.linspace(0.9, 1.1, BEATS),
        "step": np.repeat([0.9, 1.1], BEATS // 2),
    }
    stats = {key: np.zeros((2, 4), np.int64) for key in variants}
    for pcm, bpm in clips(model, ese, split):
        source = 0.08 + np.arange(BEATS + 1) * 60 / bpm
        for key, ratio in variants.items():
            reference = 0.08 + np.r_[0, np.cumsum(60 / (bpm * ratio))]
            sample = pcm
            if key != "original":
                t = np.arange(round(reference[-1] * SR)) / SR
                warped = np.interp(t, np.r_[0, reference], np.r_[0, source])
                sample = np.interp(warped * SR, np.arange(len(pcm)), pcm).astype(
                    np.float32
                )
            for i, follow in enumerate((False, True)):
                result = analysis.analyze_pcm(sample, SR, follow_tempo=follow)
                if result.beat_bpms:
                    intervals = 60 / np.asarray(result.beat_bpms)
                else:
                    intervals = 60 / np.repeat(result.bar_bpms, 4)[: result.beats]
                predicted = np.r_[0, np.cumsum(intervals[:-1])] - result.offset
                matches = (
                    np.abs(reference[:-1, None] - predicted) <= TOLERANCE_MS / 1000
                ).sum()
                # The first reference is the cut clip's first known beat.
                # Matching later beats cannot mask a one-beat error here.
                aligned = abs(reference[0] - predicted[0]) <= 0.030
                stats[key][i] += (matches, len(predicted), BEATS, aligned)
    report = {
        "split": split,
        "algorithm_sha256": releases.timing_fingerprint(),
        "groups": int(stats["original"][0, 2] // BEATS),
        "beats": BEATS,
        "tolerance_ms": TOLERANCE_MS,
        "fixed": {},
        "follow": {},
    }
    for key, rows in stats.items():
        for name, (matches, n, count, aligned) in zip(("fixed", "follow"), rows):
            if not count:
                raise ValueError("No eligible clips")
            report[name][key] = {
                "matched": int(matches),
                "predicted": int(n),
                "first_within_30ms": int(aligned),
            }
            print(
                key,
                name,
                "groups",
                count // BEATS,
                "matches/predicted/reference",
                matches,
                n,
                count,
                "beat F1",
                round(2 * matches / (n + count), 5),
                "first beat within 30 ms",
                aligned,
                flush=True,
            )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("ese", type=Path)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--output", type=Path, help="Write a timing scorecard")
    args = parser.parse_args()
    result = compare(args.model, args.ese, args.split)
    if args.output:
        args.output.write_text(json.dumps(result, indent=2) + "\n", "utf-8")
