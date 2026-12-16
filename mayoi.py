"""里魔宵月 M1. A request-local meter planner and a recurrent event decoder."""

from __future__ import annotations

import hashlib
import json
import math
import secrets
from dataclasses import replace
from fractions import Fraction
from functools import cached_property, lru_cache
from pathlib import Path

import numpy as np

from .audio_analysis import ANALYSIS_SAMPLE_RATE
from .chart import ChartConfigError, ChartRequest, audio_difficulty_constant


class Mayoi:
    name = "里魔宵月"
    aliases = ()
    version = "M1"
    run = "20261216-111011-mayoi"
    description = "独立生成变拍、非均分打距和鼓色。定数控制疏密，音频提供速度和强弱。"
    min_bpm = 55
    default_bpm = 105
    sha256 = "479cd32d8a03eba61b764a9de1bf64db12a36234397a249b127f0822b5682148"
    directory = Path(__file__).resolve().parent / "models" / "mayoi" / run

    @cached_property
    def _assets(self):
        # Keep an unavailable/corrupt specialist isolated from normal requests.
        from .first8 import load_cpu_session

        def checked(filename, digest):
            raw = (self.directory / filename).read_bytes()
            if hashlib.sha256(raw).hexdigest() != digest:
                raise ValueError(f"里魔宵月模型校验失败：{filename}")
            return json.loads(raw)

        meta = checked(
            "manifest.json",
            "eaec99eb8aa28a3b0bb2e5cb27dfcddca5b7ff77b76ebc0295fc57f2e22467bf",
        )
        checks = meta["checksums"]
        if meta["run"] != self.run or checks["mayoi.onnx"] != self.sha256:
            raise ValueError("里魔宵月模型版本不匹配")
        counts = checked("planner.json", checks["planner.json"])
        vocab = checked("vocab.json", checks["vocab.json"])
        gaps = tuple(map(Fraction, vocab[2:]))
        session = load_cpu_session(self.directory / "mayoi.onnx", self.sha256)
        return session, counts, gaps

    def generate(self, chart: ChartRequest, options) -> dict:
        if options.allowed_subdivisions:
            raise ChartConfigError("里魔宵月不支持固定细分限制。")
        seed = secrets.randbits(32) if options.seed == -1 else options.seed
        session, counts, gaps = self._assets
        rng = np.random.default_rng(seed)
        plan = _plan(chart, counts, rng, options)
        decoder = _Decoder(session, gaps, rng, options.temperature)
        bars = [decoder.bar(*part) for part in plan]
        lengths = tuple(p[0] for p in plan)
        output = replace(chart, meter_units=lengths)
        return {
            "tja": output.render_tja(bars),
            "bars": bars,
            "meter_units": lengths,
            "model": self.run,
            "model_name": self.name,
            "model_version": self.version,
            "seed": seed,
            "beats": chart.beats,
            "hits": sum(len(b) - b.count("0") for b in bars),
            "audio_name": chart.audio_name,
        }


def _plan(chart, counts, rng, options):
    """Sample observed (meter, texture, density) transitions with marginal backoff."""
    labels = list(counts["ref:all"])
    total = chart.beats * 4  # sixteenth-note units
    cursor = 0
    prev = "start"
    parts = []
    db = []
    constant = audio_difficulty_constant(options.source_constant, chart.level)
    pcm = options.audio_pcm
    while cursor < total:
        phase = cursor / total
        section = counts.get("ref:f" + str(int(phase * 4)), {})
        meter = counts.get("ref:m" + prev.split("|")[0], {})
        transition = counts.get("ref:" + prev, {})
        base = counts.get("base:" + prev, {})
        weights = []
        for label in labels:
            w = counts["ref:all"][label] ** 0.66
            w *= 1 + 1.2 * section.get(label, 0)
            w *= 1 + 0.9 * meter.get(label, 0)
            w *= 1 + 1.9 * min(1, transition.get(label, 0))
            w *= 1 + 0.25 * math.log1p(base.get(label, 0))
            weights.append(w * (4.4 if "|3|" in label else 0.8))
        prev = labels[rng.choice(len(labels), p=np.array(weights) / sum(weights))]
        q, mode, rate = prev.split("|")
        units = min(int(Fraction(q) * 4), total - cursor)
        if total - cursor - units < 4:
            units = total - cursor  # absorb a sub-beat tail
        start, end = cursor / 16, (cursor + units) / 16
        t0, t1 = chart.seconds_at(start), chart.seconds_at(end)
        peak = max(
            chart.bpm_at(i / 4) for i in range(cursor // 4, (cursor + units + 3) // 4)
        )
        density = float(rate) * (constant / 10) ** 1.35
        if pcm is not None:
            a, b = (
                max(0, round((t - chart.offset) * ANALYSIS_SAMPLE_RATE))
                for t in (t0, t1)
            )
            samples = pcm[a:b]
            db.append(
                10 * math.log10(1e-10 + float(np.mean(samples * samples)))
                if samples.size
                else -100
            )
        parts.append(
            [units, int(mode), density, phase, chart.bpm_at(start), peak, t1 - t0]
        )
        cursor += units

    mid = float(np.median(db)) if db else 0
    for i, p in enumerate(parts):
        if db and db[i] < max(-62, mid - 24):
            p[2] = 0
            continue
        if db:
            p[2] *= min(1.18, max(0.58, 1 + (db[i] - mid) * 0.038))
            if not i:
                p[2] *= 0.62
        p[2] = min(14.5, max(1.5, p[2]))
    return parts


def _controls(bpm, span, pos, rate, mode, phase, hand, run, same):
    """22 conditioning values, in the training encoder's order."""
    angle = pos * math.tau
    left = span - pos
    return np.array(
        [
            [
                (bpm - 155) / 65,
                span / 4,
                pos / span,
                min(2, left),
                math.sin(angle),
                math.cos(angle),
                abs(pos - round(pos)) < 1e-6,
                abs(pos * 2 - round(pos * 2)) < 1e-6,
                abs(pos * 4 - round(pos * 4)) < 1e-6,
                pos < 1e-6,
                0 < left < 0.26,
                (round(rate) - 6) / 4,
                mode == 0,
                mode == 1,
                mode == 2,
                mode == 3,
                1,
                phase,
                mode == 2,
                hand,
                min(8, run) / 8,
                min(8, same) / 8,
            ]
        ],
        dtype=np.float32,
    )


@lru_cache(maxsize=24)
def _grid(gaps, ticks, minimum):
    """Exact reachability to the barline. No rounding or end-of-bar fill hits."""
    steps = [int(d * ticks) if ticks % d.denominator == 0 else 0 for d in gaps]
    choices = [(j, n) for j, n in enumerate(steps, 2) if n >= minimum]
    # Each lookup table is shared across requests and contains no song data.
    legal = [()]
    for left in range(1, ticks * 8 + 1):
        legal.append(
            tuple(
                item
                for item in choices
                if item[1] == left or (item[1] < left and legal[left - item[1]])
            )
        )
    return legal


def _initial():
    return np.zeros((1, 80), dtype=np.float32), 0, 5, 0, 0, 0


class _Decoder:
    def __init__(self, session, gaps, rng, temperature):
        self.session = session
        self.rng = rng
        self.gaps = gaps
        self.temperature = temperature
        self.state = _initial()
        self.last = None

    def _sample(self, logits):
        p = np.exp(logits - max(logits))
        return int(self.rng.choice(len(p), p=p / p.sum()))

    def bar(self, units, mode, rate, phase, bpm, peak, seconds):
        if not rate:
            self.state = _initial()
            self.last = None
            return "0"
        # Each grid includes all sixteenth boundaries plus either fine straight,
        # quintuplet or septuplet intervals. Select the best complete candidate.
        pool = []
        for ticks in self.rng.permutation([96, 120, 168] if mode == 3 else [96, 120])[
            :2
        ]:
            ticks = int(ticks)
            legal = _grid(self.gaps, ticks, math.ceil(peak * 0.058 * ticks / 60))
            size = units * ticks // 4
            if not legal[size]:
                continue
            notes, state, unusual, longest = self._candidate(
                size, legal, ticks, bpm, rate, mode, phase
            )
            n = len(notes)
            if not n:
                continue
            stride = math.gcd(size, *(i for i, _ in notes))
            digits = ["0"] * (size // stride)
            for i, k in notes:
                digits[i // stride] = str(k)
            bar = "".join(digits)
            score = -3.2 * abs(n - rate * seconds) / max(rate * seconds, 3)
            if mode == 3:
                score += min(4, unusual) * 0.56 - (1.1 if not unusual else 0)
            score -= 0.18 * max(0, longest - 5) + 1.5 * (bar == self.last)
            pool.append((score + self.rng.normal(0, 0.18), bar, state))
        if not pool:
            raise ChartConfigError("里魔宵月无法在当前速度下完成这个小节。")
        _, self.last, self.state = max(pool, key=lambda item: item[0])
        return self.last

    def _candidate(self, size, legal, ticks, bpm, rate, mode, phase):
        h, prev, pc, hand, run, same = self.state
        notes = []
        pos = unusual = longest = 0
        wanted = bpm * ticks / (60 * rate)
        while pos < size:
            controls = _controls(
                bpm, size / ticks, pos / ticks, rate, mode, phase, hand, run, same
            )
            gap, colors, h = self.session.run(
                None,
                {
                    "prev_duration": np.array([prev], np.int64),
                    "prev_note": np.array([pc], np.int64),
                    "controls": controls,
                    "state": h,
                },
            )
            choices = legal[size - pos]
            scores = []
            for j, step in choices:
                d = self.gaps[j - 2]
                score = float(gap[0, j]) / self.temperature - 0.65 * abs(
                    math.log(step / wanted)
                )
                if mode == 3 and 12 % d.denominator and step * 8 != ticks:
                    score += 0.45 if unusual else 1.5
                    if d.denominator in (5, 7):
                        score += 0.75
                    if j == prev and run < 5:
                        score += 0.68
                if mode == 2 and step * 8 == ticks:
                    score += 0.7
                if run > 9 and j == prev:
                    score -= min(2.5, 0.22 * (run - 9))
                if step > ticks and rate >= 5:
                    score -= 2
                scores.append(score)
            j, step = choices[self._sample(np.array(scores))]
            probs = colors[j].astype(float) / self.temperature
            # Token zero represents a leading rest, not an empty ending.
            if pos or rate > 6 or step == size:
                probs[0] = -np.inf
            if pc in (3, 4) or step < ticks * 0.24 or rate > 8:
                probs[3:] -= 3
            if same >= 5:
                probs[[1, 3] if pc % 2 else [2, 4]] -= min(3, 0.55 * (same - 4))
            k = self._sample(probs)
            if k:
                notes.append((pos, k))
                hand = 1 - hand
                unusual += int(12 * step % ticks != 0 and 8 * step != ticks)
            run = run + 1 if prev == j else 1
            same = (same + 1 if pc and pc % 2 == k % 2 else 1) if k else 0
            longest = max(longest, same)
            pc, prev = k, j
            pos += step
        return notes, (h, prev, pc, hand, run, same), unusual, longest
