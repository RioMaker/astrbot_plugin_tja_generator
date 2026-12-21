"""R10 combines R8 rhythm proposals and the CPU Audio8-M graph on eight bars."""

import hashlib
import json
from dataclasses import replace
from functools import cached_property
from pathlib import Path

import numpy as np

from .. import audio8m, rhythm_lm
from ..audio8 import (
    ASSETS,
    CENTER_VALID,
    TICKS,
    TICKS_PER_BEAT,
    AudioEightModel,
    Window,
    _sigmoid,
)
from ..chart import ChartConfigError, audio_difficulty_constant
from ..first8 import CELLS
from ..releases import RHYTHM_LM
from . import bursts, palette, phrasing, timing


def _retain(before, after):
    # Keep the color of surviving hits, taking their size from the new spacing.
    shared = (before > 0) & (after > 0)
    return np.where(shared, 1 + (before - 1) % 2 + 2 * (after >= 3), after).astype(
        np.int8
    )


def _straight_grid(options):
    # The phrase model was validated on straight sixteenths. An explicit
    # restriction may thin this grid, but never silently replace a triplet grid.
    if options.auto_sections:
        choices = set(options.allowed_subdivisions or (16,)) & {4, 8, 16}
        if choices:
            return max(choices)
    elif options.subdivision in (4, 8, 16):
        return options.subdivision
    raise ChartConfigError(
        "R10 测试版支持自动直拍或固定 4、8、16 分。其他细分请选 R8 或 R9。"
    )


class PhraseDecoder:
    def __init__(self, model):
        raw = (
            Path(__file__).with_name("recipe.json").read_bytes().replace(b"\r\n", b"\n")
        )
        if hashlib.sha256(raw).hexdigest() != model.release.phrase_recipe:
            raise ValueError("R10 乐句配置校验失败")
        self.cfg = json.loads(raw)
        self.model = model
        self.r8 = AudioEightModel(RHYTHM_LM)

    @property
    def session(self):
        return self.model._joint

    @cached_property
    def tables(self):
        # The last prefix level enumerates whole red/blue motifs. Reuse
        # R8's training counts, with one pseudocount per possible pattern.
        raw = (ASSETS / RHYTHM_LM.extras / "palette.json").read_bytes()
        if hashlib.sha256(raw).hexdigest() != RHYTHM_LM.palette:
            raise ValueError("R10 配色统计校验失败")
        tables = {}
        for length, counts in json.loads(raw)["counts"].items():
            n = int(length)
            leaves = np.asarray(counts, dtype=float)[2 ** (n - 1) :].reshape(-1) + 1
            tables[n] = palette.word_bits(n), np.log(leaves / leaves.sum())
        return tables

    @cached_property
    def priors(self):
        return palette.priors(self)

    def _refine(self, win, live, old, chart, level, cond, seed):
        cfg = self.cfg
        _, frames, prob, ctx = win
        bpm = chart.bpm
        spec = cfg["skeleton"]
        budget = max(1, round(float(prob[live].sum()) * spec["source"]["scale"]))
        pattern = rhythm_lm.decode_window(
            prob,
            live,
            self.r8._rhythm,
            constant=level,
            seed=seed,
            budget=budget,
            rhythm_temp=spec["source"]["temp"],
            calib_weight=0.45,
        )
        active = ((pattern & (prob >= spec["lo"])) | (prob >= spec["hi"])) & live
        if not active.any():
            active = pattern
        if not active.any():
            return old
        initial = np.where(active, np.maximum(old, 1), 0).astype(np.int8)
        fixed = timing.vary(initial, prob, live, **cfg["rhythm"])
        joint = audio8m.build_condition_vector(bpm, chart.course, level, chart.level)
        colors = cfg["palette"]

        # Repeated masks have identical ONNX inputs. Keep this cache local to
        # the window so concurrent requests never share audio or predictions.
        cache = {}

        def paint(mask):
            key = mask.tobytes()
            if key not in cache:
                src = np.where(mask, np.maximum(initial, 1), 0).astype(np.int8)
                base, delta = palette.normal(
                    self.session, frames, joint, bpm, src, old, colors, self.tables
                )
                gru = palette.gru_scores(self, src, ctx, cond, seed)
                fresh = palette.fuse(base, old, delta, gru, self.priors, cfg["fusion"])
                cache[key] = fresh, delta, gru
            return cache[key]

        full = paint(fixed)[0]
        signal = timing.features(prob, frames, live, level)
        adaptive = _retain(
            full, paint(timing.adapt(full, signal, **cfg["adaptive"]))[0]
        )
        mask = timing.correct(timing.events(adaptive, signal), **cfg["timing"])
        fresh, delta, first = paint(mask)
        held = _retain(adaptive, fresh)

        # GRU scores condition only on attack positions. Average three draws
        # and reuse them when the full-bar guard leaves the hit map intact.
        def confidence(notes, first):
            a, b = (
                palette.gru_scores(self, notes, ctx, cond, seed + k)
                for k in (1087, 2069)
            )
            return (first + a + b) / 3.0

        blue = confidence(held, first)
        refined = palette.recolor(held, old, delta, blue, self.priors, cfg["color"])
        z = bursts.guard(adaptive, refined, bpm)
        if not np.array_equal(z > 0, mask):
            blue = confidence(z, palette.gru_scores(self, z, ctx, cond, seed))
        paths = bursts.conditional(self, z, ctx, cond)
        work = bursts.fields(
            z,
            bursts.protected(z, refined),
            np.zeros_like(blue),
            blue,
            paths,
            self.priors,
        )
        base = bursts.paint(z, work, cfg["chosen"])

        probe = phrasing.blind(self, frames, joint)
        recipe, settings = cfg["selected"], cfg["settings"]
        inputs = (base, prob, frames, live, blue, bpm, probe, recipe)
        previous = phrasing.select(phrasing.prepare(*inputs), recipe, None)
        guided = phrasing.prepare(*inputs, **settings["prepare"])
        moves = []
        stage = phrasing.select(
            guided, recipe, settings["gate"], settings["cadence"], moves
        )
        plan = phrasing.options(stage, moves, prob, live, bpm, guided[2], probe, level)
        corrected = phrasing.correct(plan, **settings["density"])
        return phrasing.tint(
            phrasing.prepare_tint(previous, corrected, moves, blue, probe),
            **settings["tint"],
        )

    def _apply_size_style(self, notes, frames, chart, level, style):
        # Size controls must not affect which phrases were selected or their colors.
        if style == "natural":
            return notes
        small = np.where(notes >= 3, notes - 2, notes)
        if style == "off":
            return small
        condition = audio8m.build_condition_vector(
            chart.bpm, chart.course, level, chart.level
        )
        active = notes > 0
        c = np.asarray(condition, np.float32).reshape(29).copy()
        c[21:] = active.reshape(8, 48).sum(1) / 16.0
        logits = palette.forward(
            self.session, frames, c, np.where(active, audio8m.MASK_TOKEN, 0)
        )
        _, margin = palette.margins(logits)
        threshold = self.cfg["palette"]["size_threshold"]
        if style == "restrained":
            big = (notes >= 3) & (margin >= threshold + 2.0)
        else:
            big = (notes >= 3) | (
                palette.playable(active, chart.bpm) & (margin >= threshold - 2.0)
            )
        return small + 2 * big.astype(np.int8)

    def generate(self, mel, chart, options, seed):
        grid = _straight_grid(options)
        level = audio_difficulty_constant(options.source_constant, chart.level)
        local_options = replace(
            options,
            subdivision=grid,
            bar_subdivisions=None,
            auto_sections=False,
            big_style="natural",
        )
        result = np.zeros(chart.beats * TICKS_PER_BEAT, np.int8)
        for base in range(0, len(result), TICKS):
            n = min(TICKS, len(result) - base)
            frames, bpm = self.model._window_ticks(mel, chart, base, n)
            # Pad the final phrase for the networks only. Keep rests beyond
            # the requested end, even if the audio file continues.
            frames[0, n:] = 0
            valid = frames[0, :, CENTER_VALID] > 0
            live = valid & (np.arange(TICKS) % (CELLS // grid) == 0)
            if not live.any():
                continue
            local = replace(
                chart, bpm=bpm, beats=32, beat_bpms=None, bar_bpms=None, meter_units=()
            )
            cond = self.r8.condition(local, local_options)
            logits, ctx = self.r8._runtime[0].run(
                None, {"frames": frames, "cond": cond}
            )
            prob = _sigmoid(logits[0])
            window = Window(0, frames, prob, ctx)
            old = self.r8._decode(
                [window], local, local_options, seed + base, cond, raw_tokens=True
            )
            if not old.any():
                continue
            notes = self._refine(window, live, old, local, level, cond, seed + base)
            notes = self._apply_size_style(
                notes, frames, local, level, options.big_style
            )
            if ((notes > 0) & ~live).any() or notes.min() < 0 or notes.max() > 4:
                raise ValueError("R10 乐句超出允许的落点范围")
            result[base : base + n] = notes[:n]

        # Actual tempo can differ from a window average. Recheck both sides
        # of every join without moving hits or changing their colors.
        hits = np.flatnonzero(result)
        if len(hits) > 1:
            times = np.array([chart.seconds_at(int(t) / CELLS) for t in hits])
            near = (np.diff(hits) <= 3) | (np.diff(times) < 0.105 - 1e-9)
            blocked = hits[np.r_[near, False] | np.r_[False, near]]
            result[blocked[result[blocked] >= 3]] -= 2
        return result.tolist()
