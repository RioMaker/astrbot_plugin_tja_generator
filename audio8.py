"""CPU inference for the 20261212 Audio8 placement and color graphs."""

from __future__ import annotations

import hashlib
import itertools
import secrets
from functools import cached_property
from pathlib import Path
from typing import NamedTuple

import numpy as np

from . import audio8m, calibration, peak, r7_pack, rhythm_lm, sections
from .accents import resize_notes
from .audio_analysis import ANALYSIS_SAMPLE_RATE, AudioAnalysisError, decode_mono_pcm
from .chart import BEATS_PER_MEASURE, ChartRequest, audio_difficulty_constant
from .coloring import recolor
from .first8 import (
    CELLS,
    MODEL_DIR,
    GenerationOptions,
    _compact_dense_bar,
    load_cpu_session,
)
from .releases import LEGACY, AudioRelease

ASSETS = MODEL_DIR / "audio8"
HOP, N_FFT, MELS = 220, 1024, 80
DIM = MELS + 4
FPS = ANALYSIS_SAMPLE_RATE / HOP
WINDOW = np.hanning(N_FFT).astype(np.float32)
BARS = 8
TICKS = BARS * CELLS
TICKS_PER_BEAT = CELLS // BEATS_PER_MEASURE
FRAME_OFFSETS = (-0.020, 0.0, 0.020)
CENTER_VALID = 2 * DIM + 1
HISTORY = 4
MAX_GAP = 13


def _filters() -> tuple[np.ndarray, np.ndarray]:
    # Match audio_features.py from the training run, including unit-sum filters.
    limits = np.geomspace(730.0, 11500.0, MELS + 2) - 700.0
    bins = np.fft.rfftfreq(N_FFT, 1.0 / ANALYSIS_SAMPLE_RATE)[:, None]
    left = (bins - limits[:-2]) / (limits[1:-1] - limits[:-2])
    right = (limits[2:] - bins) / (limits[2:] - limits[1:-1])
    weights = np.maximum(0.0, np.minimum(left, right))
    return (weights / weights.sum(axis=0)).astype(np.float32), limits[1:-1]


BANK, CENTERS = _filters()


def features(pcm: np.ndarray) -> np.ndarray:
    """Normalize log Mel, three onset bands and log RMS once per decoded track."""
    x = np.asarray(pcm, dtype=np.float32)
    if x.ndim != 1 or x.size < ANALYSIS_SAMPLE_RATE // 10 or not np.isfinite(x).all():
        raise AudioAnalysisError("音频过短或采样无效，无法生成谱面。")
    if np.max(np.abs(x)) < 1e-5:
        raise AudioAnalysisError("音频为静音，请更换音频。")
    padded = np.pad(x, (N_FFT // 2, N_FFT // 2 - 1))
    frames = np.lib.stride_tricks.sliding_window_view(padded, N_FFT)[::HOP]
    values = np.empty((len(frames), DIM), dtype=np.float32)
    for i in range(0, len(frames), 1024):
        f = frames[i : i + 1024]
        spec = np.abs(np.fft.rfft(f * WINDOW, axis=1)).astype(np.float32, copy=False)
        block = values[i : i + len(f)]
        block[:, :MELS] = np.log1p(10.0 * (spec @ BANK))
        block[:, -1] = 0.5 * np.log(1e-10 + np.mean(f * f, axis=1))
    flux = np.maximum(0, np.diff(values[:, :MELS], axis=0))
    cuts = np.searchsorted(CENTERS, [250, 2000])
    values[0, MELS:-1] = 0
    for j, band in enumerate(np.split(flux, cuts, axis=1)):
        values[1:, MELS + j] = band.mean(axis=1)
    values -= values.mean(axis=0, dtype=np.float64)
    values /= np.maximum(values.std(axis=0, dtype=np.float64), 1e-4)
    if not np.isfinite(values).all():
        raise AudioAnalysisError("无法提取音频特征，请更换音频。")
    # The training cache was rounded to float16 before interpolation.
    return np.clip(values, -8, 8).astype(np.float16)


def features_at_ticks(
    mel: np.ndarray, start: float, bpm: float, *, times=None
) -> np.ndarray:
    """Interpolate three 84-channel frames with one validity bit apiece."""
    if times is None:
        times = start + np.arange(TICKS) * (5.0 / bpm)
    idx = (times[:, None] + np.asarray(FRAME_OFFSETS)) * FPS
    valid = (idx >= 0) & (idx <= len(mel) - 1)
    lo = np.clip(np.floor(idx), 0, len(mel) - 2).astype(np.int64)
    frac = np.clip(idx - lo, 0, 1).astype(np.float32)[..., None]
    result = (1 - frac) * mel[lo].astype(np.float32) + frac * mel[lo + 1].astype(
        np.float32
    )
    result[~valid] = 0.0
    return np.concatenate([result, valid[..., None]], axis=-1).reshape(1, TICKS, -1)


def _sigmoid(logits: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(logits, -80.0, 80.0)))


def _grid_mask(
    scores: np.ndarray,
    grids: tuple[int, ...],
    options: GenerationOptions,
) -> np.ndarray:
    """Keep fixed grids exact. Automatic triplet detection can miss straight beats."""
    mask = np.zeros(len(scores), dtype=bool)
    allow_straight = options.auto_sections and (
        not options.allowed_subdivisions or 16 in options.allowed_subdivisions
    )
    for i, grid in enumerate(grids):
        start = i * CELLS
        stop = start + CELLS
        stride = CELLS // grid
        if allow_straight and grid in (12, 24):
            bar = scores[start:stop]
            if bar[::3].sum() > bar[::stride].sum():
                stride = 3
        mask[start:stop:stride] = True
    return mask


def _select_hits(
    probabilities: np.ndarray, eligible: np.ndarray, budget=None
) -> list[int]:
    """Round the predicted mass on the allowed grid, then take the best locations."""
    candidates = np.flatnonzero(eligible)
    scores = probabilities[candidates]
    if budget is None:
        budget = round(float(scores.sum()))
    if budget <= 0:
        return []
    blocked = np.zeros_like(eligible)
    hits = []
    for tick in candidates[np.argsort(-scores, kind="stable")]:
        if blocked[tick]:
            continue
        hits.append(int(tick))
        # The mixed grid allows both straight and triplet hits, two ticks apart.
        blocked[max(0, tick - 1) : tick + 2] = True
        if len(hits) == budget:
            break
    return sorted(hits)


class Window(NamedTuple):
    start: int
    frames: np.ndarray
    scores: np.ndarray
    contexts: np.ndarray


class AudioEightModel:
    def __init__(self, release: AudioRelease = LEGACY, data_dir: Path | None = None):
        self.release = release
        self._data_dir = data_dir

    @cached_property
    def _reference(self):
        return AudioEightModel(LEGACY)

    @cached_property
    def _stems(self):
        return r7_pack.load_pack(self._data_dir)

    @cached_property
    def _runtime(self):
        return self.release.load(ASSETS)

    @cached_property
    def _colors(self):
        return self.release.load_colors(ASSETS)

    @cached_property
    def _planner(self):
        return load_cpu_session(
            ASSETS / self.release.section_run / "sections.onnx", self.release.sections
        )

    @cached_property
    def _policy(self):
        return calibration.load(
            ASSETS / self.release.policy_run / "policy.json", self.release.policy
        )

    @cached_property
    def _rhythm(self):
        return rhythm_lm.load(
            ASSETS / self.release.rhythm_run / "rhythm_lm.json", self.release.rhythm
        )

    @cached_property
    def _joint(self):
        directory = ASSETS / self.release.directory
        audio8m.load_manifest(directory, self.release.joint)
        return load_cpu_session(directory / "audio8m.onnx", self.release.joint)

    @cached_property
    def _phrases(self):
        from .r10 import PhraseDecoder

        return PhraseDecoder(self)

    def check_optional_files(self):
        """Detect a damaged optional bundle on startup without instantiating ONNX."""
        if self.release.phrase_recipe:
            self._phrases.r8.check_optional_files()
        if self.release.frontend:
            r7_pack.load_pack(self._data_dir, verify_only=True)
        for folder, name, digest in (
            (
                self.release.directory,
                "placement.onnx",
                self.release.placement if self.release.frontend else "",
            ),
            (
                self.release.directory,
                "color.onnx",
                self.release.color if self.release.frontend else "",
            ),
            (self.release.extras, "palette.json", self.release.palette),
            (self.release.extras, "color_gru.onnx", self.release.gru),
            (self.release.section_run, "sections.onnx", self.release.sections),
            (self.release.policy_run, "policy.json", self.release.policy),
            (self.release.rhythm_run, "rhythm_lm.json", self.release.rhythm),
            (self.release.directory, "audio8m.onnx", self.release.joint),
        ):
            if digest:
                data = (ASSETS / folder / name).read_bytes()
                if hashlib.sha256(data).hexdigest() != digest:
                    raise ValueError(f"Audio8 模型文件校验失败 {name}")
        if self.release.joint:
            audio8m.load_manifest(ASSETS / self.release.directory, self.release.joint)

    def verify(self):
        """Run real graph calls before switching a live instance."""
        if self.release.phrase_recipe:
            self._phrases.r8.verify()
        if self.release.joint:
            (logits,) = self._joint.run(
                None,
                {
                    "audio_frames": np.zeros((1, TICKS, 255), np.float32),
                    "chart_tokens": np.full((1, TICKS), audio8m.MASK_TOKEN, np.int64),
                    "cond": np.zeros((1, audio8m.COND_DIM), np.float32),
                },
            )
            if (
                logits.shape != (1, TICKS, audio8m.NUM_CLASSES)
                or not np.isfinite(logits).all()
            ):
                raise ValueError("Audio8-M 联合模型自检失败")
            return
        channels = 255
        if self.release.frontend:
            nets, planner = self._stems
            self._reference.verify()
            frontend = r7_pack.dependencies()
            frontend.analyze(np.zeros((frontend.RATE, 2), "f"), nets, planner)
            channels += frontend.WIDTH["D"]
        placement, color, _ = self._runtime
        logits, ctx = placement.run(
            None,
            {
                "frames": np.zeros((1, TICKS, channels), np.float32),
                "cond": np.zeros((1, 3), np.float32),
            },
        )
        if (
            logits.shape != (1, TICKS)
            or ctx.shape != (1, TICKS, 24)
            or not (np.isfinite(logits).all() and np.isfinite(ctx).all())
        ):
            raise ValueError("Audio8 落点自检失败")
        (attr,) = color.run(
            None,
            {
                "context": ctx[:, 0],
                "history": np.zeros((1, 4), np.int64),
                "gaps": np.full((1, 4), 13, np.int64),
                "difficulty": np.zeros((1, 1), np.float32),
            },
        )
        if attr.shape != (1, 2) or not np.isfinite(attr).all():
            raise ValueError("Audio8 配色自检失败")
        if self.release.sections:
            sections.predict(self._planner, np.zeros((17, 67), np.float32))
        if self.release.policy:
            calibration.choose(self._policy, np.zeros(10))
        if self.release.rhythm:
            rhythm_lm.decode_window(
                np.full(48, 0.25, dtype=np.float32),
                np.ones(48, dtype=bool),
                self._rhythm,
                constant=8.0,
                seed=17,
            )
        if self.release.palette:
            table, gru = self._colors
            recolor(
                np.arange(0, 27, 3),
                ctx[0, :9],
                np.ones(9, np.int64),
                np.zeros((1, 3), np.float32),
                color,
                table,
                gru,
                seed=17,
                first_draws=np.zeros(9),
                temperature=0.9,
                style="balanced",
            )
        if self.release.adaptive:
            sizes = resize_notes(
                np.array([0, 3, 24]),
                np.array([3, 4, 2]),
                np.array([0, 0.08, 0.7]),
                np.ones(3),
                np.zeros((3, 3)),
                "natural",
            )
            if sizes.tolist() != [1, 2, 4]:
                raise ValueError("Audio8 大饼自检失败")

    def generate(self, chart: ChartRequest, options: GenerationOptions) -> dict:
        if chart.audio_path is None:
            raise AudioAnalysisError("音频模式需要一个参考音频。")
        pcm = options.audio_pcm
        if pcm is None:
            pcm, _ = decode_mono_pcm(chart.audio_path)
        mel = features(pcm)
        return self.generate_features(mel, chart, options)

    @staticmethod
    def condition(chart, options):
        constant = audio_difficulty_constant(options.source_constant, chart.level)
        return np.array(
            [
                [
                    (chart.bpm - 180) / 60,
                    float(chart.course == "Edit"),
                    (constant - 8) / 2,
                ]
            ],
            dtype=np.float32,
        )

    def _first_pass(self, mel, chart, cond):
        """Frozen R1 predictions for R7-D. Reset history every eight bars as in training."""
        rng = np.random.default_rng(17)
        notes = np.zeros((chart.measures * CELLS, 4), dtype=np.float32)
        color = self._reference._runtime[1]
        for base, frames, scores, ctx in self._reference.windows(mel, chart, cond):
            draws = rng.random((TICKS, 2))
            valid = frames[0, : len(scores), CENTER_VALID] > 0
            valid &= np.arange(len(scores)) % 3 == 0
            history = np.zeros((1, HISTORY), dtype=np.int64)
            times = np.full_like(history, -MAX_GAP)
            for tick in _select_hits(scores, valid):
                (attrs,) = color.run(
                    None,
                    {
                        "context": ctx[:, tick],
                        "history": history,
                        "gaps": np.minimum(tick - times, MAX_GAP),
                        "difficulty": cond[:, 2:3],
                    },
                )
                kat, big = draws[tick] < _sigmoid(attrs[0])
                notes[base + tick] = (1, not kat, kat, big)
                history[0, :-1], times[0, :-1] = history[0, 1:], times[0, 1:]
                history[0, -1], times[0, -1] = 1 + int(kat) + 2 * int(big), tick
        return notes

    def windows(self, mel, chart, cond):
        side = None
        if self.release.frontend:
            if chart.audio_path is None:
                raise AudioAnalysisError("R7-D 分轨需要原始音频。")
            frontend = r7_pack.dependencies()
            feat = frontend.extract(chart.audio_path, *self._stems)
            side = frontend.side_inputs(
                feat, chart, lambda: self._first_pass(mel, chart, cond)
            )
        placement = self._runtime[0]
        length = chart.beats * TICKS_PER_BEAT
        variable = chart.beat_bpms or (
            chart.bar_bpms and any(b != chart.bpm for b in chart.bar_bpms)
        )
        for base in range(0, length, TICKS):
            n = min(TICKS, length - base)
            start = base * 5.0 / chart.bpm - chart.offset
            times_at_ticks = None
            local_cond = cond
            if variable:
                # Interpolate the same tempo boundaries exported to TJA. Include
                # the padding of the last inference window at its final tempo.
                first = base // CELLS
                step = TICKS_PER_BEAT if chart.beat_bpms else CELLS
                ticks = np.arange(0, TICKS + 1, step)
                edges = [chart.seconds_at(first + i / CELLS) for i in ticks]
                times_at_ticks = (
                    np.interp(np.arange(TICKS), ticks, edges) - chart.offset
                )
                elapsed = chart.seconds_at((base + n) / CELLS) - edges[0]
                local_cond = cond.copy()
                local_cond[0, 0] = (n * 5 / elapsed - 180) / 60
            frames = features_at_ticks(mel, start, chart.bpm, times=times_at_ticks)
            if np.any(frames[0, :n, CENTER_VALID]):
                inputs = frames
                if side is not None:
                    extra = side[base : base + TICKS]
                    padded = np.pad(extra, ((0, TICKS - len(extra)), (0, 0)))
                    inputs = np.concatenate((frames, padded[None]), axis=-1)
                logits, contexts = placement.run(
                    None, {"frames": inputs, "cond": local_cond}
                )
                scores = _sigmoid(logits[0, :n])
            else:
                scores = np.zeros(n, np.float32)
                contexts = np.zeros((1, n, 24), np.float32)
            yield Window(base, frames, scores, contexts)

    def _plan_hits(self, windows, chart, cond, grids, options, action, seed=17):
        song = sections.describe(windows, chart, cond)
        eligible = song.valid & _grid_mask(song.scores.ravel(), grids, options).reshape(
            song.valid.shape
        )
        scores, budgets, cuts, gogo = sections.arrange(
            self._planner, song, chart, eligible
        )
        target = audio_difficulty_constant(options.source_constant, chart.level)
        if self.release.rhythm:
            selected = rhythm_lm.decode_window(
                scores.ravel(),
                eligible.ravel(),
                self._rhythm,
                constant=target,
                seed=seed,
                bar_budgets=budgets,
                repeat_bars=song.repeat,
            ).reshape(song.scores.shape)
        else:
            selected = np.zeros_like(eligible)
            for i, budget in enumerate(budgets):
                if i and selected[i - 1, -1]:
                    eligible[i, 0] = False
                selected[i, _select_hits(scores[i], eligible[i], budget)] = True
        plan = None
        if self.release.policy:
            state = calibration.describe(
                chart,
                target,
                selected,
                self._policy["anchors"],
                cuts,
                gogo,
                song.repeat,
            )
            if state is not None:
                if action is None:
                    action = self._action(state)
                plan = {
                    "target": target,
                    "action": action,
                    "roles": state.roles,
                    "base_hits": int(selected.sum()),
                    "ideal_hits": state.ideal_hits,
                }
                if self.release.rhythm and action != 0:
                    new_budgets = calibration.target_bar_counts(state, action, selected)
                    selected = rhythm_lm.decode_window(
                        scores.ravel(),
                        eligible.ravel(),
                        self._rhythm,
                        constant=target,
                        seed=seed,
                        bar_budgets=new_budgets,
                        repeat_bars=song.repeat,
                    ).reshape(song.scores.shape)
                elif not self.release.rhythm:
                    selected = calibration.adjust(
                        state, action, selected, eligible, scores, _select_hits
                    )
                selected = calibration.add_bursts(
                    state, chart, options, grids, selected, song, self._policy["bursts"]
                )
        return selected.ravel(), cuts, plan

    def _action(self, state):
        return calibration.choose(self._policy, state.context)

    def generate_features(
        self, mel, chart: ChartRequest, options: GenerationOptions
    ) -> dict:
        """Also used by the offline scorer with the frozen full-song feature cache."""
        seed = secrets.randbits(32) if options.seed == -1 else options.seed
        if self.release.joint:
            return self._generate_joint(mel, chart, options, seed)
        cond = self.condition(chart, options)
        windows = self.windows(mel, chart, cond)
        if self.release.sections and chart.measures > BARS:
            windows = list(windows)
        best = self._decode(windows, chart, options, seed, cond)
        if "calibration" not in best or "peak" not in self._policy:
            return best
        # Only rescore the final colors at inference. The external judge and
        # training dependencies are never needed by AstrBot.
        self.measure_peak(chart, best)
        attempts = 1
        for action in calibration.alternatives(best["calibration"]):
            candidate = self._decode(windows, chart, options, seed, cond, action)
            self.measure_peak(chart, candidate)
            attempts += 1
            if calibration.cost(candidate) < calibration.cost(best):
                best = candidate
            if calibration.cost(best) < 0.15:
                break
        best["calibration"]["attempts"] = attempts
        return best

    def measure_peak(self, chart, result):
        peak.annotate(chart, result, self._policy["peak"])

    def _decode(
        self, windows, chart, options, seed, cond, action=None, *, raw_tokens=False
    ):
        _, color, run = self._runtime
        rng = np.random.default_rng(seed)
        grids = options.bar_subdivisions or (options.subdivision,) * chart.measures
        length = chart.beats * TICKS_PER_BEAT
        notes = ["0"] * length
        positions, vectors, random_draws = [], [], []
        big_logits, onsets, hit_times = [], [], []
        history = np.zeros((1, HISTORY), dtype=np.int64)
        times = np.full((1, HISTORY), -MAX_GAP, dtype=np.int64)
        selected = None
        if self.release.sections and chart.measures > BARS:
            selected, cuts, plan = self._plan_hits(
                windows, chart, cond, grids, options, action, seed
            )
        target_const = audio_difficulty_constant(options.source_constant, chart.level)
        for base, frames, probabilities, contexts in windows:
            n = len(probabilities)
            eligible = frames[0, :n, CENTER_VALID] > 0
            if times[0, -1] == base - 1:
                eligible[0] = False
            draws = rng.random((TICKS, 2))
            if not eligible.any():
                continue
            bar = base // CELLS
            if selected is None:
                eligible &= _grid_mask(
                    probabilities * eligible, grids[bar : bar + BARS], options
                )
                if self.release.rhythm:
                    hits = np.flatnonzero(
                        rhythm_lm.decode_window(
                            probabilities,
                            eligible,
                            self._rhythm,
                            constant=target_const,
                            seed=seed + base,
                        )
                    ).tolist()
                else:
                    hits = _select_hits(probabilities, eligible)
            else:
                hits = np.flatnonzero(selected[base : base + n]).tolist()
            if self.release.adaptive and hits:
                sampled = frames[0, hits].reshape(len(hits), 3, DIM + 1)
                onsets.extend(sampled[:, :, MELS : MELS + 3].max(axis=1))
            for tick in hits:
                position = base + tick
                (attributes,) = color.run(
                    None,
                    {
                        "context": contexts[:, tick],
                        "history": history,
                        "gaps": np.minimum(position - times, MAX_GAP),
                        "difficulty": cond[:, 2:3],
                    },
                )
                kat, big = draws[tick] < _sigmoid(attributes[0])
                note = 1 + int(kat) + 2 * int(big)
                notes[position] = str(note)
                if self.release.palette:
                    positions.append(position)
                    vectors.append(contexts[0, tick])
                    random_draws.append(draws[tick, 0])
                if self.release.adaptive:
                    big_logits.append(attributes[0, 1])
                    hit_times.append(chart.seconds_at(position / CELLS))
                history[0, :-1], times[0, :-1] = history[0, 1:], times[0, 1:]
                history[0, -1], times[0, -1] = note, position

        hits = length - notes.count("0")
        if raw_tokens and not hits:
            return np.zeros(length, np.int8)
        if not hits:
            raise AudioAnalysisError(
                "所选拍段没有可用落点，请检查音频、BPM、偏移和总拍数。"
            )
        diagnostics = {}
        if self.release.palette:
            # Keep R1's size decisions independent of the new color policies.
            palette, gru = self._colors
            ticks = np.asarray(positions, dtype=np.int64)
            colored = recolor(
                ticks,
                np.stack(vectors),
                np.asarray([int(notes[t]) for t in positions]),
                cond,
                color,
                palette,
                gru,
                seed=seed,
                first_draws=np.asarray(random_draws),
                temperature=options.temperature,
                style=options.style,
                color_lm=self._rhythm["color_lm"] if self.release.rhythm else None,
            )
            if self.release.adaptive:
                original = colored >= 3
                colored = resize_notes(
                    ticks,
                    colored,
                    np.asarray(hit_times),
                    np.asarray(big_logits),
                    np.asarray(onsets),
                    options.big_style,
                )
                bpms = chart.beat_bpms or chart.bar_bpms or (chart.bpm,)
                changed_hits = np.flatnonzero(original != (colored >= 3)).tolist()
                diagnostics = {
                    "big_style": options.big_style,
                    "big_before": int(original.sum()),
                    "big_after": int((colored >= 3).sum()),
                    "big_changed": len(changed_hits),
                    "changed_hits": changed_hits,
                    "bpm_range": [min(bpms), max(bpms)],
                    "bpm_changes": sum(a != b for a, b in itertools.pairwise(bpms)),
                    "offset": chart.offset,
                    "duration": chart.duration,
                }
            for t, note in zip(positions, colored):
                notes[t] = str(note)
        if raw_tokens:
            return np.asarray(notes, dtype=np.int8)
        bars = []
        for i in range(0, length, CELLS):
            raw = "".join(notes[i : i + CELLS])
            bars.append(
                _compact_dense_bar(raw)
                if options.bar_subdivisions
                else raw[:: CELLS // options.subdivision]
            )
        if self.release.sections:
            diagnostics["section_run"] = self.release.section_run
            if selected is not None and plan:
                diagnostics["calibration"] = plan
            diagnostics["sections"] = (
                sections.summary(cuts, chart, bars) if selected is not None else []
            )
        return {
            "tja": chart.render_tja(bars),
            "bars": bars,
            "model": run,
            "model_version": self.release.id,
            "model_name": self.release.name,
            "color_style": options.style if self.release.palette else None,
            "temperature": options.temperature if self.release.palette else None,
            "seed": seed,
            "beats": chart.beats,
            "hits": hits,
            "audio_name": chart.audio_name,
            **diagnostics,
        }

    def _window_ticks(self, mel, chart: ChartRequest, base: int, n: int):
        start = base * 5.0 / chart.bpm - chart.offset
        times_at_ticks = None
        local_bpm = chart.bpm
        variable = chart.beat_bpms or (
            chart.bar_bpms and any(b != chart.bpm for b in chart.bar_bpms)
        )
        if variable:
            first = base // CELLS
            step = TICKS_PER_BEAT if chart.beat_bpms else CELLS
            ticks = np.arange(0, TICKS + 1, step)
            edges = [chart.seconds_at(first + i / CELLS) for i in ticks]
            times_at_ticks = np.interp(np.arange(TICKS), ticks, edges) - chart.offset
            elapsed = chart.seconds_at((base + n) / CELLS) - edges[0]
            if elapsed > 0:
                local_bpm = n * 5.0 / elapsed
        frames = features_at_ticks(mel, start, chart.bpm, times=times_at_ticks)
        return frames, local_bpm

    def _sample_joint_tokens(
        self,
        mel,
        chart: ChartRequest,
        options: GenerationOptions,
        seed: int,
        bar_bias: float,
    ) -> list[int]:
        session = self._joint
        grids = options.bar_subdivisions or (options.subdivision,) * chart.measures
        length = chart.beats * TICKS_PER_BEAT
        tokens = [0] * length
        target_const = audio_difficulty_constant(options.source_constant, chart.level)
        temp = audio8m.effective_temperature(options.temperature)
        prev_last_hit = False
        for base in range(0, length, TICKS):
            n = min(TICKS, length - base)
            frames, local_bpm = self._window_ticks(mel, chart, base, n)
            valid = frames[0, :n, CENTER_VALID] > 0
            if not valid.any():
                prev_last_hit = False
                continue
            bar = base // CELLS
            eligible = np.zeros(TICKS, dtype=bool)
            bar_grids = grids[bar : bar + BARS]
            window_mask = _grid_mask(valid.astype(np.float32), bar_grids, options)
            eligible[:n] = valid & window_mask
            if prev_last_hit:
                eligible[0] = False
            if not eligible.any():
                prev_last_hit = False
                continue
            cond = audio8m.build_condition_vector(
                local_bpm, chart.course, target_const, chart.level
            )
            sampled = audio8m.sample_maskgit_onnx(
                session,
                frames,
                cond,
                grid_mask=eligible,
                bar_bias=bar_bias,
                big_style=options.big_style,
                style=options.style,
                temperature=temp,
                seed=seed + base,
            )
            for idx in range(n):
                tokens[base + idx] = int(sampled[idx])
            prev_last_hit = tokens[base + n - 1] > 0
        return tokens

    def _generate_joint(
        self, mel, chart: ChartRequest, options: GenerationOptions, seed: int
    ) -> dict:
        if self.release.phrase_recipe:
            notes_arr = self._phrases.generate(mel, chart, options, seed)
        else:
            notes_arr = self._sample_joint_tokens(
                mel, chart, options, seed, audio8m.DEFAULT_BAR_BIAS
            )
            if not any(notes_arr):
                notes_arr = self._sample_joint_tokens(mel, chart, options, seed, 0.0)
        hits = len(notes_arr) - notes_arr.count(0)
        if not hits:
            raise AudioAnalysisError(
                "所选拍段没有可用落点，请检查音频、BPM、偏移和总拍数。"
            )
        length = chart.beats * TICKS_PER_BEAT
        bars = []
        for i in range(0, length, CELLS):
            raw = "".join(str(x) for x in notes_arr[i : i + CELLS])
            bars.append(
                _compact_dense_bar(raw)
                if options.bar_subdivisions
                else raw[:: CELLS // options.subdivision]
            )
        bpms = chart.beat_bpms or chart.bar_bpms or (chart.bpm,)
        big_count = sum(1 for x in notes_arr if x >= 3)
        return {
            "tja": chart.render_tja(bars),
            "bars": bars,
            "model": self.release.run,
            "model_version": self.release.id,
            "model_name": self.release.name,
            "color_style": options.style,
            "temperature": options.temperature,
            "seed": seed,
            "beats": chart.beats,
            "hits": hits,
            "audio_name": chart.audio_name,
            "big_style": options.big_style,
            "big_before": big_count,
            "big_after": big_count,
            "big_changed": 0,
            "bpm_range": [min(bpms), max(bpms)],
            "bpm_changes": sum(a != b for a, b in itertools.pairwise(bpms)),
            "offset": chart.offset,
            "duration": chart.duration,
        }
