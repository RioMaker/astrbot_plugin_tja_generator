"""C-series specialist for overtaking notes in normal TJA scrolling."""

from __future__ import annotations

from dataclasses import replace
from functools import cached_property

import numpy as np

from .chart import ChartConfigError, ChartRequest, notes_in_bars
from .first8 import MODEL_DIR, load_cpu_session


def candidates(pos: np.ndarray, notes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """One row per adjacent pair, from 24th to quarter. No scroll input."""
    gaps = np.diff(pos)
    idx = np.flatnonzero((gaps >= 1 / 24 - 1e-8) & (gaps <= 0.25 + 1e-8))
    # Include two neighbours on either side of the pair.
    context = idx[:, None] + np.arange(6)
    colors = np.pad(notes, 2)[context]
    rhythm = np.pad(gaps, 2, constant_values=1)[context[:, :-1]]
    phase = np.rint(pos[idx] * 48).astype(int)
    x = np.column_stack(
        (
            colors % 2,
            colors >= 3,
            colors == 0,
            np.minimum(rhythm * 4, 1),
            rhythm <= 1 / 16 + 1e-8,
            (colors[:, 2] % 2) != (colors[:, 3] % 2),
            phase % 12 == 0,
            phase % 6 == 0,
            phase % 3 == 0,
            np.eye(4)[(phase // 12) % 4],
        )
    )
    return idx, x.astype(np.float32)


def calibrated_ratio(log2_ratio):
    """Shrink toward the train median (2x) in log space before lane limits."""
    return np.exp2(np.clip((log2_ratio + 1) / 2, 0, 1))


class Overtake:
    code = "C1"
    name = f"{code} · 超车"
    aliases = ("超车",)
    required_division = None
    description = "用 #SCROLL 让快音符追过慢音符，保留原有节奏和鼓色。"
    run = "20261214-162805-overtake"
    weights = MODEL_DIR / "overtake" / run / "overtake.onnx"
    sha256 = "5d92f081c5c6d0c7dc73b25f78ce5289be2ad74538d381e9e56548fe83197660"

    @cached_property
    def network(self):
        try:
            return load_cpu_session(self.weights, self.sha256)
        except (OSError, ValueError) as exc:
            raise ChartConfigError(
                f"{self.code} 模型文件缺失或校验失败。请联系管理员，或去掉模型参数。"
            ) from exc

    def _predict(self, chart, bars, constant):
        network = self.network
        hits = notes_in_bars(bars, chart.last_measure_beats)
        pos = np.array([p for p, _ in hits])
        kinds = np.array([int(note) for _, note in hits])
        scrolls = np.ones(len(hits))
        idx, features = candidates(pos, kinds)
        if not len(idx):
            return scrolls
        (scores,) = network.run(None, {"pairs": features})
        if scores.shape != (len(idx), 2) or not np.isfinite(scores).all():
            raise ChartConfigError(f"{self.code} 模型输出异常，请联系管理员。")

        # Prefer high-scoring pairs. Limit the frequency independently in
        # each eight-bar window and keep space even across window boundaries.
        limit = max(1, min(7, round(constant - 4)))
        spacing = 0.75 if constant >= 9 else 1.25
        taken = np.zeros(len(hits), bool)
        counts = np.zeros((chart.measures + 7) // 8, int)
        bpms = np.asarray(chart.bar_bpms or (chart.bpm,))
        tempo = bpms[np.minimum(pos.astype(int), len(bpms) - 1)]
        speeds = calibrated_ratio(scores[:, 1])
        for row in np.argsort(-scores[:, 0], kind="stable"):
            i = idx[row]
            start, end = pos[i], pos[i + 1]
            window = int(start) // 8
            if taken[i] or counts[window] >= limit:
                continue
            if tempo[i] != tempo[i + 1]:
                continue
            # The earlier note approaches faster, then passes the later
            # one at x = gap * speed / (speed - 1) bars from the hit line.
            # Clamp the learned log2 ratio so x stays well inside the lane.
            gap = end - start
            low = max(1.2, 0.68 / (0.68 - gap))
            high = 0.2 / (0.2 - gap) if gap < 0.1 else 2.0
            scrolls[i] = round(min(high, max(low, float(speeds[row]))), 2)
            counts[window] += 1
            left = np.searchsorted(pos, start - spacing, side="right")
            right = np.searchsorted(pos, start + spacing)
            taken[left:right] = True
        return scrolls

    def apply(self, chart: ChartRequest, result: dict, constant: float) -> dict:
        scrolls = self._predict(chart, result["bars"], constant)
        hits = np.flatnonzero(scrolls > 1).tolist()
        rendered = replace(chart, hit_scrolls=tuple(scrolls.tolist()))
        return dict(
            result,
            base_model=result["model"],
            base_version=result.get("model_version"),
            model=self.run,
            model_name=self.name,
            model_version=self.code,
            overtake_hits=hits,
            hit_scrolls=rendered.hit_scrolls,
            tja=rendered.render_tja(result["bars"]),
        )
