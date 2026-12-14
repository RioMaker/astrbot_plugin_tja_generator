"""Swift32 learns which straight sixteenths to follow with a small don or kat."""

from __future__ import annotations

from functools import cached_property

import numpy as np

from .chart import ChartConfigError, ChartRequest
from .first8 import MODEL_DIR, _compact_dense_bar, load_cpu_session

# 96 is the smallest common grid for Audio8 / First8 (48) and 32nd notes.
CELLS = 96
STEP = CELLS // 16
HALF = STEP // 2


def candidates(bars: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Read 4/4 bars with the odd 32nd labels hidden, also during training.

    One sample per small, straight anchor. Keep existing triplets and other
    intervening notes intact. Only the 16th-note context enters the network.
    """
    slots = bars.reshape(-1, 16, STEP)
    coarse = slots[:, :, 0]
    small = (coarse == 1) | (coarse == 2)
    free = ~slots[:, :, [1, 2, 4, 5]].any(axis=2)
    row, phase = np.nonzero(small & free)
    around = np.lib.stride_tricks.sliding_window_view(
        np.pad(coarse, ((0, 0), (4, 5))), 10, axis=1
    )[row, phase]
    eye = np.eye(4, dtype=np.float32)
    features = np.concatenate(
        (around == 1, around == 2, around >= 3, eye[phase % 4], eye[phase // 4]),
        axis=1,
    )
    return row * CELLS + phase * STEP + HALF, features


def _expanded(chart: ChartRequest, bars: list[str]) -> np.ndarray:
    """Lift compact bars losslessly. The last bar can end after 1, 2 or 3 beats."""
    grid = np.zeros((chart.measures, CELLS), dtype=np.uint8)
    for i, bar in enumerate(bars):
        length = min(4, chart.beats - 4 * i) * (CELLS // 4)
        if not bar or length % len(bar):
            raise ValueError("无法无损转换基础谱网格")
        grid[i, : length : length // len(bar)] = (
            np.frombuffer(bar.encode(), np.uint8) - 48
        )
    return grid


class Swift32:
    # Swift, generation 1. The public code is independent of the training archive.
    code = "S1"
    name = f"{code} · 32 分短连"
    aliases = ("swift32", "雨燕")
    required_division = 32
    description = "按前后鼓点加入 32 分短连，实际难度可能升高。"
    run = "20261214-151221-swift32"
    weights = MODEL_DIR / "swift32" / run / "swift32.onnx"
    sha256 = "1c7e37b94a618d54d4434961d5b8d93441f36ebf64dbf9aa0303a5790c9d1a38"

    @cached_property
    def network(self):
        try:
            return load_cpu_session(self.weights, self.sha256)
        except (OSError, ValueError) as exc:
            raise ChartConfigError(
                f"{self.code} 模型文件缺失或校验失败。请联系管理员，或去掉模型参数。"
            ) from exc

    def _predict(self, grid: np.ndarray, constant: float) -> np.ndarray:
        """Rank by learned placement, with breathing room between short bursts."""
        network = self.network
        pos, features = candidates(grid)
        flat = grid.ravel()
        hits = np.flatnonzero(flat)
        # Require a following hit within an eighth, including across bar lines.
        # This also keeps insertions inside the usable audio and the partial tail.
        following = np.searchsorted(hits, pos)
        mask = following < len(hits)
        pos, features = pos[mask], features[mask]
        gap = hits[following[mask]] - pos
        # Keep a half beat clear of big notes, including adaptive accents.
        near_big = np.convolve(flat >= 3, np.ones(25, np.int8), mode="same")
        mask = (gap >= HALF) & (gap <= 9) & (near_big[pos] == 0)
        pos = pos[mask]
        if not len(pos):
            return pos
        (logits,) = network.run(None, {"rhythm": features[mask]})
        if logits.shape != (len(pos), 2) or not np.isfinite(logits).all():
            raise ChartConfigError(f"{self.code} 模型输出异常，请联系管理员。")
        # The classifier was trained with balanced classes. This deliberately
        # favors 32nds over their very low prevalence in the source charts.
        rate = np.clip((constant - 4) * 0.025, 0.03, 0.15)
        window = 8 * CELLS
        budget = np.maximum(1, np.rint(np.bincount(hits // window) * rate))
        counts = np.zeros(len(budget), dtype=int)
        blocked = np.zeros(flat.size, bool)
        selected = []
        spacing = CELLS // (4 if constant >= 9 else 2)
        for i in np.argsort(-logits[:, 0], kind="stable"):
            p = pos[i]
            w = p // window
            # Sparse phrases often have no strong candidate. Use at most
            # a third of the allowance (rounded up) on weaker predictions.
            limit = budget[w] if logits[i, 0] >= 0 else budget[w] / 3
            if not blocked[p] and counts[w] < limit:
                flat[p] = 1 + int(logits[i, 1] > 0)
                selected.append(p)
                counts[w] += 1
                blocked[max(0, p - spacing + 1) : p + spacing] = True
        return np.array(selected, dtype=np.int64)

    def apply(self, chart: ChartRequest, result: dict, constant: float) -> dict:
        grid = _expanded(chart, result["bars"])
        before = np.flatnonzero(grid)
        added = self._predict(grid, constant)
        bars = result["bars"].copy()
        for i in np.unique(added // CELLS):
            length = min(4, chart.beats - 4 * i) * (CELLS // 4)
            bars[i] = _compact_dense_bar("".join(map(str, grid[i, :length])))
        # R4 highlights are ordinal hit indices, not grid positions.
        updated = dict(result)
        after = np.flatnonzero(grid)
        if result.get("changed_hits"):
            changed = before[result["changed_hits"]]
            updated["changed_hits"] = np.searchsorted(after, changed).tolist()
        updated.update(
            base_model=result["model"],
            base_version=result.get("model_version"),
            model=self.run,
            model_name=self.name,
            model_version=self.code,
            added_32=len(added),
            added_hits=np.searchsorted(after, np.sort(added)).tolist(),
            bars=bars,
            hits=len(after),
            tja=chart.render_tja(bars),
        )
        return updated
