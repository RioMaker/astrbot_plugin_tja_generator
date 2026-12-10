import hashlib
import json
import secrets
from collections.abc import Mapping
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from threading import Lock

from .chart import (
    BEATS_PER_MEASURE,
    ChartConfigError,
    ChartRequest,
    _integer,
    _number,
    configured_difficulty_constant,
)

MAX_BEATS = 8 * BEATS_PER_MEASURE
CELLS = 48
TOKEN_COUNT = 125
BOS = TOKEN_COUNT
PRESSURES = ("low", "mid", "high")
STYLES = ("stamina", "complex")
SUBDIVISIONS = ("4", "8", "12", "16", "24", "48")
MODEL_DIR = Path(__file__).resolve().parent / "models"


@dataclass(frozen=True)
class GenerationOptions:
    pressure: str
    style: str
    subdivision: int
    source_constant: float | None
    seed: int
    temperature: float = 0.9
    top_k: int = 0
    top_p: float = 1.0

    @classmethod
    def from_config(
        cls, config: Mapping, chart: ChartRequest, *, parameters: Mapping | None = None
    ) -> "GenerationOptions":
        if chart.beats > MAX_BEATS:
            raise ChartConfigError(f"当前模型支持生成 1～{MAX_BEATS} 拍的谱面。")
        if not 120 <= chart.bpm <= 240:
            raise ChartConfigError("当前模型的 BPM 范围为 120～240。")
        if chart.course not in ("Oni", "Edit"):
            raise ChartConfigError("当前模型支持鬼（Oni）和里（Edit）难度。")

        model = config.get("model", {})
        if not isinstance(model, Mapping):
            raise ChartConfigError("请重新保存「模型参数」。")
        pressure = model.get("pressure", "mid")
        style = model.get("style", "complex")
        grid = model.get("subdivision", "16")
        if pressure not in PRESSURES or style not in STYLES or grid not in SUBDIVISIONS:
            raise ChartConfigError("请从列表中选择局部压力、配色倾向和每小节细分。")
        constant = configured_difficulty_constant(
            config.get("chart", {}), model, parameters
        )

        sampling = config.get("sampling", {})
        if not isinstance(sampling, Mapping):
            raise ChartConfigError("请重新保存「高级采样参数」。")
        temperature = _number(sampling.get("temperature", cls.temperature), "采样温度")
        if not 0.1 <= temperature <= 2.0:
            raise ChartConfigError("采样温度应为 0.1～2.0。")
        top_p = _number(sampling.get("top_p", cls.top_p), "累计概率阈值（Top-p）")
        if not 0.01 <= top_p <= 1.0:
            raise ChartConfigError("累计概率阈值（Top-p）应为 0.01～1.0。")
        return cls(
            pressure=pressure,
            style=style,
            subdivision=int(grid),
            source_constant=constant or None,
            seed=_integer(model.get("seed", -1), "随机种子", -1, 2**32 - 1),
            temperature=temperature,
            top_k=_integer(
                sampling.get("top_k", cls.top_k), "候选数上限（Top-k）", 0, TOKEN_COUNT
            ),
            top_p=top_p,
        )


class InferenceBusyError(RuntimeError):
    """Another request is already using this model instance."""


class FirstEightModel:
    def __init__(self):
        self._lock = Lock()

    @cached_property
    def _runtime(self):
        import onnxruntime as ort

        metadata = json.loads((MODEL_DIR / "first8.json").read_text("utf-8"))
        weights = (MODEL_DIR / "first8.onnx").read_bytes()
        if hashlib.sha256(weights).hexdigest() != metadata["onnx_sha256"]:
            raise ValueError("ONNX asset checksum mismatch")
        session_options = ort.SessionOptions()
        session_options.intra_op_num_threads = 1
        session = ort.InferenceSession(
            weights, sess_options=session_options, providers=["CPUExecutionProvider"]
        )
        return session, metadata

    def generate(self, chart: ChartRequest, options: GenerationOptions) -> dict:
        if not self._lock.acquire(blocking=False):
            raise InferenceBusyError("正在生成另一份谱面，请稍后再试。")
        try:
            return self._sample(chart, options)
        finally:
            self._lock.release()

    def _sample(self, chart: ChartRequest, options: GenerationOptions) -> dict:
        import numpy as np

        session, metadata = self._runtime
        seed = secrets.randbits(32) if options.seed == -1 else options.seed
        rng = np.random.default_rng(seed)
        constant = options.source_constant
        features = np.array(
            [
                [
                    1.0,
                    (chart.bpm - 180) / 60,
                    float(constant is not None),
                    (constant - 8) / 2 if constant is not None else 0.0,
                    *(float(options.pressure == name) for name in PRESSURES),
                    *(float(options.style == name) for name in STYLES),
                ]
            ],
            dtype=np.float32,
        )
        stride = CELLS // options.subdivision
        steps = chart.beats * CELLS // BEATS_PER_MEASURE // 3
        seen = np.array(metadata["seen_tokens"], dtype=np.int64)
        digits = np.stack((seen // 25, seen // 5 % 5, seen % 5), axis=1)
        positions = np.arange(steps * 3).reshape(steps, 1, 3)
        allowed = ((positions % stride == 0) | (digits == 0)).all(axis=2)
        last_playable = np.flatnonzero(allowed[:, seen != 0].any(axis=1))[-1]

        prefix = np.empty((1, steps + 1), dtype=np.int64)
        prefix[0, 0] = BOS
        has_notes = False
        for step, mask in enumerate(allowed):
            candidates = seen[mask]
            if step == last_playable and not has_notes:
                candidates = candidates[candidates != 0]
            if len(candidates) == 1:
                token = candidates[0]
            else:
                (logits,) = session.run(
                    ["logits"], {"tokens": prefix[:, : step + 1], "features": features}
                )
                scores = logits[0, candidates].astype(np.float64) / options.temperature
                if 0 < options.top_k < len(candidates) or options.top_p < 1.0:
                    order = np.argsort(-scores, kind="stable")
                    if options.top_k:
                        order = order[: options.top_k]
                    candidates, scores = candidates[order], scores[order]
                weights = np.exp(scores - scores.max())
                probabilities = weights / weights.sum()
                if options.top_p < 1.0:
                    count = np.searchsorted(probabilities.cumsum(), options.top_p) + 1
                    candidates = candidates[:count]
                    probabilities = probabilities[:count]
                    probabilities /= probabilities.sum()
                token = rng.choice(candidates, p=probabilities)
            prefix[0, step + 1] = token
            has_notes |= token != 0

        dense = "".join(
            f"{token // 25}{token // 5 % 5}{token % 5}" for token in prefix[0, 1:]
        )
        bars = [
            dense[start : start + CELLS : stride]
            for start in range(0, len(dense), CELLS)
        ]
        return {
            "tja": chart.render_tja(bars),
            "bars": bars,
            "model": metadata["run"],
            "seed": seed,
            "beats": chart.beats,
            "hits": len(dense) - dense.count("0"),
            "audio_name": chart.audio_name,
        }
