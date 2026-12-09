import hashlib
import json
import secrets
from collections.abc import Mapping
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from threading import Lock

from .chart import ChartConfigError, ChartRequest, _integer, _number

BARS = 8
CELLS = 48
STEPS = BARS * CELLS // 3
BOS = 125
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

    @classmethod
    def from_config(cls, config: Mapping, chart: ChartRequest) -> "GenerationOptions":
        if chart.measures != BARS:
            raise ChartConfigError("当前模型生成 8 小节，请将小节数设为 8。")
        if not 120 <= chart.bpm <= 240:
            raise ChartConfigError("当前模型的起始 BPM 范围为 120～240。")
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
        constant = _number(model.get("source_constant", 0.0), "来源谱定数")
        if constant != 0 and not 2.0 <= constant <= 11.1:
            raise ChartConfigError("来源谱定数应为 0（不指定）或 2.0～11.1。")
        return cls(
            pressure,
            style,
            int(grid),
            constant or None,
            _integer(model.get("seed", -1), "随机种子", -1, 2**32 - 1),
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
        seen = np.array(metadata["seen_tokens"], dtype=np.int64)
        digits = np.stack((seen // 25, seen // 5 % 5, seen % 5), axis=1)
        positions = np.arange(STEPS * 3).reshape(STEPS, 1, 3)
        allowed = ((positions % stride == 0) | (digits == 0)).all(axis=2)
        last_playable = np.flatnonzero(allowed[:, seen != 0].any(axis=1))[-1]

        prefix = np.empty((1, STEPS + 1), dtype=np.int64)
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
                scores = logits[0, candidates].astype(np.float64) / 0.9
                weights = np.exp(scores - scores.max())
                token = rng.choice(candidates, p=weights / weights.sum())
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
            "hits": len(dense) - dense.count("0"),
            "audio_name": chart.audio_name,
        }
