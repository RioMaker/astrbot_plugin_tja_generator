import hashlib
import json
import math
import secrets
from collections.abc import Mapping
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from threading import Lock

from .chart import (
    BEATS_PER_MEASURE,
    MAX_TEMPLATE_MEASURES,
    ChartConfigError,
    ChartRequest,
    _integer,
    _number,
    configured_difficulty_constant,
)

MAX_BEATS = 8 * BEATS_PER_MEASURE
MAX_EXTENDED_BEATS = MAX_TEMPLATE_MEASURES * BEATS_PER_MEASURE
CELLS = 48
STEPS_PER_BAR = CELLS // 3
WINDOW_STEPS = 8 * STEPS_PER_BAR
CONTEXT_STEPS = 4 * STEPS_PER_BAR
TOKEN_COUNT = 125
BOS = TOKEN_COUNT
PRESSURES = ("low", "mid", "high")
STYLES = ("stamina", "complex")
FIXED_SUBDIVISIONS = (4, 8, 12, 16, 24, 48)
SUBDIVISIONS = ("auto", "4", "8", "12", "16", "24", "48")
RHYTHM_ROLES = ("sparse", "eighth", "triplet", "straight", "stream24", "mixed48")
_ROLE_SUBDIVISION = {
    "sparse": 4,
    "eighth": 8,
    "triplet": 12,
    "straight": 16,
    "stream24": 24,
    "mixed48": 48,
}
_VALID_COMPACT_STRIDES = (12, 6, 4, 3, 2, 1)
MODEL_DIR = Path(__file__).resolve().parent / "models"


def plan_parameter_sections(
    measures: int,
    *,
    pressure: str,
    style: str,
    source_constant: float | None,
) -> tuple[tuple[str, ...], tuple[str, ...], tuple[int, ...], tuple[str, ...]]:
    """Build a musical multi-section rhythm plan when no reference audio is analyzed."""
    const = source_constant if source_constant is not None else 7.5
    alt_style = "stamina" if style == "complex" else "complex"

    if const <= 4.0:
        intro_role, body_role, bridge_role, climax_role = (
            "eighth",
            "eighth",
            "triplet",
            "straight",
        )
    elif const <= 6.5:
        intro_role, body_role, bridge_role, climax_role = (
            "eighth",
            "straight",
            "triplet",
            "straight" if pressure == "low" else "stream24",
        )
    elif const <= 8.5:
        intro_role, body_role, bridge_role, climax_role = (
            "eighth" if pressure == "low" else "straight",
            "straight",
            "triplet",
            "stream24" if pressure != "high" else "mixed48",
        )
    else:
        intro_role, body_role, bridge_role, climax_role = (
            "straight",
            "triplet" if style == "complex" else "straight",
            "stream24",
            "mixed48",
        )

    bar_pressures: list[str] = []
    bar_styles: list[str] = []
    bar_roles: list[str] = []
    bar_subdivisions: list[int] = []

    if measures <= 1:
        role = climax_role if pressure == "high" else body_role
        return (pressure,), (style,), (_ROLE_SUBDIVISION[role],), (role,)

    for bar in range(measures):
        frac = bar / max(1, measures - 1)
        if measures <= 3:
            if bar == 0:
                p, s, role = (
                    ("low" if pressure == "mid" else pressure),
                    style,
                    intro_role,
                )
            else:
                p, s, role = pressure, style, climax_role
        elif frac < 0.25:
            p = "low" if pressure == "low" else ("low" if pressure == "mid" else "mid")
            s, role = style, intro_role
        elif frac < 0.55:
            p, s, role = pressure, style, body_role
        elif frac < 0.78:
            p = "mid" if pressure == "low" else pressure
            s, role = alt_style, bridge_role
        else:
            p = "high" if pressure != "low" else "mid"
            s, role = style, climax_role
        bar_pressures.append(p)
        bar_styles.append(s)
        bar_roles.append(role)
        bar_subdivisions.append(_ROLE_SUBDIVISION[role])

    return (
        tuple(bar_pressures),
        tuple(bar_styles),
        tuple(bar_subdivisions),
        tuple(bar_roles),
    )


def _compact_dense_bar(raw: str) -> str:
    """Reduce a 12/24/36/48-cell dense bar to its cleanest exact TJA subdivision."""
    nonzero = [idx for idx, ch in enumerate(raw) if ch != "0"]
    if not nonzero:
        return "0"
    divisor = len(raw)
    for idx in nonzero:
        divisor = math.gcd(divisor, idx)
    for stride in _VALID_COMPACT_STRIDES:
        if divisor % stride == 0 and len(raw) % stride == 0:
            return raw[::stride]
    return raw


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
    bar_pressures: tuple[str, ...] | None = None
    bar_styles: tuple[str, ...] | None = None
    bar_subdivisions: tuple[int, ...] | None = None
    bar_rhythm_roles: tuple[str, ...] | None = None
    allow_extended: bool = False
    auto_sections: bool = False

    @classmethod
    def from_config(
        cls,
        config: Mapping,
        chart: ChartRequest,
        *,
        parameters: Mapping | None = None,
        allow_extended: bool = False,
        bar_pressures: tuple[str, ...] | None = None,
        bar_styles: tuple[str, ...] | None = None,
        bar_subdivisions: tuple[int, ...] | None = None,
        bar_rhythm_roles: tuple[str, ...] | None = None,
    ) -> "GenerationOptions":
        max_beats = MAX_EXTENDED_BEATS if allow_extended else MAX_BEATS
        if chart.beats > max_beats:
            raise ChartConfigError(f"当前模型支持生成 1～{max_beats} 拍的谱面。")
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
        if bar_pressures is not None and (
            not bar_pressures or any(item not in PRESSURES for item in bar_pressures)
        ):
            raise ChartConfigError("分段局部压力包含不支持的值。")
        if bar_styles is not None and (
            not bar_styles or any(item not in STYLES for item in bar_styles)
        ):
            raise ChartConfigError("分段配色倾向包含不支持的值。")
        if bar_subdivisions is not None and (
            not bar_subdivisions
            or any(item not in FIXED_SUBDIVISIONS for item in bar_subdivisions)
        ):
            raise ChartConfigError("分段细分包含不支持的值。")
        if bar_rhythm_roles is not None and (
            not bar_rhythm_roles
            or any(item not in RHYTHM_ROLES for item in bar_rhythm_roles)
        ):
            raise ChartConfigError("分段节奏型包含不支持的值。")
        constant = configured_difficulty_constant(
            config.get("chart", {}), model, parameters
        )

        auto_sections = False
        if grid == "auto" and bar_subdivisions is None:
            auto_sections = True
            planned_p, planned_s, planned_sub, planned_roles = plan_parameter_sections(
                chart.measures,
                pressure=pressure,
                style=style,
                source_constant=constant or None,
            )
            bar_pressures = bar_pressures or planned_p
            bar_styles = bar_styles or planned_s
            bar_subdivisions = planned_sub
            bar_rhythm_roles = bar_rhythm_roles or planned_roles
            subdivision_int = max(bar_subdivisions)
        elif grid == "auto":
            auto_sections = True
            subdivision_int = max(bar_subdivisions)
        else:
            subdivision_int = int(grid)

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
            subdivision=subdivision_int,
            source_constant=constant or None,
            seed=_integer(model.get("seed", -1), "随机种子", -1, 2**32 - 1),
            temperature=temperature,
            top_k=_integer(
                sampling.get("top_k", cls.top_k), "候选数上限（Top-k）", 0, TOKEN_COUNT
            ),
            top_p=top_p,
            bar_pressures=bar_pressures,
            bar_styles=bar_styles,
            bar_subdivisions=bar_subdivisions,
            bar_rhythm_roles=bar_rhythm_roles,
            allow_extended=allow_extended,
            auto_sections=auto_sections,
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

        def build_features(pressure_name: str, style_name: str):
            return np.array(
                [
                    [
                        1.0,
                        (chart.bpm - 180) / 60,
                        float(constant is not None),
                        (constant - 8) / 2 if constant is not None else 0.0,
                        *(float(pressure_name == name) for name in PRESSURES),
                        *(float(style_name == name) for name in STYLES),
                    ]
                ],
                dtype=np.float32,
            )

        features_table = {
            (p, s): build_features(p, s) for p in PRESSURES for s in STYLES
        }

        steps = chart.beats * CELLS // BEATS_PER_MEASURE // 3
        seen = np.array(metadata["seen_tokens"], dtype=np.int64)
        digits = np.stack((seen // 25, seen // 5 % 5, seen % 5), axis=1)
        positions = np.arange(steps * 3).reshape(steps, 1, 3)

        if options.bar_subdivisions:
            step_strides = np.array(
                [
                    CELLS
                    // options.bar_subdivisions[
                        min(step // STEPS_PER_BAR, len(options.bar_subdivisions) - 1)
                    ]
                    for step in range(steps)
                ],
                dtype=np.int64,
            ).reshape(steps, 1, 1)
            allowed = ((positions % step_strides == 0) | (digits == 0)).all(axis=2)
        else:
            stride = CELLS // options.subdivision
            allowed = ((positions % stride == 0) | (digits == 0)).all(axis=2)

        is_24_pair = (digits[:, 0] != 0) & (digits[:, 1] == 0) & (digits[:, 2] != 0)
        is_48_burst = (digits[:, 1] != 0) & ((digits[:, 0] != 0) | (digits[:, 2] != 0))
        is_off16_single = (digits[:, 0] == 0) & (
            (digits[:, 1] != 0) | (digits[:, 2] != 0)
        )
        fine_tokens = {
            int(tok) for tok in seen[is_24_pair | is_48_burst | is_off16_single]
        }
        bias_scale = max(
            0.65, min(1.15, 0.55 + (constant if constant is not None else 7.5) * 0.05)
        )

        last_playable = np.flatnonzero(allowed[:, seen != 0].any(axis=1))[-1]
        generated = np.empty(steps, dtype=np.int64)
        window = np.empty((1, min(steps, WINDOW_STEPS) + 1), dtype=np.int64)
        window[0, 0] = BOS
        window_start = 0
        has_notes = False

        for step, mask in enumerate(allowed):
            if step >= WINDOW_STEPS:
                next_start = ((step - CONTEXT_STEPS) // CONTEXT_STEPS) * CONTEXT_STEPS
                if next_start != window_start:
                    window_start = next_start
                    window[0, 1 : 1 + CONTEXT_STEPS] = generated[
                        window_start : window_start + CONTEXT_STEPS
                    ]
            local_step = step - window_start

            candidate_indices = np.flatnonzero(mask)
            if step == last_playable and not has_notes:
                candidate_indices = candidate_indices[seen[candidate_indices] != 0]
            candidates = seen[candidate_indices]
            if len(candidates) == 1:
                token = candidates[0]
            else:
                bar_idx = step // STEPS_PER_BAR
                p_name = (
                    options.bar_pressures[min(bar_idx, len(options.bar_pressures) - 1)]
                    if options.bar_pressures
                    else options.pressure
                )
                s_name = (
                    options.bar_styles[min(bar_idx, len(options.bar_styles) - 1)]
                    if options.bar_styles
                    else options.style
                )
                features = features_table[(p_name, s_name)]
                (logits,) = session.run(
                    ["logits"],
                    {"tokens": window[:, : local_step + 1], "features": features},
                )
                raw_scores = logits[0, candidates].astype(np.float64)
                if options.bar_rhythm_roles:
                    role = options.bar_rhythm_roles[
                        min(bar_idx, len(options.bar_rhythm_roles) - 1)
                    ]
                    if role in ("triplet", "stream24", "mixed48"):
                        recent_slice = generated[max(0, step - STEPS_PER_BAR) : step]
                        in_fine_groove = any(
                            int(tok) in fine_tokens for tok in recent_slice
                        )
                        if role == "triplet":
                            boost = 3.2 if in_fine_groove else 4.8
                            raw_scores[is_off16_single[candidate_indices]] += (
                                boost * bias_scale
                            )
                        elif role == "stream24":
                            pair_boost = 1.9 if in_fine_groove else 3.4
                            off_boost = 1.4 if in_fine_groove else 2.5
                            raw_scores[is_24_pair[candidate_indices]] += (
                                pair_boost * bias_scale
                            )
                            raw_scores[is_off16_single[candidate_indices]] += (
                                off_boost * bias_scale
                            )
                        elif role == "mixed48":
                            pair_boost = 1.5 if in_fine_groove else 3.8
                            off_boost = 0.8 if in_fine_groove else 2.2
                            burst_boost = 1.7 if in_fine_groove else 4.0
                            raw_scores[is_24_pair[candidate_indices]] += (
                                pair_boost * bias_scale
                            )
                            raw_scores[is_off16_single[candidate_indices]] += (
                                off_boost * bias_scale
                            )
                            raw_scores[is_48_burst[candidate_indices]] += (
                                burst_boost * bias_scale
                            )

                scores = raw_scores / options.temperature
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
            generated[step] = token
            window[0, local_step + 1] = token
            has_notes |= token != 0

        dense = "".join(
            f"{token // 25}{token // 5 % 5}{token % 5}" for token in generated
        )
        if options.bar_subdivisions:
            bars = [
                _compact_dense_bar(dense[start : start + CELLS])
                for start in range(0, len(dense), CELLS)
            ]
        else:
            stride = CELLS // options.subdivision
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
