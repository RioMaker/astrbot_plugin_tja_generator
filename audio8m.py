"""Pure NumPy + ONNX Runtime MaskGIT inference for Audio8-M."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np

BARS = 8
CELLS = 48
LENGTH = BARS * CELLS
NUM_CLASSES = 5
MASK_TOKEN = 5
COND_DIM = 29

DEFAULT_STEPS = 12
DEFAULT_CFG = 1.8
DEFAULT_TEMPERATURE = 0.95
DEFAULT_BAR_BIAS = -1.2

COURSES = ("easy", "normal", "hard", "oni", "ura")
GENRES = (
    "01 Pop",
    "02 Anime",
    "03 Vocaloid",
    "04 Children and Folk",
    "05 Variety",
    "06 Classical",
    "07 Game Music",
    "08 Live Festival Mode",
    "09 Namco Original",
    "10 Taiko Towers",
    "11 Dan Dojo",
    "unknown",
)

TRAIN_GENRES = frozenset(
    {
        "01 Pop",
        "02 Anime",
        "03 Vocaloid",
        "04 Children and Folk",
        "05 Variety",
        "06 Classical",
        "07 Game Music",
        "09 Namco Original",
    }
)
DEFAULT_GENRE = "01 Pop"

_BIG_BIASES = {
    "off": None,
    "restrained": -0.5,
    "natural": 0.0,
    "bold": 0.7,
}


def load_manifest(directory: Path, sha256: str) -> dict:
    """Validate manifest.json and verify its pinned ONNX digest."""
    manifest = json.loads((directory / "manifest.json").read_text("utf-8"))
    model_info = manifest.get("model", {})
    if (
        not isinstance(model_info, dict)
        or model_info.get("file") != "audio8m.onnx"
        or model_info.get("sha256") != sha256
    ):
        raise ValueError("Audio8-M manifest or model SHA-256 mismatch")
    onnx_path = directory / model_info["file"]
    if hashlib.sha256(onnx_path.read_bytes()).hexdigest() != sha256:
        raise ValueError(f"Audio8-M ONNX asset checksum mismatch: {onnx_path.name}")
    return manifest


def build_condition_vector(
    bpm: float,
    course: str,
    constant: float | None,
    stars: int,
    genre: str = DEFAULT_GENRE,
    bar_density: np.ndarray | None = None,
) -> np.ndarray:
    """Build deterministic [1, 29] float32 conditioning tensor matching training."""
    vec = np.zeros((1, COND_DIM), dtype=np.float32)
    vec[0, 0] = (float(bpm) - 180.0) / 60.0
    normalized = "ura" if course.lower() == "edit" else course.lower()
    c_idx = COURSES.index(normalized) if normalized in COURSES else 3
    vec[0, 1 + c_idx] = 1.0
    if constant is not None:
        vec[0, 6] = 1.0
        vec[0, 7] = (float(constant) - 8.0) / 2.0
    vec[0, 8] = (float(stars) - 6.0) / 4.0
    safe_genre = genre if genre in TRAIN_GENRES else DEFAULT_GENRE
    g_idx = GENRES.index(safe_genre)
    vec[0, 9 + g_idx] = 1.0
    if bar_density is not None:
        vec[0, 21:29] = np.asarray(bar_density, dtype=np.float32)[:BARS]
    else:
        vec[0, 21:29] = -1.0
    return vec


def effective_temperature(
    option_temperature: float | None, base_temperature: float = DEFAULT_TEMPERATURE
) -> float:
    """Keep frozen default when plugin audio_temperature is untouched at 0.75."""
    if option_temperature is None or math.isclose(
        float(option_temperature), 0.75, abs_tol=1e-6
    ):
        return float(base_temperature)
    scaled = float(base_temperature) * (float(option_temperature) / 0.75)
    return float(np.clip(scaled, 0.35, 1.60))


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=-1, keepdims=True)
    exp = np.exp(np.clip(shifted, -80.0, 80.0))
    return exp / np.maximum(exp.sum(axis=-1, keepdims=True), 1e-12)


def _apply_style_bias(
    logits: np.ndarray, tokens: np.ndarray, locked: np.ndarray, style: str
) -> None:
    """Gently steer unlocked fast notes toward stamina or complex coloring."""
    if style == "balanced" or style not in ("stamina", "complex"):
        return
    bonus = 0.45
    sign = 1.0 if style == "stamina" else -1.0
    row = tokens[0]
    row_locked = locked[0]
    for tick in range(LENGTH):
        if row_locked[tick]:
            continue
        for neighbor in (tick - 3, tick + 3):
            if 0 <= neighbor < LENGTH and row_locked[neighbor]:
                n_tok = int(row[neighbor])
                if n_tok in (1, 3):
                    # Neighbor is don -> stamina favors don (1,3), complex favors ka (2,4)
                    logits[0, tick, 1] += sign * bonus
                    logits[0, tick, 3] += sign * bonus
                    logits[0, tick, 2] -= sign * bonus
                    logits[0, tick, 4] -= sign * bonus
                elif n_tok in (2, 4):
                    logits[0, tick, 2] += sign * bonus
                    logits[0, tick, 4] += sign * bonus
                    logits[0, tick, 1] -= sign * bonus
                    logits[0, tick, 3] -= sign * bonus


def sample_maskgit_onnx(
    session,
    audio_frames: np.ndarray,
    cond: np.ndarray,
    *,
    steps: int = DEFAULT_STEPS,
    temperature: float = DEFAULT_TEMPERATURE,
    cfg_scale: float = DEFAULT_CFG,
    grid_mask: np.ndarray | None = None,
    fixed_tokens: np.ndarray | None = None,
    fixed_mask: np.ndarray | None = None,
    bar_bias: float | np.ndarray | None = DEFAULT_BAR_BIAS,
    big_style: str = "natural",
    style: str = "balanced",
    seed: int = 17,
) -> np.ndarray:
    """Iterative MaskGIT confidence unmasking using ONNX Runtime CPU inference."""
    frames = np.asarray(audio_frames, dtype=np.float32)
    if frames.ndim == 2:
        frames = frames[None, ...]
    cond_arr = np.asarray(cond, dtype=np.float32)
    if cond_arr.ndim == 1:
        cond_arr = cond_arr[None, ...]

    tokens = np.full((1, LENGTH), MASK_TOKEN, dtype=np.int64)
    locked = np.zeros((1, LENGTH), dtype=bool)

    if fixed_tokens is not None and fixed_mask is not None:
        ft = np.asarray(fixed_tokens, dtype=np.int64).reshape(1, LENGTH)
        fm = np.asarray(fixed_mask, dtype=bool).reshape(1, LENGTH)
        tokens = np.where(fm, ft, tokens)
        locked |= fm

    if grid_mask is not None:
        gm = np.asarray(grid_mask, dtype=bool).reshape(1, LENGTH)
        off_grid = ~gm
        tokens = np.where(off_grid, 0, tokens)
        locked |= off_grid

    if locked.all():
        return tokens[0].astype(np.int8)

    rng = np.random.default_rng(seed)
    null_cond = np.zeros_like(cond_arr)
    total_to_fill = int((~locked).sum())
    inv_temp = 1.0 / max(float(temperature), 1e-3)

    bias_vec = None
    if bar_bias is not None:
        arr = np.asarray(bar_bias, dtype=np.float32)
        if arr.ndim == 0:
            bias_vec = np.full(LENGTH, float(arr), dtype=np.float32)
        else:
            bias_vec = np.repeat(arr.reshape(BARS), CELLS).astype(np.float32)

    if big_style not in _BIG_BIASES:
        raise ValueError(f"Unsupported big_style: {big_style}")

    for step in range(steps):
        rem = int((~locked).sum())
        if rem == 0:
            break

        (logits,) = session.run(
            None,
            {"audio_frames": frames, "chart_tokens": tokens, "cond": cond_arr},
        )
        logits = np.array(logits, dtype=np.float32, copy=True)

        if cfg_scale != 1.0:
            (uncond_logits,) = session.run(
                None,
                {"audio_frames": frames, "chart_tokens": tokens, "cond": null_cond},
            )
            logits = uncond_logits + float(cfg_scale) * (logits - uncond_logits)

        if bias_vec is not None:
            logits[0, :, 1:] += bias_vec[:, None]

        if big_style == "off":
            logits[0, :, 3:] = -1e9
        elif _BIG_BIASES[big_style]:
            logits[0, :, 3:] += float(_BIG_BIASES[big_style])

        _apply_style_bias(logits, tokens, locked, style)

        probs = _softmax(logits * inv_temp)
        # Gumbel-max categorical sampling matches multinomial probabilities without torch.
        u = np.clip(rng.random((1, LENGTH, NUM_CLASSES)), 1e-7, 1.0 - 1e-7)
        gumbel = -np.log(-np.log(u))
        sampled = np.argmax(np.log(np.maximum(probs, 1e-12)) + gumbel, axis=-1)

        conf = np.take_along_axis(probs, sampled[..., None], axis=-1)[..., 0]
        conf = np.where(locked, -1.0, conf)

        if step == steps - 1:
            k = rem
        else:
            ratio = 1.0 - math.cos(((step + 1) / steps) * math.pi * 0.5)
            target_filled = min(total_to_fill, max(1, round(total_to_fill * ratio)))
            already_filled = total_to_fill - rem
            k = max(1, min(rem, target_filled - already_filled))

        topk_idx = np.argpartition(-conf[0], k - 1)[:k]
        tokens[0, topk_idx] = sampled[0, topk_idx]
        locked[0, topk_idx] = True

    return tokens[0].astype(np.int8)
