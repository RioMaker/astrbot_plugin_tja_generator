"""Rhythm pattern calibration, PMI language model, and HMM Viterbi/FFBS decoding for Audio8 R8."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

CELLS_PER_BEAT = 12


def _tier_index(constant: float, cuts: tuple[float, float]) -> int:
    if constant < cuts[0]:
        return 0
    if constant < cuts[1]:
        return 1
    return 2


def load(path: Path, digest: str) -> dict:
    """Load and verify the immutable R8 rhythm/color LM bundle."""
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("Audio8 节奏文法统计校验失败")
    payload = json.loads(raw)
    if payload.get("source") != "20261212-152124-audio8":
        raise ValueError("Audio8 节奏文法统计与模型批次不一致")

    patterns = np.asarray(payload["patterns"], dtype=np.int64)
    v = len(patterns)
    if v == 0 or patterns[0] != 0:
        raise ValueError("无效的节奏文法拍型词表")

    bits = np.arange(CELLS_PER_BEAT - 1, -1, -1, dtype=np.int64)
    mask = ((patterns[:, None] >> bits[None, :]) & 1).astype(bool)
    popcount = mask.sum(axis=1).astype(np.float32)
    no_adjacent = (patterns & (patterns >> 1)) == 0

    calib = np.asarray(payload["calib_logr"], dtype=np.float32) / 1000.0
    if calib.shape != (3, 4, v):
        raise ValueError("无效的节奏密度校准表")

    top_k = int(payload["top_k"])
    pmi_core = np.asarray(payload["pmi_log"], dtype=np.float32) / 1000.0
    if pmi_core.shape != (3, 4, top_k, top_k):
        raise ValueError("无效的节奏文法互信息表")

    trans = np.zeros((3, 4, v, v), dtype=np.float32)
    trans[:, :, :top_k, :top_k] = pmi_core

    starts_hit = mask[:, 0]
    ends_hit = mask[:, -1]
    collision = ends_hit[:, None] & starts_hit[None, :]
    trans[:, :, collision] = -1e9

    cuts = tuple(float(x) for x in payload["tier_cuts"])
    params = {k: float(val) for k, val in payload["params"].items()}

    color_raw = payload["color_lm"]
    color_orders = {
        int(k): np.asarray(arr, dtype=np.float64)
        for k, arr in color_raw["orders"].items()
    }
    color_prefixes = {
        int(k): np.asarray(arr, dtype=np.float64)
        for k, arr in color_raw.get("prefixes", {}).items()
    }
    color_lm = {
        "orders": color_orders,
        "prefixes": color_prefixes,
        "weight": float(params.get("color_lm_weight", 0.25)),
    }

    return {
        "patterns": patterns,
        "mask": mask,
        "popcount": popcount,
        "no_adjacent": no_adjacent,
        "calib": calib,
        "trans": trans,
        "collision": collision,
        "tier_cuts": cuts,
        "params": params,
        "color_lm": color_lm,
    }


def _beat_acoustic_and_allowed(
    probabilities: np.ndarray,
    eligible: np.ndarray,
    lm: dict,
    *,
    bar_budgets: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-beat log-likelihood ratio against empty beat and valid pattern mask."""
    n_ticks = len(probabilities)
    pad = (-n_ticks) % CELLS_PER_BEAT
    if pad:
        probabilities = np.pad(probabilities, (0, pad))
        eligible = np.pad(eligible, (0, pad))

    n_beats = len(probabilities) // CELLS_PER_BEAT
    probs = np.clip(probabilities.reshape(n_beats, CELLS_PER_BEAT), 1e-5, 1.0 - 1e-5)
    elig = eligible.reshape(n_beats, CELLS_PER_BEAT)
    logits = np.where(elig, np.log(probs / (1.0 - probs)), 0.0).astype(np.float32)

    pat_mask = lm["mask"]
    disallowed = (~elig)[:, None, :] & pat_mask[None, :, :]
    allowed = (~disallowed.any(axis=2)) & lm["no_adjacent"][None, :]
    allowed[:, 0] = True

    if bar_budgets is not None:
        for bar_idx, b in enumerate(bar_budgets):
            if b <= 0:
                s = bar_idx * 4
                e = min(s + 4, n_beats)
                allowed[s:e, 1:] = False

    acoustic = logits @ pat_mask.T.astype(np.float32)
    return acoustic, allowed


def _viterbi(
    emission: np.ndarray,
    allowed: np.ndarray,
    trans_tier: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Exact Viterbi over T beats with [V, V] transitions per beat position."""
    t_len, v = emission.shape
    dp = np.where(allowed[0], emission[0], -1e9).astype(np.float32)
    back = np.zeros((t_len, v), dtype=np.int16)

    for t in range(1, t_len):
        pos = t & 3
        scores = dp[:, None] + trans_tier[pos]
        best_prev = np.argmax(scores, axis=0)
        best_val = scores[best_prev, np.arange(v)]
        dp = np.where(allowed[t], best_val + emission[t], -1e9).astype(np.float32)
        back[t] = best_prev

    path = np.empty(t_len, dtype=np.int64)
    cur = int(np.argmax(dp))
    total_score = float(dp[cur])
    path[t_len - 1] = cur
    for t in range(t_len - 1, 0, -1):
        cur = int(back[t, cur])
        path[t - 1] = cur
    return path, total_score


def _logsumexp_cols(mat: np.ndarray) -> np.ndarray:
    m = mat.max(axis=0)
    safe = np.where(m > -1e8, m, 0.0)
    return safe + np.log(
        np.maximum(np.exp(np.clip(mat - safe[None, :], -60.0, 0.0)).sum(axis=0), 1e-30)
    )


def _ffbs_sample(
    emission: np.ndarray,
    allowed: np.ndarray,
    trans_tier: np.ndarray,
    temperature: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Exact Forward-Filtering Backward-Sampling from the beat-level HMM posterior."""
    t_len, _ = emission.shape
    inv_t = 1.0 / max(temperature, 1e-3)
    scaled_em = emission * inv_t
    scaled_tr = np.where(trans_tier > -1e8, trans_tier * inv_t, -1e9)

    alpha = np.full_like(scaled_em, -1e9, dtype=np.float32)
    alpha[0] = np.where(allowed[0], scaled_em[0], -1e9)
    for t in range(1, t_len):
        pos = t & 3
        prev_msg = _logsumexp_cols(alpha[t - 1, :, None] + scaled_tr[pos])
        alpha[t] = np.where(allowed[t], prev_msg + scaled_em[t], -1e9)

    path = np.empty(t_len, dtype=np.int64)

    def _sample(logp: np.ndarray) -> int:
        m = float(logp.max())
        probs = np.exp(np.clip(logp - m, -60.0, 0.0))
        probs = np.where(logp > -1e8, probs, 0.0)
        tot = float(probs.sum())
        if not np.isfinite(tot) or tot <= 0:
            return int(np.argmax(logp))
        probs /= tot
        return int(rng.choice(len(probs), p=probs))

    path[t_len - 1] = _sample(alpha[t_len - 1])
    for t in range(t_len - 2, -1, -1):
        pos_next = (t + 1) & 3
        back_logp = alpha[t] + scaled_tr[pos_next, :, path[t + 1]]
        back_logp = np.where(allowed[t], back_logp, -1e9)
        path[t] = _sample(back_logp)
    return path


def _search_nu(
    emission_base: np.ndarray,
    allowed: np.ndarray,
    trans_tier: np.ndarray,
    popcount: np.ndarray,
    target_hits: int,
    *,
    steps: int = 12,
    lo: float = -8.0,
    hi: float = 8.0,
) -> tuple[np.ndarray, float]:
    """Binary search Lagrange multiplier nu so Viterbi decoded hits match target_hits."""
    if target_hits <= 0:
        return np.zeros(len(emission_base), dtype=np.int64), 0.0

    best_path = None
    best_diff = 1 << 30
    best_score = -1e18
    best_nu = 0.0

    for _ in range(steps):
        mid = 0.5 * (lo + hi)
        em = emission_base + mid * popcount[None, :]
        path, score = _viterbi(em, allowed, trans_tier)
        hits = int(popcount[path].sum())
        diff = abs(hits - target_hits)
        if diff < best_diff or (diff == best_diff and score > best_score):
            best_diff = diff
            best_score = score
            best_path = path
            best_nu = mid
        if hits == target_hits:
            break
        if hits < target_hits:
            lo = mid
        else:
            hi = mid

    return best_path, best_nu


def _sample_with_budget(
    emission_base: np.ndarray,
    allowed: np.ndarray,
    trans_tier: np.ndarray,
    popcount: np.ndarray,
    nu: float,
    target_hits: int,
    temperature: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Draw FFBS path; if hit count drifts too far from target, gently nudge nu up to 2 times."""
    tol = max(2, round(0.06 * target_hits))
    best_path = None
    best_diff = 1 << 30
    cur_nu = nu
    for attempt in range(3):
        em = emission_base + cur_nu * popcount[None, :]
        path = _ffbs_sample(em, allowed, trans_tier, temperature, rng)
        hits = int(popcount[path].sum())
        diff = abs(hits - target_hits)
        if diff < best_diff:
            best_diff = diff
            best_path = path
        if diff <= tol or attempt == 2:
            break
        cur_nu += 0.35 if hits < target_hits else -0.35
    return best_path


def decode_window(
    probabilities: np.ndarray,
    eligible: np.ndarray,
    lm: dict,
    *,
    constant: float,
    seed: int = 17,
    budget: int | None = None,
    bar_budgets: np.ndarray | None = None,
    repeat_bars: np.ndarray | None = None,
    calib_weight: float | None = None,
    pmi_weight: float | None = None,
    rhythm_temp: float | None = None,
    phrase_echo_weight: float | None = None,
) -> np.ndarray:
    """Decode allowed hit mask on a window or full song using density-calibrated PMI + Viterbi/FFBS."""
    n_ticks = len(probabilities)
    if not eligible.any():
        return np.zeros(n_ticks, dtype=bool)

    tier = _tier_index(float(constant), lm["tier_cuts"])
    params = lm["params"]
    w_calib = params["calib_weight"] if calib_weight is None else float(calib_weight)
    w_pmi = params["pmi_weight"] if pmi_weight is None else float(pmi_weight)
    temp = params["rhythm_temp"] if rhythm_temp is None else float(rhythm_temp)
    w_phrase = (
        params["phrase_echo_weight"]
        if phrase_echo_weight is None
        else float(phrase_echo_weight)
    )

    acoustic, allowed = _beat_acoustic_and_allowed(
        probabilities, eligible, lm, bar_budgets=bar_budgets
    )
    n_beats = len(acoustic)
    popcount = lm["popcount"]

    pos_idx = np.arange(n_beats) & 3
    emission_base = acoustic + w_calib * lm["calib"][tier, pos_idx]

    trans_tier = w_pmi * lm["trans"][tier]
    trans_tier[:, lm["collision"]] = -1e9

    has_phrase = (
        repeat_bars is not None
        and w_phrase > 0
        and any(0 <= int(repeat_bars[b]) < b for b in range(len(repeat_bars)))
    )
    rng = np.random.default_rng(int(seed) ^ 0x5238)

    if bar_budgets is None:
        target = (
            round(float(probabilities[eligible].sum()))
            if budget is None
            else int(budget)
        )
        if target <= 0:
            return np.zeros(n_ticks, dtype=bool)
        path, nu = _search_nu(
            emission_base, allowed, trans_tier, popcount, target, steps=12
        )
        if temp > 0:
            path = _sample_with_budget(
                emission_base, allowed, trans_tier, popcount, nu, target, temp, rng
            )
    else:
        n_bars = len(bar_budgets)
        nu_beats = np.zeros(n_beats, dtype=np.float32)
        for b in range(n_bars):
            s = b * 4
            e = min(s + 4, n_beats)
            if s >= e:
                break
            b_target = int(bar_budgets[b])
            if b_target <= 0:
                continue
            _, b_nu = _search_nu(
                emission_base[s:e],
                allowed[s:e],
                trans_tier,
                popcount,
                b_target,
                steps=9,
            )
            nu_beats[s:e] = b_nu

        em = emission_base + nu_beats[:, None] * popcount[None, :]
        if temp > 0:
            path = _ffbs_sample(em, allowed, trans_tier, temp, rng)
        else:
            path, _ = _viterbi(em, allowed, trans_tier)

        if has_phrase:
            bonus = np.zeros_like(em)
            for bar_idx, src_bar in enumerate(repeat_bars):
                src = int(src_bar)
                if 0 <= src < bar_idx:
                    for pos in range(4):
                        dst_t = bar_idx * 4 + pos
                        src_t = src * 4 + pos
                        if dst_t < n_beats and src_t < n_beats:
                            bonus[dst_t, path[src_t]] += w_phrase
            if temp > 0:
                path = _ffbs_sample(em + bonus, allowed, trans_tier, temp, rng)
            else:
                path, _ = _viterbi(em + bonus, allowed, trans_tier)

    selected = lm["mask"][path].ravel()[:n_ticks]
    expected_nonzero = (
        (budget is None and round(float(probabilities[eligible].sum())) > 0)
        or (budget is not None and budget > 0)
        if bar_budgets is None
        else int(np.sum(bar_budgets)) > 0
    )
    if expected_nonzero and not selected.any():
        best_tick = int(np.flatnonzero(eligible)[np.argmax(probabilities[eligible])])
        selected[best_tick] = True
    return selected
