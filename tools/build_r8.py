"""Build immutable Audio8 R8 rhythm & color LM assets from the training split only.

Run in the training environment:
    python -B tools/build_r8.py MODEL_ROOT models/audio8/20261217-audio8-r8
Never read val or test splits here.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import onnxruntime as ort

PLUGIN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PLUGIN))
sys.path.insert(0, str(PLUGIN.parent))
from astrbot_plugin_tja_generator import audio8 as plugin_audio8

from coloring import burst_bounds

RUN = "20261212-152124-audio8"
CELLS_PER_BEAT = 12
BEATS_PER_WINDOW = 32
TIER_CUTS = (7.0, 9.0)
TOP_K = 64

DEFAULT_PARAMS = {
    "calib_weight": 0.45,
    "pmi_weight": 0.30,
    "rhythm_temp": 0.20,
    "phrase_echo_weight": 0.30,
    "color_lm_weight": 0.25,
    "use_gru": 1.0,
}


def _tier_for_row(row: dict, constant: float | None) -> int:
    if constant is not None:
        if constant < TIER_CUTS[0]:
            return 0
        if constant < TIER_CUTS[1]:
            return 1
        return 2
    nps = float(row["nps"])
    if nps < 4.8:
        return 0
    if nps < 7.2:
        return 1
    return 2


def _build_vocab(counts: collections.Counter[int]) -> list[int]:
    vocab_set = set(counts.keys())
    # All 16 straight-16th beat patterns (cells 0, 3, 6, 9)
    for mask4 in range(16):
        pat = 0
        for b in range(4):
            if (mask4 >> b) & 1:
                pat |= 1 << (11 - b * 3)
        vocab_set.add(pat)
    # All 8 triplet-12th beat patterns (cells 0, 4, 8)
    for mask3 in range(8):
        pat = 0
        for b in range(3):
            if (mask3 >> b) & 1:
                pat |= 1 << (11 - b * 4)
        vocab_set.add(pat)
    # All 12 single-hit beat patterns
    for cell in range(CELLS_PER_BEAT):
        vocab_set.add(1 << (11 - cell))
    vocab_set.discard(0)
    ordered = sorted(vocab_set, key=lambda p: (-counts[p], p))
    return [0] + ordered


def _collect_color_lm(labels_arr: np.ndarray) -> dict:
    orders = {k: np.zeros((1 << k, 2), dtype=np.int64) for k in (1, 2, 3, 4)}
    prefixes = {k: np.zeros((1 << k, 2), dtype=np.int64) for k in (4, 6, 8)}
    for row in labels_arr:
        ticks = np.flatnonzero(row)
        for a, b in burst_bounds(ticks):
            k = b - a
            if k < 3:
                continue
            group = ticks[a:b]
            bits = (row[group] % 2 == 0).astype(int)  # 0=don, 1=ka
            for j in range(1, k):
                bit = int(bits[j])
                for order in (1, 2, 3, 4):
                    if j >= order:
                        ctx = 0
                        for prev in bits[j - order : j]:
                            ctx = (ctx << 1) | int(prev)
                        orders[order][ctx, bit] += 1
            if (
                k in prefixes
                and group[0] > 3
                and group[-1] < 380
                and np.all(np.diff(group) == 3)
            ):
                prefix = 1
                for bit in bits:
                    prefixes[k][prefix, int(bit)] += 1
                    prefix = prefix * 2 + int(bit)
    return {
        "orders": {str(k): v.tolist() for k, v in orders.items()},
        "prefixes": {str(k): v.tolist() for k, v in prefixes.items()},
    }


def _greedy_train_counts(
    rows: list[dict],
    labels_meta: dict,
    audio_dir: Path,
    audio_manifest: dict,
    pat_to_id: dict[int, int],
    tiers: np.ndarray,
    grid_arr: np.ndarray,
) -> np.ndarray:
    """Measure the empirical beat-pattern distribution Q_greedy produced by placement.onnx + greedy _select_hits on train."""
    v = len(pat_to_id)
    q_cnt = np.zeros((3, 4, v), dtype=np.float64)

    p_path = PLUGIN / "models/audio8/placement.onnx"
    expected_sha = json.loads(
        (PLUGIN / "models/audio8/manifest.json").read_text("utf-8")
    )["placement"]["sha256"]
    if hashlib.sha256(p_path.read_bytes()).hexdigest() != expected_sha:
        raise ValueError("placement.onnx checksum mismatch")
    sess = ort.InferenceSession(str(p_path), providers=["CPUExecutionProvider"])

    weights = 1 << np.arange(CELLS_PER_BEAT - 1, -1, -1, dtype=np.int64)
    by_audio = collections.defaultdict(list)
    for i, r in enumerate(rows):
        label = labels_meta[r["path"], r["course"]]
        by_audio[label["audio_sha256"]].append(i)

    straight_mask = np.zeros(384, dtype=bool)
    straight_mask[::3] = True
    is_16th = np.all(grid_arr[:, ~straight_mask] == 0, axis=1)

    for key, indices in by_audio.items():
        if audio_manifest["files"][key]["split"] != "train":
            raise ValueError("non-train audio leaked into build_r8")
        mel = np.load(audio_dir / (key + ".npy"), allow_pickle=False)
        for i in indices:
            r = rows[i]
            label = labels_meta[r["path"], r["course"]]
            bpm = float(r["bpm"])
            start = float(Fraction(r["start_seconds"]))
            frames = plugin_audio8.features_at_ticks(mel, start, bpm)
            const = float(label["constant"])
            cond = np.array(
                [
                    [
                        (bpm - 180.0) / 60.0,
                        float(r["course"] == "ura"),
                        (const - 8.0) / 2.0,
                    ]
                ],
                dtype=np.float32,
            )
            logits, _ = sess.run(None, {"frames": frames, "cond": cond})
            probs = plugin_audio8._sigmoid(logits[0])
            eligible = frames[0, :, plugin_audio8.CENTER_VALID] > 0
            if is_16th[i]:
                eligible &= straight_mask
            hits = plugin_audio8._select_hits(probs, eligible)
            pred_grid = np.zeros(384, dtype=np.int64)
            pred_grid[hits] = 1
            codes = (
                pred_grid.reshape(BEATS_PER_WINDOW, CELLS_PER_BEAT) @ weights
            ).tolist()
            tier = int(tiers[i])
            for t, c in enumerate(codes):
                cid = pat_to_id.get(c)
                if cid is not None:
                    q_cnt[tier, t & 3, cid] += 1.0
    return q_cnt


def _hierarchical_smooth(cnt: np.ndarray, v: int) -> np.ndarray:
    global_cnt = cnt.sum(axis=(0, 1))
    p_global = (global_cnt + 0.5) / (global_cnt.sum() + 0.5 * v)
    pos_cnt = cnt.sum(axis=0)
    p_pos = (pos_cnt + 8.0 * p_global[None, :]) / (
        pos_cnt.sum(axis=1, keepdims=True) + 8.0
    )
    return (cnt + 16.0 * p_pos[None, :, :]) / (cnt.sum(axis=2, keepdims=True) + 16.0)


def build(
    root: Path,
    output: Path,
    *,
    params: dict[str, float] | None = None,
    overwrite: bool = False,
) -> dict:
    sys.path.insert(0, str(root / "src"))
    from model import read_split
    from tja import load_json, sha256

    if output.exists() and not overwrite:
        raise FileExistsError(output)

    cfgfile = root / "runs" / RUN / "config.json"
    config = load_json(cfgfile)
    meta = load_json(root / "weights" / RUN / "metadata.json")
    expected_manifests = load_json(PLUGIN / "models/audio8/20261214/training.json")[
        "manifests"
    ]
    sets = root / "data/sets"
    actual_manifests = {
        k: sha256(sets / config[k] / "manifest.json")
        for k in ("dataset", "labels", "audio")
    }
    if (
        actual_manifests != expected_manifests
        or meta["manifest_sha256"] != actual_manifests
        or sha256(cfgfile) != meta["config_sha256"]
        or meta["sha256"]
        != load_json(PLUGIN / "models/audio8/manifest.json")["weights_sha256"]
    ):
        raise ValueError("Training input mismatch")

    # Strictly load ONLY train split.
    rows = read_split(sets / config["dataset"], "train")
    labels_meta = {
        (r["path"], r["course"]): r
        for r in read_split(sets / config["labels"], "labels")
        if r["split"] == "train"
    }
    if len(labels_meta) == 0:
        raise ValueError("No train labels found")
    audio_dir = sets / config["audio"]
    audio_manifest = load_json(audio_dir / "manifest.json")

    weights = 1 << np.arange(CELLS_PER_BEAT - 1, -1, -1, dtype=np.int64)
    grid_arr = (
        np.frombuffer("".join(r["grid"] for r in rows).encode("ascii"), dtype=np.uint8)
        - 48
    ).reshape(len(rows), 384)
    beat_codes = (
        (grid_arr > 0).reshape(len(rows), BEATS_PER_WINDOW, CELLS_PER_BEAT) @ weights
    ).astype(np.int64)

    pat_counts = collections.Counter(beat_codes.ravel().tolist())
    patterns = _build_vocab(pat_counts)
    pat_to_id = {p: i for i, p in enumerate(patterns)}
    v = len(patterns)
    top_k = min(TOP_K, v)

    beat_ids = np.vectorize(pat_to_id.__getitem__, otypes=[np.int64])(beat_codes)
    tiers = np.array(
        [
            _tier_for_row(
                r,
                labels_meta.get((r["path"], r["course"]), {}).get(
                    "constant", r.get("constant")
                ),
            )
            for r in rows
        ],
        dtype=np.int64,
    )

    uni_cnt = np.zeros((3, 4, v), dtype=np.float64)
    bi_cnt = np.zeros((3, 4, top_k, top_k), dtype=np.float64)
    for idx, tier in enumerate(tiers):
        seq = beat_ids[idx]
        for pos in range(4):
            np.add.at(uni_cnt[tier, pos], seq[pos::4], 1.0)
        for t in range(1, BEATS_PER_WINDOW):
            p_id, c_id = int(seq[t - 1]), int(seq[t])
            if p_id < top_k and c_id < top_k:
                bi_cnt[tier, t & 3, p_id, c_id] += 1.0

    p_uni = _hierarchical_smooth(uni_cnt, v)
    q_cnt = _greedy_train_counts(
        rows, labels_meta, audio_dir, audio_manifest, pat_to_id, tiers, grid_arr
    )
    q_uni = _hierarchical_smooth(q_cnt, v)

    calib_logr = np.clip(np.log((p_uni + 1e-4) / (q_uni + 1e-4)), -2.5, 2.5)
    calib_milli = np.rint(calib_logr * 1000.0).astype(int)

    bi_totals = bi_cnt.sum(axis=3, keepdims=True)
    p_bi = (bi_cnt + 12.0 * p_uni[:, :, None, :top_k]) / (bi_totals + 12.0)
    pmi = np.clip(
        np.log(np.clip(p_bi, 1e-9, 1.0))
        - np.log(np.clip(p_uni[:, :, None, :top_k], 1e-9, 1.0)),
        -3.0,
        3.0,
    )
    pmi_milli = np.rint(pmi * 1000.0).astype(int)

    color_lm = _collect_color_lm(grid_arr)
    chosen_params = dict(DEFAULT_PARAMS)
    if params:
        chosen_params.update(params)

    payload = {
        "source": RUN,
        "tier_cuts": list(TIER_CUTS),
        "top_k": top_k,
        "patterns": patterns,
        "calib_logr": calib_milli.tolist(),
        "pmi_log": pmi_milli.tolist(),
        "color_lm": color_lm,
        "params": chosen_params,
    }
    raw_bytes = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    rhythm_sha = hashlib.sha256(raw_bytes).hexdigest()

    output.mkdir(parents=True, exist_ok=True)
    (output / "rhythm_lm.json").write_bytes(raw_bytes)
    receipt = {
        "source": RUN,
        "source_sha256": meta["sha256"],
        "split": "train",
        "windows": len(rows),
        "beats": int(beat_ids.size),
        "hits": int((grid_arr > 0).sum()),
        "vocab_size": v,
        "top_k": top_k,
        "manifests": actual_manifests,
        "params": chosen_params,
        "rhythm_lm": rhythm_sha,
    }
    (output / "training.json").write_text(
        json.dumps(receipt, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(receipt, ensure_ascii=False))
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--calib-weight", type=float, default=DEFAULT_PARAMS["calib_weight"]
    )
    parser.add_argument(
        "--pmi-weight", type=float, default=DEFAULT_PARAMS["pmi_weight"]
    )
    parser.add_argument(
        "--rhythm-temp", type=float, default=DEFAULT_PARAMS["rhythm_temp"]
    )
    parser.add_argument(
        "--phrase-echo-weight",
        type=float,
        default=DEFAULT_PARAMS["phrase_echo_weight"],
    )
    parser.add_argument(
        "--color-lm-weight", type=float, default=DEFAULT_PARAMS["color_lm_weight"]
    )
    parser.add_argument("--use-gru", type=float, default=DEFAULT_PARAMS["use_gru"])
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    build(
        args.root.resolve(),
        args.output,
        params={
            "calib_weight": args.calib_weight,
            "pmi_weight": args.pmi_weight,
            "rhythm_temp": args.rhythm_temp,
            "phrase_echo_weight": args.phrase_echo_weight,
            "color_lm_weight": args.color_lm_weight,
            "use_gru": args.use_gru,
        },
        overwrite=args.overwrite,
    )
