"""Offline human-likeness evaluation with rhythm metrics, discriminator AUC and phrase repeats.

Run in the training environment:
    python -B tools/eval_humanlike.py MODEL_ROOT [--split val|test] [--corpus ESE_ROOT] [--output PATH]
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

TOOLS_DIR = Path(__file__).resolve().parent
PLUGIN = TOOLS_DIR.parent
sys.path.insert(0, str(TOOLS_DIR))
sys.path.insert(0, str(PLUGIN.parent))

import score_audio8
import section_data

audio = score_audio8.audio
releases = score_audio8.releases
sections = audio.sections


def _beat_codes(grid: np.ndarray) -> np.ndarray:
    weights = 1 << np.arange(11, -1, -1, dtype=np.int64)
    return ((grid > 0).reshape(len(grid), -1, 12) @ weights).astype(np.int64)


def _train_beat_vocab(root: Path, threshold: float = 1e-3) -> set[int]:
    sys.path.insert(0, str(root / "src"))
    from model import read_split

    cfg = json.loads(
        (root / "runs" / score_audio8.base_run / "config.json").read_text("utf-8")
    )
    rows = read_split(root / "data/sets" / cfg["dataset"], "train")
    truth = np.array([[int(t) for t in r["grid"]] for r in rows], np.int8)
    codes = _beat_codes(truth).ravel()
    counts = collections.Counter(codes.tolist())
    total = len(codes)
    return {code for code, cnt in counts.items() if cnt / total >= threshold}


def rare_beat_rate(grid: np.ndarray, common_vocab: set[int]) -> float:
    codes = _beat_codes(grid).ravel()
    rare = sum(1 for c in codes.tolist() if c not in common_vocab)
    return round(rare / max(len(codes), 1), 7)


def roc_auc(pos_scores: np.ndarray, neg_scores: np.ndarray) -> float:
    """Exact ROC AUC via rank sum (Mann-Whitney U), handling ties cleanly."""
    s = np.concatenate([pos_scores, neg_scores])
    order = np.argsort(s, kind="mergesort")
    s_sorted = s[order]
    n = len(s)
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and s_sorted[j] == s_sorted[i]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg_rank
        i = j
    n_pos = len(pos_scores)
    n_neg = len(neg_scores)
    sum_pos = ranks[:n_pos].sum()
    u = sum_pos - n_pos * (n_pos + 1) / 2.0
    return round(float(u / max(n_pos * n_neg, 1)), 7)


class ChartDiscriminator(nn.Module):
    """Lightweight 1D-CNN judge (~45k params) for distinguishing human vs generated 8-bar charts."""

    def __init__(self, width: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(5, width, kernel_size=7, padding=3),
            nn.GELU(),
            nn.Conv1d(width, width, kernel_size=5, padding=2, stride=2),
            nn.GELU(),
            nn.Conv1d(width, width, kernel_size=5, padding=2, stride=2),
            nn.GELU(),
            nn.Conv1d(width, width, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.head = nn.Sequential(
            nn.Linear(width * 2, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )

    def forward(self, x_ids: torch.Tensor) -> torch.Tensor:
        # x_ids: [B, T] int64 in 0..4
        oh = F.one_hot(x_ids.long(), num_classes=5).float().permute(0, 2, 1)
        h = self.net(oh)
        pooled = torch.cat([h.mean(dim=-1), h.amax(dim=-1)], dim=-1)
        return self.head(pooled).squeeze(-1)


def _generate_split(
    root: Path, split: str, release_ids: list[str]
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    _, _, truth, cases = score_audio8.benchmark_inputs(root, split)
    cached_cases = list(cases())
    preds = {}
    for rid in release_ids:
        release = releases.MEL_RELEASES[rid]
        model = audio.AudioEightModel(release)
        model.verify()
        results = []
        for mel, chart, options in cached_cases:
            res = model.generate_features(mel, chart, options)
            results.append([int(t) for bar in res["bars"] for t in bar])
        pred = np.zeros_like(truth)
        pred[:, ::3] = np.array(results, np.int8)
        preds[rid] = pred
    return truth, preds


def train_discriminator(
    root: Path, *, stride: int = 3, epochs: int = 6, seed: int = 20261217
) -> ChartDiscriminator:
    """Train solely on train split: human charts (pos=1) vs frozen R2 (neg=0)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    truth_tr, preds_tr = _generate_split(root, "train", [releases.STABLE.id])
    neg_tr = preds_tr[releases.STABLE.id]

    pos_x = torch.from_numpy(truth_tr[:, ::stride].copy())
    neg_x = torch.from_numpy(neg_tr[:, ::stride].copy())
    x_all = torch.cat([pos_x, neg_x], dim=0)
    y_all = torch.cat([torch.ones(len(pos_x)), torch.zeros(len(neg_x))], dim=0)

    net = ChartDiscriminator(width=64)
    opt = torch.optim.AdamW(net.parameters(), lr=1.5e-3, weight_decay=1e-2)
    batch_size = 128
    for _ in range(epochs):
        net.train()
        perm = torch.randperm(len(x_all))
        for i in range(0, len(x_all), batch_size):
            idx = perm[i : i + batch_size]
            logits = net(x_all[idx])
            loss = F.binary_cross_entropy_with_logits(logits, y_all[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    net.eval()
    return net


@torch.inference_mode()
def score_discriminator(
    net: ChartDiscriminator, arr: np.ndarray, *, stride: int = 3
) -> np.ndarray:
    x = torch.from_numpy(arr[:, ::stride].copy())
    outs = []
    for chunk in x.split(256):
        outs.append(net(chunk).numpy())
    return np.concatenate(outs)


def eval_phrase_repeat(
    root: Path, corpus: Path | None, split: str, release_ids: list[str]
) -> dict:
    """Measure how often audio-similar 4-bar phrases repeat rhythm patterns in whole songs."""
    models = {
        rid: audio.AudioEightModel(releases.MEL_RELEASES[rid]) for rid in release_ids
    }
    for m in models.values():
        m.verify()

    weights = 1 << np.arange(11, -1, -1, dtype=np.int64)
    stats = {"truth": [0, 0], **{rid: [0, 0] for rid in release_ids}}

    for _item, mel, chart, opts, valid, notes, _gogo in section_data.charts(
        root, split, corpus
    ):
        ticks = np.arange(chart.measures * 48) * 5 / chart.bpm - chart.offset
        valid = valid & (
            ((ticks >= 0) & (ticks * audio.FPS <= len(mel) - 1)).reshape(-1, 48).any(1)
        )
        # Use reference R4/R5 windows to get repeat indices deterministically
        ref_model = models[release_ids[0]]
        cond = ref_model.condition(chart, opts)
        windows = list(ref_model.windows(mel, chart, cond))
        song = sections.describe(windows, chart, cond)
        repeat = song.repeat
        pairs = [
            (b, int(repeat[b]))
            for b in range(len(repeat))
            if 0 <= repeat[b] < b and valid[b] and valid[int(repeat[b])]
        ]
        if not pairs:
            continue

        def count_matches(
            bar_grid: np.ndarray,
            bucket: list[int],
            pairs: list[tuple[int, int]] = pairs,
        ) -> None:
            beats = ((bar_grid > 0).reshape(len(bar_grid), 4, 12) @ weights).astype(
                np.int64
            )
            for b, r in pairs:
                active = (beats[b] > 0) | (beats[r] > 0)
                bucket[0] += int((active & (beats[b] == beats[r])).sum())
                bucket[1] += int(active.sum())

        count_matches(notes, stats["truth"])
        for rid, model in models.items():
            res = model.generate_features(mel, chart, opts)
            grid = "".join(c + "00" for c in "".join(res["bars"]))
            pred = np.frombuffer(grid.encode(), np.uint8).reshape(-1, 48) - 48
            count_matches(pred, stats[rid])

    return {
        k: {
            "matched_beats": m,
            "active_beats": tot,
            "rate": round(m / max(tot, 1), 7),
        }
        for k, (m, tot) in stats.items()
    }


def run_eval(
    root: Path,
    split: str,
    corpus: Path | None,
    release_ids: list[str],
    *,
    skip_sections: bool = False,
    disc_cache: Path | None = None,
) -> dict:
    common_vocab = _train_beat_vocab(root)
    truth, preds = _generate_split(root, split, release_ids)

    if disc_cache is not None and disc_cache.is_file():
        print(f"Loading cached discriminator from {disc_cache}...", flush=True)
        disc_16 = ChartDiscriminator(width=64)
        disc_16.load_state_dict(
            torch.load(disc_cache, map_location="cpu", weights_only=True)
        )
        disc_16.eval()
    else:
        print(
            "Training independent 16th-grid discriminator on train split...", flush=True
        )
        disc_16 = train_discriminator(root, stride=3, epochs=6)
        if disc_cache is not None:
            disc_cache.parent.mkdir(parents=True, exist_ok=True)
            torch.save(disc_16.state_dict(), disc_cache)
    pos_16 = score_discriminator(disc_16, truth, stride=3)

    report = {
        "split": split,
        "windows": len(truth),
        "human_rare_beat_rate": rare_beat_rate(truth, common_vocab),
        "versions": {},
    }
    for rid in release_ids:
        pred = preds[rid]
        summary = score_audio8.summarize(truth, pred)
        neg_16 = score_discriminator(disc_16, pred, stride=3)
        report["versions"][rid] = {
            **summary,
            "rare_beat_rate": rare_beat_rate(pred, common_vocab),
            "disc_auc_16th": roc_auc(pos_16, neg_16),
        }

    if not skip_sections:
        song_ids = [
            rid
            for rid in ("audio8-r4", "audio8-r5", "audio8-r6", "audio8-r8")
            if rid in release_ids
        ]
        if song_ids:
            print(
                f"Evaluating whole-song phrase repeat consistency on {split}...",
                flush=True,
            )
            report["phrase_repeat"] = eval_phrase_repeat(root, corpus, split, song_ids)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--corpus", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--releases", nargs="*", default=None)
    parser.add_argument("--skip-sections", action="store_true")
    parser.add_argument("--disc-cache", type=Path, default=None)
    args = parser.parse_args()

    default_ids = [
        r
        for r in (
            "audio8-r1",
            "audio8-r2",
            "audio8-r3",
            "audio8-r4",
            "audio8-r6",
            "audio8-r8",
        )
        if r in releases.MEL_RELEASES
    ]
    rids = args.releases or default_ids
    report = run_eval(
        args.root.resolve(),
        args.split,
        args.corpus,
        rids,
        skip_sections=args.skip_sections,
        disc_cache=args.disc_cache,
    )
    text = json.dumps(report, indent=2, ensure_ascii=False)
    print(text)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
