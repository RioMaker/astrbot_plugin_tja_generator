"""Optimize expected reward over all nine actions of a one-step contextual bandit."""

import argparse
import json
from pathlib import Path

import numpy as np
from collect_feedback import SEED, calibration, save, snapshot, stamp
from section_data import PLUGIN, digest

EPOCHS = 180
WIDTH = 32
LR = 0.008


def rewards(row, curve):
    target = row["target"]
    constants, density, _ = np.asarray(curve).T
    goal = np.interp(target, constants, density)
    # Two readings of the hardest phrase. Whole-chart v2 stays out of
    # the objective. The only global constraints are density and hit count.
    return [
        -0.6 * abs(s["peak"] - target)
        - 0.4 * abs(s["clip_grade"] - target)
        - 0.45 * abs(s["mean_tps"] / goal - 1)
        - 0.55 * abs(s["hits"] / max(1, s["ideal_hits"]) - 1)
        for s in row["samples"]
    ]


def load_split(source, name, config):
    path = source / (name + ".jsonl")
    meta = json.loads((source / (name + ".json")).read_bytes())
    if meta["split"] != name or meta["sha256"] != digest(path):
        raise ValueError("Feedback was modified")
    rows = [json.loads(line) for line in path.read_bytes().splitlines()]
    if len(rows) != meta["charts"] or any(
        [s["action"] for s in r["samples"]] != list(range(len(calibration.ACTIONS)))
        for r in rows
    ):
        raise ValueError("Missing feedback action")
    return (
        {r["group"] for r in rows},
        np.asarray([r["context"] for r in rows]),
        np.asarray([rewards(r, config["anchors"]) for r in rows]),
        np.array([[s["error"] for s in r["samples"]] for r in rows]),
    )


def gradient(weights, x, reward, entropy):
    """Exact gradient of negative expected reward minus entropy for logged actions."""
    w1, b1, w2, b2 = weights
    hidden = np.tanh(x @ w1 + b1)
    logits = hidden @ w2 + b2
    z = logits - logits.max(axis=1, keepdims=True)
    logp = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
    p = np.exp(logp)
    loss = entropy * logp - reward
    dl = p * (loss - (loss * p).sum(axis=1, keepdims=True)) / len(x)
    dh = (dl @ w2.T) * (1 - hidden**2)
    return [x.T @ dh, dh.sum(axis=0), hidden.T @ dl, dl.sum(axis=0)]


def metrics(x, reward, error, weights):
    w1, b1, w2, b2 = weights
    act = np.argmax(np.tanh(x @ w1 + b1) @ w2 + b2, axis=1)
    idx = np.arange(len(x)), act
    return {
        "reward": float(reward[idx].mean()),
        "mae": float(abs(error[idx]).mean()),
        "bias": float(error[idx].mean()),
        "baseline_mae": float(abs(error[:, 0]).mean()),
        "baseline_bias": float(error[:, 0].mean()),
        "actions": np.bincount(act, minlength=len(calibration.ACTIONS)).tolist(),
    }


def train(source):
    config = json.loads((source / "config.json").read_bytes())
    for name, sha in config["source_sha256"].items():
        if digest(source / "source" / name) != sha:
            raise ValueError("Modified decoder snapshot")
    if config["actions"] != [list(action) for action in calibration.ACTIONS]:
        raise ValueError("Incompatible action list")
    groups, x, reward, error = load_split(source, "train", config)
    val_groups, v, vr, ve = load_split(source, "val", config)
    if groups & val_groups:
        raise ValueError("Song leaked into validation")
    output = source.parents[1]
    name = stamp() + "-audio8-r6"
    run = output / "runs" / name
    run.mkdir()
    snapshot(
        run / "source", ["tools/train_calibration.py", "calibration.py", "audio8.py"]
    )
    info = {
        "run": name,
        "source": source.name,
        "seed": SEED,
        "width": WIDTH,
        "lr": LR,
        "epochs": EPOCHS,
        "objective": "peak MAE (60% local, 40% recalibrated v2 clip) + relative density/count errors (45/55%)",
        "peak": config["peak"],
        "selection": "highest validation reward, earliest tie",
        "splits": {
            s: json.loads((source / (s + ".json")).read_bytes())
            for s in ("train", "val")
        },
        "source_config_sha256": digest(source / "config.json"),
        "trainer_sha256": digest(PLUGIN / "tools/train_calibration.py"),
        "decoder_sha256": digest(PLUGIN / "calibration.py"),
    }
    save(run / "config.json", info)
    mean, scale = x.mean(axis=0), np.maximum(x.std(axis=0), 0.001)
    x, v = (np.clip((a - mean) / scale, -4, 4) for a in (x, v))
    rng = np.random.default_rng(SEED)
    n_actions = len(calibration.ACTIONS)
    weights = [
        rng.normal(0, 0.25, (x.shape[1], WIDTH)),
        np.zeros(WIDTH),
        rng.normal(0, 0.08, (WIDTH, n_actions)),
        np.zeros(n_actions),
    ]
    first, second = ([np.zeros_like(w) for w in weights] for _ in range(2))
    best = None
    step = 0
    with (run / "history.jsonl").open("x", encoding="utf-8") as stream:
        for epoch in range(1, EPOCHS + 1):
            order = rng.permutation(len(x))
            entropy = 0.055 * (1 - epoch / EPOCHS) + 0.006
            for start in range(0, len(order), 64):
                idx = order[start : start + 64]
                grad = gradient(weights, x[idx], reward[idx], entropy)
                step += 1
                for i, g in enumerate(grad):
                    first[i] = 0.9 * first[i] + 0.1 * g
                    second[i] = 0.999 * second[i] + 0.001 * g * g
                    weights[i] -= (
                        LR
                        * (first[i] / (1 - 0.9**step))
                        / (np.sqrt(second[i] / (1 - 0.999**step)) + 1e-8)
                    )
            report = {
                "epoch": epoch,
                "entropy": entropy,
                "train": metrics(x, reward, error, weights),
                "val": metrics(v, vr, ve, weights),
            }
            print(json.dumps(report), file=stream, flush=True)
            if best is None or report["val"]["reward"] > best["val"]["reward"]:
                best = report
                policy = {
                    "mean": mean,
                    "scale": scale,
                    "anchors": np.array(config["anchors"]),
                    "bursts": np.array(config["bursts"]),
                    "peak": np.array(config["peak"]["weights"]),
                    "clip": np.array(config["peak"]["reward_weights"]),
                    **dict(zip(("w1", "b1", "w2", "b2"), weights)),
                }
                save(
                    run / f"epoch-{epoch:03}.json",
                    {
                        "run": name,
                        "actions": calibration.ACTIONS,
                        "policy": {k: a.tolist() for k, a in policy.items()},
                    },
                )
    dest = output / "weights" / name
    dest.mkdir(parents=True)
    final = dest / "policy.json"
    final.write_bytes((run / f"epoch-{best['epoch']:03}.json").read_bytes())
    info.update(
        selected=best,
        sha256=digest(final),
        base=config["base"],
        judge_v2=config["judge_v2"],
        manifests=config["manifests"],
    )
    save(run / "training.json", info)
    print(name, info["sha256"], best)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    train(parser.parse_args().source.resolve())
