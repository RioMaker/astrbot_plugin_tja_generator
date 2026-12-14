"""Train C1 on measured scroll crossings in the original song partitions."""

import argparse
import hashlib
import io
import json
import sys
from datetime import datetime, timedelta, timezone
from fractions import Fraction
from importlib import import_module
from pathlib import Path

import numpy as np

PLUGIN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PLUGIN.parent))
overtake = import_module(f"{PLUGIN.name}.overtake")
DATASET = "ese-8bar-grid48-v1"
MANIFEST = "dd8334a30bc3417d12e216f2e71917bf2b63663daf8da3814fcc0907abed68d2"
SEED = 3101


def digest(data):
    return hashlib.sha256(data).hexdigest()


def write_json(path, data):
    path.write_bytes((json.dumps(data, indent=2) + "\n").encode())


def phrases(lines):
    """Yield consecutive single hits on a common 4/4 clock, with scroll labels.

    A directive can appear between any two digits. Only a comma determines
    the denominator. A roll, meter or tempo change breaks the phrase.
    """
    speed = 1.0
    measure = Fraction(1)
    bar = 0
    slots = []
    events = []
    for line in lines:
        if line.startswith("#"):
            cmd, *args = line.upper().split()
            if cmd == "#SCROLL":
                speed = float(args[0]) if len(args) == 1 else 0.0
            elif cmd == "#MEASURE":
                if slots or len(args) != 1:
                    return
                measure = Fraction(args[0])
            elif cmd == "#BPMCHANGE":
                slots.append(None)
            elif cmd not in {
                "#GOGOSTART",
                "#GOGOEND",
                "#BARLINEON",
                "#BARLINEOFF",
                "#LYRIC",
            }:
                return
            continue
        for digit in "".join(line.split()):
            if digit != ",":
                slots.append((digit, speed))
                continue
            n = len(slots) - slots.count(None)
            i = 0
            for slot in slots:
                if slot is None or measure != 1 or slot[0] not in "01234":
                    if len(events) >= 2:
                        yield np.asarray(events)
                    events = []
                    if slot is None:
                        continue
                elif slot[0] != "0":
                    events.append((bar + i / n, int(slot[0]), slot[1]))
                i += 1
            slots.clear()
            bar += 1
    if len(events) >= 2:
        yield np.asarray(events)


def labels(events, idx):
    a = events[idx, 2]
    b = events[idx + 1, 2]
    gap = events[idx + 1, 0] - events[idx, 0]
    valid = (a > 0) & (b > 0) & np.isfinite(a) & np.isfinite(b)
    # x = speed * (time_to_hit). At the crossing x is the same for both.
    crossing = valid & (a > b) & (gap * a * b < 0.90 * (a - b))
    y = np.zeros(len(idx), np.float32)
    y[crossing] = np.log2(a[crossing] / b[crossing])
    return valid, y


def dataset(root, corpus, split):
    from model import read_split
    from tja import COURSES, courses, load_json

    folder = root / "data/sets" / DATASET
    manifest = folder / "manifest.json"
    if digest(manifest.read_bytes()) != MANIFEST:
        raise ValueError("Unknown song partitions")
    info = load_json(manifest)
    if (
        digest((folder / "files.jsonl").read_bytes())
        != info["checksums"]["files.jsonl"]
    ):
        raise ValueError("Song list mismatch")
    corpus = corpus or Path(info["corpus"])
    groups = {}
    features, targets, ids = [], [], []
    for index, item in enumerate(read_split(folder, "files")):
        if groups.setdefault(item["group"], item["split"]) != item["split"]:
            raise ValueError("Cross-partition song")
        if item["split"] != split:
            continue
        raw = (corpus / item["path"]).read_bytes()
        if digest(raw) != item["tja_sha256"]:
            raise ValueError("TJA source mismatch")
        for chart in courses(raw.decode(item["encoding"])):
            if (
                chart.start != "#START"
                or not chart.complete
                or chart.headers.get("COURSE", "").lower() not in COURSES
                or chart.headers.get("STYLE", "single").lower() not in ("single", "1")
                or any(line.upper().startswith("#BRANCH") for line in chart.lines)
            ):
                continue
            for events in phrases(chart.lines):
                idx, x = overtake.candidates(events[:, 0], events[:, 1])
                valid, y = labels(events, idx)
                if valid.any():
                    features.append(x[valid])
                    targets.append(y[valid])
                    ids.append(np.full(valid.sum(), index))
    x, y, ids = map(np.concatenate, (features, targets, ids))
    pos = y > 0
    stats = {
        "split": split,
        "files": len(np.unique(ids)),
        "candidates": len(y),
        "positive_files": len(np.unique(ids[pos])),
        "crossings": int(pos.sum()),
    }
    return x, y, ids, stats


def train(root, corpus):
    import onnxruntime as ort
    import torch
    from torch import nn
    from torch.nn import functional as F

    stamp = datetime.now(timezone(timedelta(hours=8))).strftime("%Y%m%d-%H%M%S")
    run = stamp + "-overtake"
    folder = root / "runs" / run
    folder.mkdir(exist_ok=False)
    source = folder / "source"
    source.mkdir()
    for file in (
        Path(__file__),
        Path(overtake.__file__),
        root / "src/tja.py",
        root / "src/model.py",
    ):
        (source / file.name).write_bytes(file.read_bytes())
    config = {
        "run": run,
        "code": "C1",
        "dataset": DATASET,
        "manifest_sha256": MANIFEST,
        "seed": SEED,
        "epochs": 30,
        "lr": 0.004,
        "batch": 64,
        "torch": torch.__version__,
        "onnxruntime": ort.__version__,
        "numpy": np.__version__,
    }
    write_json(folder / "config.json", config)
    features, y, files, stats = dataset(root, corpus, "train")
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    x = torch.from_numpy(features)
    net = nn.Sequential(
        nn.Linear(x.shape[1], 24), nn.SiLU(), nn.Dropout(0.2), nn.Linear(24, 2)
    )
    opt = torch.optim.AdamW(net.parameters(), lr=config["lr"])
    yes, no = (torch.from_numpy(np.flatnonzero(mask)) for mask in (y > 0, y == 0))
    # Avoid letting a few very repetitive charts dominate the positive class.
    counts = np.bincount(files[y > 0], minlength=files.max() + 1)
    weights = torch.from_numpy(
        (1 / np.sqrt(counts.clip(min=1)[files])).astype(np.float32)
    )
    target = torch.from_numpy(y)
    losses = []
    for _ in range(config["epochs"]):
        values = []
        for pos in yes[torch.randperm(len(yes))].split(config["batch"]):
            neg = no[torch.randint(len(no), (len(pos) * 8,))]
            logits, speed = net(x[torch.cat((pos, neg))]).unbind(1)
            cost = F.softplus(-logits[: len(pos)]) + F.smooth_l1_loss(
                speed[: len(pos)], target[pos], reduction="none", beta=0.25
            )
            loss = (cost * weights[pos]).sum() / weights[pos].sum() + F.softplus(
                logits[len(pos) :]
            ).mean()
            if not torch.isfinite(loss):
                raise ValueError("Non-finite loss")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            values.append(loss.item())
        losses.append(float(np.mean(values)))
    write_json(folder / "loss.json", losses)
    net.eval()
    buffer = io.BytesIO()
    torch.onnx.export(
        net,
        (x[:4],),
        buffer,
        opset_version=17,
        dynamo=False,
        input_names=["pairs"],
        output_names=["scores"],
        dynamic_axes={"pairs": {0: "count"}, "scores": {0: "count"}},
    )
    data = buffer.getvalue()
    session = ort.InferenceSession(data, providers=["CPUExecutionProvider"])
    check = x[torch.cat((yes, no[:1024]))]
    (actual,) = session.run(None, {"pairs": check.numpy()})
    expected = net(check).detach().numpy()
    np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=1e-5)
    weights_dir = root / "weights" / run
    weights_dir.mkdir(exist_ok=False)
    info = {
        **config,
        **stats,
        "parameters": sum(p.numel() for p in net.parameters()),
        "checked_pairs": len(actual),
        "max_error": float(np.max(np.abs(expected - actual))),
        "sha256": digest(data),
    }
    (weights_dir / "overtake.onnx").write_bytes(data)
    write_json(weights_dir / "training.json", info)
    write_json(folder / "receipt.json", info)
    print(json.dumps(info))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--corpus", type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.root / "src"))
    train(args.root, args.corpus)
