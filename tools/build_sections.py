"""Train R5 on intact songs. Select by validation loss, never use the test split."""

import argparse
import hashlib
import io
import json
from datetime import datetime, timedelta, timezone
from importlib import import_module
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from section_data import (
    BASE,
    PLUGIN,
    audio,
    charts,
    manifests,
    releases,
    relief_labels,
    targets,
)
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence, pad_sequence

sections = import_module(f"{PLUGIN.name}.sections")
SEED = 5105
EPOCHS = 24
BATCH = 32


def write_json(path, obj):
    path.write_bytes((json.dumps(obj, indent=2) + "\n").encode())


def examples(root, corpus, split):
    base = audio.AudioEightModel(releases.ADAPTIVE)
    x, y, masks, groups = [], [], [], set()
    for item, mel, chart, opts, valid, notes, gogo in charts(root, split, corpus):
        cond = base.condition(chart, opts)
        song = sections.describe(base.windows(mel, chart, cond), chart, cond)
        x.append(torch.from_numpy(song.inputs))
        mask = valid & song.valid.any(axis=1)
        stats = targets(notes, gogo)
        y.append(torch.from_numpy(np.column_stack([stats, relief_labels(stats, mask)])))
        masks.append(torch.from_numpy(mask))
        groups.add(item["group"])
    lengths = torch.tensor(list(map(len, x)))
    data = [pad_sequence(values, batch_first=True) for values in (x, y, masks)]
    labels = data[1][data[2]]
    stats = {
        "groups": len(groups),
        "charts": len(x),
        "bars": int(lengths.sum()),
        "scored": len(labels),
        "empty": int(labels[:, 2].sum()),
        "gogo": int((labels[:, 3] >= 0.5).sum()),
        "relief": int((labels[:, 4] == 1).sum()),
    }
    print(split, stats, flush=True)
    return (*data, lengths), stats


class Planner(nn.Module):
    def __init__(self, sample):
        super().__init__()
        self.register_buffer("mean", sample.mean(0))
        self.register_buffer("scale", sample.std(0).clamp(min=0.12))
        self.project = nn.Sequential(
            nn.Linear(sample.shape[-1], 48),
            nn.LayerNorm(48),
            nn.SiLU(),
            nn.Dropout(0.15),
        )
        self.gru = nn.GRU(48, 32, batch_first=True, bidirectional=True)
        self.head = nn.Sequential(
            nn.Linear(112, 32), nn.SiLU(), nn.Dropout(0.1), nn.Linear(32, 5)
        )

    def forward(self, x, lengths=None):
        z = self.project(((x - self.mean) / self.scale).clamp(-6, 6))
        if lengths is None:
            state = self.gru(z)[0]
        else:
            packed = pack_padded_sequence(
                z, lengths, batch_first=True, enforce_sorted=False
            )
            state = pad_packed_sequence(self.gru(packed)[0], batch_first=True)[0]
        delta = self.head(torch.cat([z, state], dim=-1))
        # Residuals over Audio8, then logits for rest, GoGo and internal relief.
        return torch.cat(
            [
                16 * x[:, :, :1] + 4 * delta[:, :, :1],
                15 * x[:, :, 1:2] + 4 * delta[:, :, 1:2],
                delta[:, :, 2:],
            ],
            dim=-1,
        )


def objective(net, data, ids):
    x, y, mask, sizes = data
    lengths = sizes[ids]
    width = int(lengths.max())
    keep = mask[ids, :width]
    output = net(x[ids, :width], lengths)
    expected = y[ids, :width]
    pred = output[keep]
    target = expected[keep]
    error = (pred[:, :2] - target[:, :2]).square()
    rest, gogo, relief = F.binary_cross_entropy_with_logits(
        pred[:, 2:], target[:, 2:].clamp(min=0), reduction="none"
    ).unbind(1)
    local = (
        error[:, 0] / 8
        + error[:, 1] / 12
        + rest * (1 + 2 * target[:, 2])
        + 0.16 * gogo
        + 0.35 * relief * (target[:, 4] >= 0) * (1 + 4 * (target[:, 4] == 1))
    ).mean()
    # Match the shape of the phrase even if one hit moves across a bar line.
    contiguous = keep.unfold(1, 4, 1).all(dim=-1)
    delta = output[:, :, :2] - expected[:, :, :2]
    phrase = delta.unfold(1, 4, 1).mean(dim=-1)[contiguous]
    return local + phrase.square().mean() / 10


def export(net, data):
    buf = io.BytesIO()
    x, _, _, sizes = data
    torch.onnx.export(
        net,
        (x[:1, :8],),
        buf,
        opset_version=17,
        dynamo=False,
        input_names=["bars"],
        output_names=["plan"],
        dynamic_axes={"bars": {1: "measures"}, "plan": {1: "measures"}},
    )
    binary = buf.getvalue()
    settings = ort.SessionOptions()
    settings.intra_op_num_threads = 1
    session = ort.InferenceSession(binary, settings, providers=["CPUExecutionProvider"])
    worst = 0.0
    with torch.no_grad():
        for i, length in enumerate(sizes):
            sample = x[i : i + 1, :length]
            (actual,) = session.run(None, {"bars": sample.numpy()})
            expected = net(sample).numpy()
            np.testing.assert_allclose(actual, expected, atol=2e-5, rtol=1e-5)
            worst = max(worst, float(np.max(np.abs(actual - expected))))
    return binary, worst


def train(root, corpus):
    stamp = datetime.now(timezone(timedelta(hours=8))).strftime("%Y%m%d-%H%M%S")
    run = stamp + "-audio8-r5"
    folder = root / "runs" / run
    source = folder / "source"
    source.mkdir(parents=True, exist_ok=False)
    for path in (
        Path(__file__),
        Path(__file__).with_name("section_data.py"),
        Path(sections.__file__),
        Path(audio.__file__),
        root / "src/tja.py",
    ):
        (source / path.name).write_bytes(path.read_bytes())
    config = {
        "run": run,
        "source": BASE,
        "placement": releases.ADAPTIVE.placement,
        "manifests": manifests(root)[1],
        "seed": SEED,
        "epochs": EPOCHS,
        "lr": 0.003,
        "batch": BATCH,
        "torch": torch.__version__,
        "onnxruntime": ort.__version__,
        "numpy": np.__version__,
        "selection": "minimum masked validation objective",
    }
    write_json(folder / "config.json", config)
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    training, train_stats = examples(root, corpus, "train")
    validation, val_stats = examples(root, corpus, "val")
    net = Planner(training[0][training[2]])
    opt = torch.optim.AdamW(net.parameters(), lr=config["lr"])
    steps = []
    best = float("inf")
    for epoch in range(1, EPOCHS + 1):
        net.train()
        if epoch in (15, 21):
            opt.param_groups[0]["lr"] *= 0.4
        losses = []
        for ids in torch.randperm(len(training[0])).split(BATCH):
            loss = objective(net, training, ids)
            if not torch.isfinite(loss):
                raise ValueError("Non-finite loss")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1)
            opt.step()
            losses.append(float(loss.detach()))
        net.eval()
        with torch.no_grad():
            val = float(objective(net, validation, torch.arange(len(validation[0]))))
        steps.append({"epoch": epoch, "train": float(np.mean(losses)), "val": val})
        if val < best:
            best, selected = val, epoch
            weights = {k: v.clone() for k, v in net.state_dict().items()}
        print(steps[-1], flush=True)
    write_json(folder / "loss.json", steps)
    net.load_state_dict(weights)
    binary, error = export(net, validation)
    info = {
        **config,
        "train": train_stats,
        "val": val_stats,
        "epoch": selected,
        "validation_loss": best,
        "parameters": sum(p.numel() for p in net.parameters()),
        "inputs": len(net.mean),
        "checked_charts": val_stats["charts"],
        "max_error": error,
        "sha256": hashlib.sha256(binary).hexdigest(),
    }
    dest = root / "weights" / run
    dest.mkdir(exist_ok=False)
    (dest / "sections.onnx").write_bytes(binary)
    write_json(dest / "training.json", info)
    write_json(folder / "receipt.json", info)
    print(json.dumps(info))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--corpus", type=Path)
    args = parser.parse_args()
    train(args.root.resolve(), args.corpus)
