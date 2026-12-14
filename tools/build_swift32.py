"""Train Swift32 from unquantized TJA in the original song partitions.

python -B tools/build_swift32.py MODEL_ROOT [--corpus ESE_ROOT]
No audio or chart excerpts are written into the inference package.
"""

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
swift = import_module(f"{PLUGIN.name}.swift32")
DATASET = "ese-8bar-grid48-v1"
MANIFEST = "dd8334a30bc3417d12e216f2e71917bf2b63663daf8da3814fcc0907abed68d2"
SEED = 3201
EPOCHS = 40


def digest(data):
    return hashlib.sha256(data).hexdigest()


def write_json(path, data):
    path.write_bytes((json.dumps(data, indent=2) + "\n").encode())


def measures(lines):
    """Only complete 4/4 bars. Tempo and scroll changes do not move grid slots."""
    measure = Fraction(1)
    partial = ""
    rolling = False
    for line in lines:
        if line.startswith("#"):
            if line.upper().startswith("#MEASURE"):
                token = line.split()
                if partial or len(token) != 2:
                    return
                measure = Fraction(token[1])
            continue
        partial += "".join(line.split())
        while "," in partial:
            bar, partial = partial.split(",", 1)
            skip = rolling or measure != 1
            for note in bar:
                if note in "56789":
                    rolling = note != "8"
                    skip = True
            if skip or not bar or set(bar) - set("01234"):
                continue
            grid = bytearray(swift.CELLS)
            for i, note in enumerate(bar):
                if note != "0":
                    slot, remainder = divmod(i * swift.CELLS, len(bar))
                    if remainder:
                        break
                    grid[slot] = int(note)
            else:
                if any(grid):
                    yield bytes(grid)


def dataset(root, corpus, split):
    from model import read_split
    from tja import COURSES, courses, load_json

    folder = root / "data/sets" / DATASET
    manifest = folder / "manifest.json"
    if digest(manifest.read_bytes()) != MANIFEST:
        raise ValueError("Unknown song partitions")
    corpus = corpus or Path(load_json(manifest)["corpus"])
    files = read_split(folder, "files")
    groups = {}
    bars, songs = [], []
    for index, item in enumerate(files):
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
            for bar in measures(chart.lines):
                bars.append(bar)
                songs.append(index)
    grid = np.frombuffer(b"".join(bars), np.uint8).reshape(-1, swift.CELLS)
    pos, x = swift.candidates(grid)
    y = grid.ravel()[pos]
    keep = y <= 2
    stats = {
        "split": split,
        "files": len(set(songs)),
        "bars": len(grid),
        "candidates": int(keep.sum()),
        "positive_files": len(
            set(np.asarray(songs)[pos[keep & (y > 0)] // swift.CELLS])
        ),
        "don": int((y == 1).sum()),
        "kat": int((y == 2).sum()),
    }
    return x[keep], y[keep], stats


def train(root, corpus):
    import onnxruntime as ort
    import torch
    from torch import nn
    from torch.nn import functional as F

    stamp = datetime.now(timezone(timedelta(hours=8))).strftime("%Y%m%d-%H%M%S")
    run = stamp + "-swift32"
    folder = root / "runs" / run
    folder.mkdir(exist_ok=False)
    source = folder / "source"
    source.mkdir()
    for file in (
        Path(__file__),
        Path(swift.__file__),
        root / "src/tja.py",
        root / "src/model.py",
    ):
        (source / file.name).write_bytes(file.read_bytes())
    config = {
        "run": run,
        "dataset": DATASET,
        "manifest_sha256": MANIFEST,
        "seed": SEED,
        "epochs": EPOCHS,
        "lr": 0.005,
        "batch": 128,
        "torch": torch.__version__,
        "onnxruntime": ort.__version__,
        "numpy": np.__version__,
    }
    write_json(folder / "config.json", config)
    x, y, stats = dataset(root, corpus, "train")
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    net = nn.Sequential(
        nn.Linear(x.shape[1], 24), nn.SiLU(), nn.Dropout(0.2), nn.Linear(24, 2)
    )
    opt = torch.optim.AdamW(net.parameters(), lr=config["lr"])
    yes, no = (torch.from_numpy(np.flatnonzero(mask)) for mask in (y > 0, y == 0))
    x = torch.from_numpy(x)
    kat = torch.from_numpy((y == 2).astype(np.float32))
    losses = []
    for _ in range(EPOCHS):
        values = []
        # Exhaust every measured positive once per epoch, resample rests.
        for pos in yes[torch.randperm(len(yes))].split(config["batch"]):
            neg = no[torch.randint(len(no), (len(pos) * 8,))]
            hit, color = net(x[torch.cat((pos, neg))]).unbind(1)
            loss = (
                F.softplus(-hit[: len(pos)]).mean()
                + F.softplus(hit[len(pos) :]).mean()
                + F.binary_cross_entropy_with_logits(color[: len(pos)], kat[pos])
            )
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
        input_names=["rhythm"],
        output_names=["logits"],
        dynamic_axes={"rhythm": {0: "slots"}, "logits": {0: "slots"}},
    )
    data = buffer.getvalue()
    session = ort.InferenceSession(data, providers=["CPUExecutionProvider"])
    check = x[torch.cat((yes, no[:1024]))]
    (actual,) = session.run(None, {"rhythm": check.numpy()})
    expected = net(check).detach().numpy()
    np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=1e-5)
    weights = root / "weights" / run
    weights.mkdir(exist_ok=False)
    info = {
        **config,
        **stats,
        "parameters": sum(p.numel() for p in net.parameters()),
        "checked_slots": len(actual),
        "max_error": float(np.max(np.abs(expected - actual))),
        "sha256": digest(data),
    }
    (weights / "swift32.onnx").write_bytes(data)
    write_json(weights / "training.json", info)
    write_json(folder / "receipt.json", info)
    print(json.dumps(info))
    return weights


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--corpus", type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.root / "src"))
    train(args.root, args.corpus)
