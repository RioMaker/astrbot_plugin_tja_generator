"""Build immutable Audio8 palette assets from the original training split only.

Run in the training environment with Python -B tools/build_audio8.py MODEL_ROOT NEW_DIR.
Never overwrite historical releases. Score and register the hashes separately.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

PLUGIN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PLUGIN))
from coloring import FEATURES, burst_bounds, structure

RUN = "20261212-152124-audio8"
SEED = 2718
EPOCHS = 7


def statistics(y):
    table = np.zeros((8, 128, 2), dtype=np.int64)
    rates = []
    for row in y:
        ticks = np.flatnonzero(row)
        changes = pairs = 0
        for a, b in burst_bounds(ticks):
            k = b - a
            if k < 3:
                continue
            group = ticks[a:b]
            bits = (row[group] % 2 == 0).astype(int)
            changes += np.count_nonzero(np.diff(bits))
            pairs += k - 1
            if (
                k not in (3, 5, 7)
                or group[0] <= 3
                or group[-1] >= 380
                or not np.all(np.diff(group) == 3)
            ):
                continue
            prefix = 1
            for bit in bits:
                table[k, prefix, bit] += 1
                prefix = prefix * 2 + bit
        if pairs >= 8:
            rates.append(changes / pairs)
    return {
        "source": RUN,
        "targets": np.quantile(rates, [0.25, 0.5, 0.75]).tolist(),
        "counts": {str(k): table[k, : 2**k].tolist() for k in (3, 5, 7)},
    }


def build(root, output):
    import onnxruntime as ort
    import torch
    from torch import nn
    from torch.nn import functional as F

    sys.path.insert(0, str(root / "src"))
    from tja import load_json, sha256
    from train_audio8 import load_examples, manifest_hashes

    from audio8 import load_weights

    if output.exists():
        raise FileExistsError(output)
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    base, meta = load_weights(root / "weights" / RUN)
    cfgfile = root / "runs" / RUN / "config.json"
    config = load_json(cfgfile)
    if (
        meta["manifest_sha256"] != manifest_hashes(config)
        or sha256(cfgfile) != meta["config_sha256"]
        or meta["sha256"]
        != load_json(PLUGIN / "models/audio8/manifest.json")["weights_sha256"]
    ):
        raise ValueError("Training input mismatch")
    rows, (frames, c, notes, _) = load_examples(config, "train")
    labels = notes.numpy()
    palette = statistics(labels)
    n = len(rows)
    lengths = (notes > 0).sum(1)
    m = int(lengths.max())
    x = np.zeros((n, m, FEATURES), np.float32)
    y = np.zeros((n, m), np.float32)
    with torch.no_grad():
        for i in range(0, n, 48):
            ctx = base(frames[i : i + 48], c[i : i + 48])[1].numpy()
            for j, v in enumerate(ctx):
                row = labels[i + j]
                pos = np.flatnonzero(row)
                x[i + j, : len(pos)] = structure(pos, v[pos], c[i + j].numpy())
                y[i + j, : len(pos)] = row[pos] % 2 == 0
    del frames
    x, y = torch.from_numpy(x), torch.from_numpy(y)
    mask = torch.arange(m)[None, :] < lengths[:, None]
    prev = F.pad(1 + y[:, :-1].long(), (1, 0))

    class ColorGRU(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Sequential(
                nn.Linear(FEATURES, 48), nn.LayerNorm(48), nn.GELU(), nn.Dropout(0.1)
            )
            self.token = nn.Embedding(3, 8)
            self.gru = nn.GRU(56, 48, batch_first=True)
            self.tail = nn.Linear(48, 1)

        def forward(self, features, previous, hidden=None):
            z = torch.cat((self.proj(features), self.token(previous)), -1)
            out, state = self.gru(z, hidden)
            return self.tail(out).squeeze(-1), state

    torch.manual_seed(SEED)
    model = ColorGRU()
    opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.01)
    for epoch in range(EPOCHS):
        if epoch == EPOCHS - 2:
            opt.param_groups[0]["lr"] = 0.001
        for ids in torch.randperm(n).split(96):
            length = int(lengths[ids].max())
            active = mask[ids, :length]
            pred, _ = model(x[ids, :length], prev[ids, :length])
            loss = (
                F.binary_cross_entropy_with_logits(
                    pred, y[ids, :length], reduction="none"
                )
                * active
            ).sum() / active.sum()
            if not torch.isfinite(loss):
                raise ValueError("Non-finite loss")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
    model.eval()
    import io

    buffer = io.BytesIO()
    # Five color candidates, one hit per step. Hidden state is explicit.
    args = (x[:5, :1], prev[:5, :1], torch.zeros(1, 5, 48))
    torch.onnx.export(
        model,
        args,
        buffer,
        opset_version=17,
        dynamo=False,
        input_names=["features", "previous", "hidden"],
        output_names=["logits", "state"],
    )
    data = buffer.getvalue()
    session = ort.InferenceSession(data, providers=["CPUExecutionProvider"])
    hidden = np.zeros((1, 5, 48), np.float32)
    with torch.no_grad():
        expected, last = model(x[:5], prev[:5])
    for j in range(m):
        logits, hidden = session.run(
            None,
            {
                "features": x[:5, j : j + 1].numpy(),
                "previous": prev[:5, j : j + 1].numpy(),
                "hidden": hidden,
            },
        )
        np.testing.assert_allclose(
            logits[:, 0], expected[:, j].numpy(), atol=2e-5, rtol=1e-4
        )
    np.testing.assert_allclose(hidden, last.numpy(), atol=2e-5, rtol=1e-4)
    output.mkdir(parents=True, exist_ok=False)
    (output / "color_gru.onnx").write_bytes(data)
    stats = json.dumps(palette, separators=(",", ":")).encode()
    (output / "palette.json").write_bytes(stats)
    receipt = {
        "source": RUN,
        "source_sha256": meta["sha256"],
        "split": "train",
        "windows": n,
        "hits": int(lengths.sum()),
        "seed": SEED,
        "epochs": EPOCHS,
        "parameters": sum(p.numel() for p in model.parameters()),
        "manifests": meta["manifest_sha256"],
        "torch": torch.__version__,
        "numpy": np.__version__,
        "onnxruntime": ort.__version__,
        "palette": hashlib.sha256(stats).hexdigest(),
        "gru": hashlib.sha256(data).hexdigest(),
        "checked_steps": m,
    }
    (output / "training.json").write_bytes(json.dumps(receipt, indent=2).encode())
    print(json.dumps(receipt))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    build(args.root.resolve(), args.output)
