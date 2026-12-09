"""Export the trained eight-bar Transformer as a CPU inference asset."""

import argparse
import hashlib
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import onnx
import onnxruntime as ort
import torch
from torch import nn


class NextToken(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, tokens, features):
        return self.model(tokens, features)[:, -1, :]


def export(project: Path, run: str, output: Path) -> None:
    weights = project / "weights" / run
    meta = json.loads((weights / "metadata.json").read_text("utf-8"))
    source = project / "runs" / run / "source"
    for name in ("model.py", "tja.py"):
        digest = hashlib.sha256((source / name).read_bytes()).hexdigest()
        if digest != meta["source_sha256"][name]:
            raise ValueError(f"training source checksum mismatch: {name}")
    sys.path.insert(0, str(source))
    from model import BOS, STEPS, condition, load_model

    torch.set_num_threads(1)
    model, meta = load_model(weights)
    model = NextToken(model).eval()
    features = torch.tensor([condition(180.0, "mid", "complex")])
    example = torch.tensor([[BOS, 0, 25, 50]], dtype=torch.long)
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as stage, torch.inference_mode():
        path = Path(stage) / "first8.onnx"
        torch.onnx.export(
            model,
            (example, features),
            str(path),
            input_names=["tokens", "features"],
            output_names=["logits"],
            dynamic_axes={"tokens": {1: "steps"}},
            opset_version=17,
            dynamo=False,
        )
        onnx.checker.check_model(path)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        session = ort.InferenceSession(
            str(path), options, providers=["CPUExecutionProvider"]
        )
        rng = np.random.default_rng(17)
        max_error = 0.0
        for length in (1, 2, 16, 64, STEPS):
            tokens = np.array([[BOS, *rng.choice(meta["seen_tokens"], length - 1)]])
            for request in (
                (120, "low", "stamina", 2.0),
                (180.25, "mid", "complex", None),
                (240, "high", "complex", 11.1),
            ):
                features = torch.tensor([condition(*request)])
                expected = model(torch.from_numpy(tokens), features).numpy()
                (actual,) = session.run(
                    ["logits"], {"tokens": tokens, "features": features.numpy()}
                )
                np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=2e-5)
                max_error = max(max_error, float(np.max(np.abs(actual - expected))))
        manifest = {
            "run": meta["run"],
            "checkpoint_sha256": meta["sha256"],
            "onnx_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "opset": 17,
            "seen_tokens": meta["seen_tokens"],
            "constant_range": meta["conditions"]["constant_range"],
        }
        path.replace(output / path.name)
        (output / "first8.json").write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )
    print(f"{meta['run']}: CPU logits verified, max absolute error {max_error:.2g}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path, help="Transformer training project")
    parser.add_argument("run", help="training run ID")
    args = parser.parse_args()
    export(
        args.project.resolve(), args.run, Path(__file__).resolve().parents[1] / "models"
    )
