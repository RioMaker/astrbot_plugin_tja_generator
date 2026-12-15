"""Build the optional R7 data pack offline. No remote model downloads at runtime."""

import argparse
import hashlib
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import onnx
from onnx import TensorProto, numpy_helper

SPL = "486643021f18a4d057d282fff1d11b89a30e9887"
HARM = "971366ce07f76f7236b6bca636e162ecc12e985f"
SP_HASH = {
    "bass": "ba4c4949a27222492cca49859901a873b4b71461dc48c7c5a51f93d31eb11f55",
    "drums": "7ae4002e5633634674f74dc3356d5875b0da894d59ce0f60e844bb8f9cb8aa92",
    "other": "3cc59116cb7195946ab9596d8ca25984d09c0f8a70db8cf85d063132f97bc61d",
    "vocals": "db47148ab1c52709ce694893f532c91abfe3edc4d46238939570e036a22878ca",
}
H_HASH = "c8e2612cd340ef57268f612eafba72360af3948dc8f3aaca0a8bf53333f13430"
PACK = "audio8-r7-stems-v2.zip"


def checked(path, digest):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Unexpected model digest: {path.name}")
    return data


def promote(data):
    """Keep the exact Spleeter weights but prevent FP16 overflow on loud blocks."""
    model = onnx.load_from_string(data)
    for tensor in model.graph.initializer:
        if tensor.data_type == TensorProto.FLOAT16:
            tensor.CopyFrom(
                numpy_helper.from_array(
                    numpy_helper.to_array(tensor).astype("f"), name=tensor.name
                )
            )
    for value in model.graph.value_info:
        if value.type.tensor_type.elem_type == TensorProto.FLOAT16:
            value.type.tensor_type.elem_type = TensorProto.FLOAT
    for node in model.graph.node:
        if node.op_type == "Cast":
            for attr in node.attribute:
                if attr.name == "to" and attr.i == TensorProto.FLOAT16:
                    attr.i = TensorProto.FLOAT
    onnx.checker.check_model(model)
    return model.SerializeToString()


def build(raw, output):
    output.mkdir(exist_ok=True, parents=True)
    with ZipFile(output / PACK, "x") as archive:

        def add(name, data):
            print(name, len(data), hashlib.sha256(data).hexdigest(), flush=True)
            archive.writestr(
                ZipInfo(name), data, compress_type=ZIP_DEFLATED, compresslevel=3
            )

        for stem, digest in SP_HASH.items():
            source = raw / "spleeter-4stems-onnx" / SPL / f"{stem}.fp16.onnx"
            add(stem + ".onnx", promote(checked(source, digest)))
        planner = raw / "lightcut-music-analysis-models" / HARM / "harmonix-fold0.onnx"
        add(planner.name, checked(planner, H_HASH))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    build(args.raw, args.output)
