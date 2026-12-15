"""Pinned external R7 graphs. Import SciPy and create sessions only for R7."""

from __future__ import annotations

import hashlib
import shutil
import zlib
from pathlib import Path
from zipfile import BadZipFile, ZipFile

from .chart import ChartConfigError

PACK = "audio8-r7-stems-v2.zip"
GRAPHS = {
    "bass.onnx": (
        39361539,
        "298b11a9478632a025871fe8ecb8d7db19f9688cd17d51454f80e142c3515f93",
    ),
    "drums.onnx": (
        39361540,
        "475df995a04cd645a6a70da472eb3afac5fa4406d4c866a7cc7c5dac1e22a5f6",
    ),
    "other.onnx": (
        39361540,
        "fd131769f4cbe2d87a4ebb3d818c5a43511833203f284be32b7fc3fe340b10fd",
    ),
    "vocals.onnx": (
        39361541,
        "8b041c624a0be31643192aabe5a114a66fe53b96be40fcffe4ea8a99b32286d2",
    ),
    "harmonix-fold0.onnx": (
        3432887,
        "c8e2612cd340ef57268f612eafba72360af3948dc8f3aaca0a8bf53333f13430",
    ),
}
# Pin the actual graph bytes, independent of the system's ZIP compressor.
FINGERPRINT = hashlib.sha256(
    "".join(digest for _, digest in GRAPHS.values()).encode()
).hexdigest()


def dependencies():
    if not shutil.which("ffmpeg"):
        raise ChartConfigError("R7-D 分轨需要安装 FFmpeg。")
    try:
        from . import r7_features
    except ImportError as exc:
        raise ChartConfigError("R7-D 分轨需要 SciPy，请参阅 R7.md。") from exc
    return r7_features


def load_pack(data_dir: Path | None, *, verify_only=False):
    if data_dir is None or not (data_dir / PACK).is_file():
        raise ChartConfigError(f"请先按 R7.md 将 {PACK} 安装到插件数据目录。")
    dependencies()
    sessions = []
    try:
        with ZipFile(data_dir / PACK) as archive:
            if sorted(archive.namelist()) != sorted(GRAPHS):
                raise ValueError("graph list")
            for name, (size, digest) in GRAPHS.items():
                if archive.getinfo(name).file_size != size:
                    raise ValueError("graph size")
                data = archive.read(name)
                if hashlib.sha256(data).hexdigest() != digest:
                    raise ValueError("graph digest")
                if not verify_only:
                    sessions.append(_session(data))
    except (BadZipFile, EOFError, OSError, RuntimeError, ValueError, zlib.error) as exc:
        raise ChartConfigError(
            "R7-D 分轨或段落模型包校验失败，请重新安装模型包。"
        ) from exc
    if not verify_only:
        return sessions[:4], sessions[4]


def _session(data):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    opts.enable_cpu_mem_arena = False
    opts.enable_mem_pattern = False
    return ort.InferenceSession(data, opts, providers=["CPUExecutionProvider"])
