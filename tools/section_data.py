"""Recover full charts on the original Audio8 song partitions."""

import hashlib
import json
import sys
from importlib import import_module
from pathlib import Path

import numpy as np

PLUGIN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PLUGIN.parent))
audio = import_module(f"{PLUGIN.name}.audio8")
releases = import_module(f"{PLUGIN.name}.releases")
BASE = releases.ADAPTIVE.run


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def manifests(root):
    config = json.loads((root / "runs" / BASE / "config.json").read_bytes())
    expected = json.loads((audio.ASSETS / "20261214/training.json").read_bytes())
    paths = {}
    for name, sha in expected["manifests"].items():
        folder = root / "data/sets" / config[name]
        if digest(folder / "manifest.json") != sha:
            raise ValueError(f"Unknown {name} partition")
        paths[name] = folder
    return paths, expected["manifests"]


def rows(folder, name):
    path = folder / (name + ".jsonl")
    info = json.loads((folder / "manifest.json").read_bytes())
    if digest(path) != info["checksums"][path.name]:
        raise ValueError(f"Modified list: {name}")
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def gogo_bars(lines):
    """Auxiliary training label only. A marker may occur inside a measure."""
    active = False
    values = []
    for line in lines:
        if line.startswith("#"):
            command = line.split()[0].upper()
            if command in ("#GOGOSTART", "#GOGOEND"):
                active = command == "#GOGOSTART"
            continue
        for digit in "".join(line.split()):
            if digit == ",":
                yield sum(values) / len(values) if values else float(active)
                values.clear()
            else:
                values.append(active)


def charts(root, split, corpus=None):
    """Use only matching TJA/audio pairs. Do not teach rolls as silence."""
    sys.path.insert(0, str(root / "src"))
    from tja import COURSES, courses, parse_course

    paths, _ = manifests(root)
    ds = paths["dataset"]
    corpus = corpus or Path(json.loads((ds / "manifest.json").read_bytes())["corpus"])
    cache = paths["audio"]
    features = json.loads((cache / "manifest.json").read_bytes())["files"]
    files = {row["path"]: row for row in rows(ds, "files")}
    excluded = {
        row["id"].rsplit("|", 1)[0]
        for row in rows(ds, "excluded_windows")
        if row["reason"] == "cross_split_near_duplicate"
    }
    groups = {}
    for item in rows(paths["labels"], "labels"):
        name, key = item["path"], item["audio_sha256"]
        info, entry = files[name], features[key]
        group = item["group"]
        if (
            info["group"] != group
            or groups.setdefault(group, item["split"]) != item["split"]
            or item["split"] != entry["split"]
            or item["split"] != info["split"]
            or not any(sha == key for _, sha in info["audio"])
        ):
            raise ValueError("Audio8 song split mismatch")
        if item["split"] != split or f"{name}|{item['course']}" in excluded:
            continue
        path, feature_file = corpus / name, cache / (key + ".npy")
        if (
            digest(path) != info["tja_sha256"]
            or digest(feature_file) != entry["sha256"]
        ):
            raise ValueError("Changed source chart or feature cache")
        for block in courses(path.read_text(encoding=info["encoding"])):
            if (
                COURSES.get(block.headers.get("COURSE", "").casefold())
                != item["course"]
            ):
                continue
            try:
                parsed = parse_course(block)
            except ValueError:
                continue
            if len(parsed.bars) >= 8 and 120 <= parsed.bpm <= 240:
                break
        else:
            raise ValueError("Missing single-player course")
        if parsed.hits != item["hits"]:
            raise ValueError("Mismatched difficulty label")
        n = len(parsed.bars)
        chart = audio.ChartRequest(
            "audio",
            "",
            "Audio8",
            "Edit" if item["course"] == "ura" else "Oni",
            8,
            float(parsed.bpm),
            float(parsed.offset),
            n * 4,
            "",
            False,
        )
        options = audio.GenerationOptions(
            "mid", "balanced", 16, item["constant"], 17, temperature=0.75
        )
        valid = np.array([bar is not None for bar in parsed.bars])
        grid = "".join(bar or "0" * audio.CELLS for bar in parsed.bars)
        notes = np.frombuffer(grid.encode(), np.uint8).reshape(n, audio.CELLS) - 48
        mel = np.load(feature_file, allow_pickle=False)
        gogo = np.array(list(gogo_bars(block.lines)), np.float32)
        if len(gogo) != n:
            raise ValueError("Invalid section alignment")
        yield item, mel, chart, options, valid, notes, gogo


def targets(notes, gogo):
    hits = notes != 0
    counts = hits.sum(axis=1)
    fast = np.zeros(len(notes))
    for i, row in enumerate(hits):
        fast[i] = np.sum(np.diff(np.flatnonzero(row)) <= 3)
    return np.column_stack([counts, fast, counts == 0, gogo]).astype(np.float32)


def relief_labels(y, valid):
    """Mark consecutive low-pressure bars inside the playable part of a song."""
    active = np.flatnonzero(valid & (y[:, 0] > 0))
    interior = np.zeros(len(y), bool)
    if len(active):
        interior[active[0] : active[-1] + 1] = True
    interior &= valid
    pressure = y[:, 0] + 0.5 * y[:, 1]
    low = interior & (pressure <= 0.55 * np.median(pressure[valid]))
    pair = low[1:] & low[:-1]
    relief = np.r_[pair, False] | np.r_[False, pair]
    return np.where(interior, relief, -1).astype(np.float32)
