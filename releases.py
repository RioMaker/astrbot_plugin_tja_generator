"""Local allowlist. A release pins weights, decoding strategy and calibration data."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, replace
from pathlib import Path

from .coloring import read_palette
from .first8 import MODEL_DIR, load_cpu_session
from .r7_pack import FINGERPRINT


@dataclass(frozen=True)
class AudioRelease:
    id: str
    name: str
    date: str
    description: str
    run: str
    placement: str
    color: str
    directory: str = ""
    palette: str = ""
    gru: str = ""
    extras: str = ""
    adaptive: bool = False
    section_run: str = ""
    sections: str = ""
    policy_run: str = ""
    policy: str = ""
    frontend: str = ""
    rhythm_run: str = ""
    rhythm: str = ""
    joint: str = ""
    test_only: bool = False
    phrase_recipe: str = ""

    def load(self, root: Path):
        directory = root / self.directory
        manifest = json.loads((directory / "manifest.json").read_text("utf-8"))
        if (
            manifest["run"] != self.run
            or manifest["placement"]["sha256"] != self.placement
            or manifest["color"]["sha256"] != self.color
        ):
            raise ValueError("Audio8 训练批次或校验清单不匹配")
        placement = load_cpu_session(directory / "placement.onnx", self.placement)
        color = load_cpu_session(directory / "color.onnx", self.color)
        return placement, color, self.run

    def load_colors(self, root: Path):
        folder = root / self.extras
        data = (folder / "palette.json").read_bytes()
        if hashlib.sha256(data).hexdigest() != self.palette:
            raise ValueError("Audio8 配色统计校验失败")
        stats = read_palette(data, LEGACY.run if self.frontend else self.run)
        gru = (
            load_cpu_session(folder / "color_gru.onnx", self.gru) if self.gru else None
        )
        return stats, gru

    def describe(self):
        hashes = {
            "placement": self.placement,
            "color": self.color,
            "palette": self.palette,
            "gru": self.gru,
            **({"sections": self.sections} if self.sections else {}),
            **({"policy": self.policy} if self.policy else {}),
            **({"rhythm": self.rhythm} if self.rhythm else {}),
            **(
                {
                    "frontend": self.frontend,
                    "memory_placement": LEGACY.placement,
                    "memory_color": LEGACY.color,
                }
                if self.frontend
                else {}
            ),
        }
        if self.joint:
            hashes["joint"] = self.joint
        if self.phrase_recipe:
            hashes.update(RHYTHM_LM.describe()["hashes"])
            hashes["phrase_recipe"] = self.phrase_recipe
        return {
            "id": self.id,
            "name": self.name,
            "date": self.date,
            "description": self.description,
            "run": self.run,
            "style_controls": bool(self.palette or self.joint),
            "adaptive": self.adaptive,
            "section_run": self.section_run,
            "policy_run": self.policy_run,
            **({"test_only": True} if self.test_only else {}),
            **({"joint": True} if self.joint else {}),
            **({"phrase": True} if self.phrase_recipe else {}),
            "hashes": hashes,
        }


_BASE = {
    "run": "20261212-152124-audio8",
    "placement": "ec1ee13a451f10c6ca306ae305db0a0c627b4a4a6ba67f3aa0e388282fc299b2",
    "color": "56341e0ded3648cbd514cd7f474b2615a47308b410d288906bd0ceca0751712e",
}
_COLORS = dict(
    **_BASE,
    extras="20261214",
    palette="1cc4eea9f5b1ddc9995b1dda50fadc7fb6dce7123868009d79816c0f8b1f4ade",
)
LEGACY = AudioRelease(
    "audio8-r1",
    "R1 · 原版",
    "2026-12-12",
    "保留原始逐打采样。风格和温度不参与音频配色。",
    **_BASE,
)
STABLE = AudioRelease(
    "audio8-r2",
    "R2 · 复合",
    "2026-12-14",
    "用训练谱校正三、五、七连配色，支持三档复合风格和温度。",
    **_COLORS,
)
EXPERIMENTAL = AudioRelease(
    "audio8-r3",
    "R3 · GRU",
    "2026-12-14",
    "实验版本。独立配色网络参考前后打距与连段位置，保留复合风格控制。",
    **_COLORS,
    gru="bdcca39560ebcb95672f48ea652072e6d91707129baad74aa2ceeb9ea046c24b",
)
ADAPTIVE = replace(
    STABLE,
    id="audio8-r4",
    name="R4 · 复合跟拍",
    description="沿用 R2 复合配色，依据打距、重音和重复乐句调整大饼，自动跟拍可识别小节内的明显变速。",
    adaptive=True,
)
ADAPTIVE_GRU = replace(
    EXPERIMENTAL,
    id="audio8-r4-gru",
    name="R4 · GRU 跟拍",
    description="沿用 R3 的 GRU 配色，提供相同的 R4 大饼调整与跟拍功能。当前使用 R3 时建议选此项。",
    adaptive=True,
)
SECTIONAL = replace(
    ADAPTIVE,
    id="audio8-r5",
    name="R5 · 乐段",
    date="2026-12-15",
    description="试用版。结合前后乐句与重复段分配打数、快打和留白，沿用 R4 复合配色与跟拍。8 小节及以内沿用 R4。",
    section_run="20261215-114912-audio8-r5",
    sections="f6e3a3bd840075e9aa412bcabdfc377adb8bdd7b713b4598a2e00b028e549fd5",
)
CALIBRATED = replace(
    SECTIONAL,
    id="audio8-r6",
    name="R6 · 乐段定数",
    description="试用版。按最难连续 4 小节校准定数，区分主歌和副歌候选，按有效时长控制全谱打数。8 小节及以内沿用 R4。",
    policy_run="20261215-160436-audio8-r6",
    policy="8186c5a08938a6271ffca7486f812d1927c2bc17438d0219e47d975539985372",
)
R7D = replace(
    CALIBRATED,
    id="audio8-r7-d",
    name="R7-D · 分轨乐句",
    date="2026-12-15",
    description="试用版。分离鼓、贝斯、人声和其他伴奏，结合音高、主副歌、全曲进度和重复乐句预测落点与配色。长谱沿用 R6 定数校准。分轨耗时较长。",
    run="20261215-212814-audio8-r7-d-full",
    directory="20261215-212814-audio8-r7-d-full",
    placement="84384f3527cbbe28bc9b00de3275dd9be7ddeea13f02077e42113f79de11d56a",
    color="65be7cb44eed485b2f6383f49b6826fc8252e6c7a533af3d1ec6f32526f685ec",
    frontend=FINGERPRINT,
)
RHYTHM_LM = replace(
    CALIBRATED,
    id="audio8-r8",
    name="R8 · 节奏文法",
    date="2026-12-17",
    description="试用版。用密度比校准、PMI 拍型转移和前向后向采样联合决定击打节奏型，结合 GRU 与连段 4-gram 配色，保留 R4～R6 跟拍、大饼与定数校准。",
    gru=EXPERIMENTAL.gru,
    rhythm_run="20261217-audio8-r8",
    rhythm="d091b5a5489da80bcc6ea0dd3d7e28a4137476a1f67638258044e574e2b1b6be",
)
JOINT_MASKED = AudioRelease(
    id="audio8-r9",
    name="R9 · 联合遮罩（测试）",
    date="2026-12-18",
    description="测试版。端到端 Conformer 遮罩联合模型（Audio8-M），同步生成落点、红蓝配色与大音符。仅支持通过参数指定（如 模型=R9 或生成页单次选择）用于对比测试。",
    run="20261217-192908-audio8m-small-mel",
    placement="",
    color="",
    directory="20261217-192908-audio8m-small-mel",
    adaptive=True,
    joint="ebcafce30cbac5784ac37a86b0a7a24aeb00e0c7ad8139e954ea9d0243819714",
    test_only=True,
)
PHRASE = replace(
    JOINT_MASKED,
    id="audio8-r10",
    name="R10 · 乐句呼应（测试）",
    date="2026-12-21",
    description="单次选用。R8 节奏文法与 Audio8-M 联合判断两小节、四小节呼应和句尾变奏，保护长串和三连配色。按八小节处理，自动使用 16 分直拍。",
    run="20261221-140835-audio8",
    phrase_recipe="620aab6f5a7b56804359684e27d5db2c6095d6f09eba1ed86ba0271215f801c8",
)
# The historical offline scorer uses only a mono spectrogram cache.
MEL_RELEASES = {
    r.id: r
    for r in (
        STABLE,
        EXPERIMENTAL,
        ADAPTIVE,
        ADAPTIVE_GRU,
        SECTIONAL,
        CALIBRATED,
        RHYTHM_LM,
        JOINT_MASKED,
        LEGACY,
    )
}
RELEASES = {**MEL_RELEASES, PHRASE.id: PHRASE, R7D.id: R7D}
AUDIO_RELEASE_ALIASES = {
    "r1": LEGACY,
    "audio8-r1": LEGACY,
    "r2": STABLE,
    "audio8-r2": STABLE,
    "r3": EXPERIMENTAL,
    "audio8-r3": EXPERIMENTAL,
    "r4": ADAPTIVE,
    "audio8-r4": ADAPTIVE,
    "r4-gru": ADAPTIVE_GRU,
    "r4gru": ADAPTIVE_GRU,
    "audio8-r4-gru": ADAPTIVE_GRU,
    "r5": SECTIONAL,
    "audio8-r5": SECTIONAL,
    "r6": CALIBRATED,
    "audio8-r6": CALIBRATED,
    "r7": R7D,
    "r7-d": R7D,
    "r7d": R7D,
    "audio8-r7-d": R7D,
    "r8": RHYTHM_LM,
    "audio8-r8": RHYTHM_LM,
    "r9": JOINT_MASKED,
    "audio8-r9": JOINT_MASKED,
    "audio8m": JOINT_MASKED,
    "r10": PHRASE,
    "audio8-r10": PHRASE,
}


def resolve_audio_release(value: object) -> AudioRelease | None:
    if not isinstance(value, str):
        return None
    key = value.strip().lower()
    return AUDIO_RELEASE_ALIASES.get(key)


def is_audio_release_token(token: str) -> bool:
    return resolve_audio_release(token) is not None


SCORES = MODEL_DIR / "audio8" / "scores.json"
TEST_SCORES = MODEL_DIR / "audio8" / "scores-test.json"
TIMING_SCORES = MODEL_DIR / "audio8" / "timing.json"
TEST_TIMING_SCORES = MODEL_DIR / "audio8" / "timing-test.json"


def timing_fingerprint():
    """Both clocks run before ONNX inference, independently of model weights."""
    digest = hashlib.sha256()
    for name in ("audio_analysis.py", "tempo.py"):
        digest.update(
            Path(__file__).with_name(name).read_bytes().replace(b"\r\n", b"\n")
        )
    return digest.hexdigest()


def timing_report(*, test=False):
    """Reject stale or incomplete timing results without hiding the chart scores."""
    try:
        path = TEST_TIMING_SCORES if test else TIMING_SCORES
        data = json.loads(path.read_bytes())
        groups = data["groups"]
        if (
            data["split"] != ("test" if test else "val")
            or data["algorithm_sha256"] != timing_fingerprint()
            or type(groups) is not int
            or not 0 < groups < 1_000_000
            or data["beats"] != 32
            or data["tolerance_ms"] != 50
        ):
            return None
        reference = groups * data["beats"]
        result = {key: data[key] for key in ("groups", "beats", "tolerance_ms")}
        for clock in ("fixed", "follow"):
            result[clock] = {}
            for variant in ("original", "ramp", "step"):
                counts = data[clock][variant]
                matches, predicted = counts["matched"], counts["predicted"]
                if (
                    type(matches) is not int
                    or type(predicted) is not int
                    or not 0 <= matches <= min(reference, predicted)
                    or predicted > 4 * reference
                ):
                    return None
                result[clock][variant] = 2 * matches / (reference + predicted)
        return result
    except (OSError, ValueError, KeyError, TypeError):
        return None


def section_report(*, test=False):
    """The eight-bar benchmark cannot demonstrate whole-song planning."""
    split = "test" if test else "val"
    path = MODEL_DIR / "audio8" / SECTIONAL.section_run / f"{split}.json"
    try:
        data = json.loads(path.read_bytes())
        if data["split"] != split or data["clock"] != "reference":
            return None
        result = {k: data[k] for k in ("groups", "charts", "bars")}
        if not all(type(n) is int and 0 < n < 1_000_000 for n in result.values()):
            return None
        result["versions"] = {}
        for release in (ADAPTIVE, SECTIONAL):
            entry = data["versions"][release.id]
            if entry["hashes"] != release.describe()["hashes"]:
                return None
            values = {
                "pressure": entry["pressure_correlation"],
                "relief": entry["relief"]["f1"],
                "placement": entry["placement"]["f1"],
                "empty": entry["interior_empty"]["f1"],
            }
            if any(
                type(v) not in (int, float) or not 0 <= v <= 1 for v in values.values()
            ):
                return None
            result["versions"][release.id] = values
        return result
    except (OSError, ValueError, KeyError, TypeError):
        return None


def calibration_report(*, test=False):
    """Only compare like-for-like target sweeps for the registered weights."""
    split = "test" if test else "val"
    path = MODEL_DIR / "audio8" / CALIBRATED.policy_run / f"{split}.json"
    try:
        data = json.loads(path.read_bytes())
        targets = [4.5, 5.5, 6.5, 7.5, 8, 8.5, 9, 9.5, 10, 10.5, 11.1]
        if (
            data["split"] != split
            or data["clock"] != "reference"
            or data["grid"] != 16
            or data["targets"] != targets
            or type(data["charts"]) is not int
            or not 0 < data["charts"] < 1_000_000
        ):
            return None
        total = len(targets) * data["charts"]
        scores = {}
        for release in (STABLE, SECTIONAL, CALIBRATED):
            entry = data["versions"][release.id]
            if entry["hashes"] != release.describe()["hashes"]:
                return None
            values = {}
            for key in ("peak", "clip_grade", "v2", "v3"):
                metric = entry[key]["manual"]
                value = metric["mae"]
                if (
                    metric["n"] != total
                    or type(value) not in (int, float)
                    or not 0 <= value < 20
                ):
                    return None
                values[key] = value
            placement = entry["placement_f1"]
            if type(placement) not in (int, float) or not 0 <= placement <= 1:
                return None
            scores[release.id] = {**values, "placement": placement}
        return {"charts": data["charts"], "total": total, "versions": scores}
    except (OSError, ValueError, KeyError, TypeError):
        return None


def score_report(*, test=False):
    """A missing scorecard must not disable switching or label a new graph with old scores."""
    try:
        path = TEST_SCORES if test else SCORES
        data = json.loads(path.read_text("utf-8"))
        if data["split"] != ("test" if test else "val"):
            return None
        scores = data.pop("versions")
        data["versions"] = {
            key: item["scores"]
            for key, item in scores.items()
            if key in RELEASES
            and item["hashes"] == RELEASES[key].describe()["hashes"]
            and isinstance(item["scores"], dict)
            and all(
                value is None or (type(value) in (int, float) and 0 <= value < 1e12)
                for value in item["scores"].values()
            )
        }
        data["timing"] = timing_report(test=test)
        data["sections"] = section_report(test=test)
        data["calibration"] = calibration_report(test=test)
        return data
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None
