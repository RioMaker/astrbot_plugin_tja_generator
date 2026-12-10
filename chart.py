import math
import stat
import unicodedata
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

BEATS_PER_MEASURE = 4
MAX_TEMPLATE_MEASURES = 256
AUDIO_REFERENCE_PREFIX = "files/audio_files/"
_LEGACY_SETTING = -1


class ChartConfigError(ValueError):
    """An invalid setting prevents the chart request from being used."""


def _header_text(value: object, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ChartConfigError(f"请填写{label}。")
    if "//" in value or any(
        unicodedata.category(char) in {"Cc", "Cs", "Zl", "Zp"} for char in value
    ):
        raise ChartConfigError(f"{label}应为单行文本，且不能包含 TJA 注释符 //。")
    return value.strip()


def _number(value: object, label: str) -> float:
    if type(value) not in (int, float):
        raise ChartConfigError(f"{label}需要填写数字。")
    try:
        number = float(value)
    except OverflowError as exc:
        raise ChartConfigError(f"{label}超出数值范围。") from exc
    if not math.isfinite(number):
        raise ChartConfigError(f"{label}需要填写有限数值。")
    return number


def _integer(value: object, label: str, minimum: int, maximum: int) -> int:
    if type(value) is not int or not minimum <= value <= maximum:
        raise ChartConfigError(f"{label}应为 {minimum} 到 {maximum} 的整数。")
    return value


def _configured_beats(chart: Mapping, parameters: Mapping | None = None) -> int:
    beats = chart.get("beats", _LEGACY_SETTING)
    if parameters is not None and "beats" in parameters:
        beats = parameters["beats"]
    elif beats == _LEGACY_SETTING:
        measures = _integer(
            chart.get("measures", 8), "小节数", 1, MAX_TEMPLATE_MEASURES
        )
        return measures * BEATS_PER_MEASURE
    return _integer(beats, "总拍数", 1, MAX_TEMPLATE_MEASURES * BEATS_PER_MEASURE)


def configured_difficulty_constant(
    chart: Mapping, model: Mapping, parameters: Mapping | None = None
) -> float:
    value = chart.get("difficulty_constant", _LEGACY_SETTING)
    if parameters is not None and "difficulty_constant" in parameters:
        value = parameters["difficulty_constant"]
    elif value == _LEGACY_SETTING:
        value = model.get("source_constant", 0.0)
    constant = _number(value, "难度系数")
    if constant != 0 and not 2.0 <= constant <= 11.1:
        raise ChartConfigError("难度系数应为 0（不指定）或 2.0～11.1。")
    return constant


def migrate_generation_settings(config: Mapping) -> bool:
    chart = config.get("chart")
    if not isinstance(chart, dict):
        return False

    updated = False
    if chart.get("beats", _LEGACY_SETTING) == _LEGACY_SETTING:
        try:
            chart["beats"] = _configured_beats(chart)
        except ChartConfigError:
            pass
        else:
            updated = True

    model = config.get("model", {})
    difficulty = chart.get("difficulty_constant", _LEGACY_SETTING)
    if difficulty == _LEGACY_SETTING and isinstance(model, Mapping):
        try:
            chart["difficulty_constant"] = configured_difficulty_constant(chart, model)
        except ChartConfigError:
            pass
        else:
            updated = True
    return updated


def audio_filename(name: str, extensions: list[str]) -> str:
    if (
        not name
        or any(char in name for char in "/\\:")
        or name != _header_text(name, "音频文件名")
    ):
        raise ChartConfigError("音频文件名无效，请重命名后重新上传。")
    if Path(name).suffix[1:].lower() not in extensions:
        raise ChartConfigError("音频格式应为 " + "、".join(extensions) + "。")
    return name


def audio_directory(data_dir: Path) -> Path:
    folder = data_dir.resolve() / "files" / "audio_files"
    if folder.resolve() != folder:
        raise ChartConfigError("参考音频目录应位于本插件的文件目录内。")
    return folder


def _uploaded_audio(
    references: object, data_dir: Path, extensions: list[str]
) -> tuple[str, Path]:
    if not isinstance(references, list) or len(references) != 1:
        raise ChartConfigError("音频模式需要一个参考音频，请上传或选择一个文件。")

    reference = references[0]
    if not isinstance(reference, str) or not reference.startswith(
        AUDIO_REFERENCE_PREFIX
    ):
        raise ChartConfigError("请从「参考音频」中选择已上传的文件。")
    name = audio_filename(reference.removeprefix(AUDIO_REFERENCE_PREFIX), extensions)

    try:
        folder = audio_directory(data_dir)
        path = (folder / name).resolve(strict=True)
        if path.parent != folder:
            raise ChartConfigError("参考音频必须位于本插件的音频上传目录。")
        info = path.stat()
    except (OSError, RuntimeError) as exc:
        raise ChartConfigError("无法读取参考音频，请重新上传或选择文件。") from exc
    if not stat.S_ISREG(info.st_mode) or info.st_size == 0:
        raise ChartConfigError("参考音频必须是非空文件，请重新上传。")
    return name, path


def available_audio(data_dir: Path, extensions: list[str]) -> list[dict[str, str]]:
    folder = audio_directory(data_dir)
    if not folder.exists():
        return []
    files = []
    for entry in sorted(folder.iterdir(), key=lambda item: item.name.casefold()):
        if entry.suffix[1:].lower() not in extensions:
            continue
        reference = f"{AUDIO_REFERENCE_PREFIX}{entry.name}"
        try:
            name, _ = _uploaded_audio([reference], data_dir, extensions)
        except ChartConfigError:
            continue
        files.append({"name": name, "reference": reference})
    return files


@dataclass(frozen=True)
class ChartRequest:
    mode: str
    requirements: str
    title: str
    course: str
    level: int
    bpm: float
    offset: float
    beats: int
    audio_name: str
    render_video: bool
    audio_path: Path | None = None

    @property
    def measures(self) -> int:
        return (self.beats + BEATS_PER_MEASURE - 1) // BEATS_PER_MEASURE

    @property
    def last_measure_beats(self) -> int:
        return self.beats % BEATS_PER_MEASURE or BEATS_PER_MEASURE

    @classmethod
    def from_config(
        cls,
        config: Mapping,
        data_dir: Path,
        audio_extensions: list[str],
        *,
        parameters: Mapping | None = None,
    ) -> "ChartRequest":
        mode = config.get("input_mode")
        if mode not in ("parameters", "audio"):
            raise ChartConfigError("请选择一种制谱方式。")
        chart = config.get("chart")
        if not isinstance(chart, Mapping):
            raise ChartConfigError("缺少「生成参数」，请重新保存配置。")
        title = _header_text(chart.get("title"), "曲名")
        course = chart.get("course")
        if course not in ("Easy", "Normal", "Hard", "Oni", "Edit"):
            raise ChartConfigError("请从难度列表中选择一个谱面难度。")
        parameters = parameters or {}
        bpm = _number(parameters.get("bpm", chart.get("bpm")), "BPM")
        if bpm <= 0:
            raise ChartConfigError("BPM 必须大于 0。")
        requirements = config.get("requirements")
        if not isinstance(requirements, str):
            raise ChartConfigError("制谱要求应为文本。")
        render_video = config.get("render_video", False)
        if not isinstance(render_video, bool):
            raise ChartConfigError("请重新设置视频开关。")
        audio_name, audio_path = "", None
        if mode == "audio":
            audio_name, audio_path = _uploaded_audio(
                config.get("audio_files"), data_dir, audio_extensions
            )
        return cls(
            mode=mode,
            requirements=requirements.strip(),
            title=title,
            course=course,
            level=_integer(chart.get("level"), "星级", 1, 10),
            bpm=bpm,
            offset=_number(chart.get("offset"), "音频偏移"),
            beats=_configured_beats(chart, parameters),
            audio_name=audio_name,
            render_video=render_video,
            audio_path=audio_path,
        )

    def blank_tja(self) -> str:
        return self.render_tja(["0"] * self.measures)

    def render_tja(self, bars: list[str]) -> str:
        headers = [
            f"TITLE:{self.title}",
            f"BPM:{self.bpm}",
            f"WAVE:{self.audio_name}",
            f"OFFSET:{self.offset}",
            "",
            f"COURSE:{self.course}",
            f"LEVEL:{self.level}",
            "",
        ]
        measures = [f"{bar}," for bar in bars]
        last_beats = self.last_measure_beats
        if last_beats != BEATS_PER_MEASURE:
            measures.insert(-1, f"#MEASURE {last_beats}/{BEATS_PER_MEASURE}")
        return "\n".join([*headers, "#START", *measures, "#END", ""])
