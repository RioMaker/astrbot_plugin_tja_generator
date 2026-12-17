import math
import stat
import unicodedata
from bisect import bisect_right
from collections.abc import Mapping
from dataclasses import dataclass
from functools import cached_property
from itertools import accumulate
from pathlib import Path

BEATS_PER_MEASURE = 4
MAX_TEMPLATE_MEASURES = 256
MAX_SONG_SECONDS = 600
MAX_SONG_BEATS = MAX_SONG_SECONDS * 4  # 240 BPM
AUDIO_FILES_FIELD = "audio_files"
DON_SOUND_FIELD = "don_sound"
KA_SOUND_FIELD = "ka_sound"
AUDIO_REFERENCE_PREFIX = f"files/{AUDIO_FILES_FIELD}/"
DEFAULT_SOUND_EXTENSIONS = ("wav", "ogg", "mp3", "flac", "m4a")
SUPPORTED_VIDEO_FPS = (60, 90, 120)
DEFAULT_VIDEO_FPS = 60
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


def audio_difficulty_constant(constant: float | None, level: object) -> float:
    """Audio8 always needs a numeric condition, including for a zero setting."""
    return constant or float(max(2, _integer(level, "星级", 1, 10)))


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


def file_reference_prefix(field: str) -> str:
    return f"files/{field}/"


def file_directory(data_dir: Path, field: str) -> Path:
    if not field or any(char in field for char in "/\\:") or field in (".", ".."):
        raise ChartConfigError("文件目录字段无效。")
    folder = data_dir.resolve() / "files" / field
    if folder.resolve() != folder:
        raise ChartConfigError("上传目录应位于本插件的文件目录内。")
    return folder


def audio_directory(data_dir: Path) -> Path:
    folder = data_dir.resolve() / "files" / AUDIO_FILES_FIELD
    if folder.resolve() != folder:
        raise ChartConfigError("参考音频目录应位于本插件的文件目录内。")
    return folder


def _resolve_uploaded_file(
    reference: object,
    data_dir: Path,
    field: str,
    extensions: list[str] | tuple[str, ...],
    label: str,
) -> tuple[str, Path]:
    prefix = file_reference_prefix(field)
    if not isinstance(reference, str) or not reference.startswith(prefix):
        raise ChartConfigError(f"请从「{label}」中选择已上传的文件。")
    name = audio_filename(reference.removeprefix(prefix), list(extensions))

    try:
        folder = file_directory(data_dir, field)
        path = (folder / name).resolve(strict=True)
        if path.parent != folder:
            raise ChartConfigError(f"{label}必须位于本插件的上传目录。")
        info = path.stat()
    except (OSError, RuntimeError) as exc:
        raise ChartConfigError(f"无法读取{label}，请重新上传或选择文件。") from exc
    if not stat.S_ISREG(info.st_mode) or info.st_size == 0:
        raise ChartConfigError(f"{label}必须是非空文件，请重新上传。")
    return name, path


def _uploaded_audio(
    references: object, data_dir: Path, extensions: list[str]
) -> tuple[str, Path]:
    if not isinstance(references, list) or len(references) != 1:
        raise ChartConfigError("音频模式需要一个参考音频，请上传或选择一个文件。")
    return _resolve_uploaded_file(
        references[0], data_dir, AUDIO_FILES_FIELD, extensions, "参考音频"
    )


def resolve_optional_sound(
    references: object,
    data_dir: Path,
    field: str,
    extensions: list[str] | tuple[str, ...],
    label: str,
) -> Path | None:
    if references is None or references == []:
        return None
    if not isinstance(references, list) or len(references) > 1:
        raise ChartConfigError(f"{label}最多选择一个文件，留空则使用默认音效。")
    allowed = list(extensions) if extensions else list(DEFAULT_SOUND_EXTENSIONS)
    _, path = _resolve_uploaded_file(references[0], data_dir, field, allowed, label)
    return path


def available_files(
    data_dir: Path, field: str, extensions: list[str] | tuple[str, ...]
) -> list[dict[str, str]]:
    folder = file_directory(data_dir, field)
    if not folder.exists():
        return []
    prefix = file_reference_prefix(field)
    files = []
    for entry in sorted(folder.iterdir(), key=lambda item: item.name.casefold()):
        if entry.suffix[1:].lower() not in extensions:
            continue
        reference = f"{prefix}{entry.name}"
        try:
            name, _ = _resolve_uploaded_file(
                reference, data_dir, field, extensions, field
            )
        except ChartConfigError:
            continue
        files.append({"name": name, "reference": reference})
    return files


def available_audio(data_dir: Path, extensions: list[str]) -> list[dict[str, str]]:
    return available_files(data_dir, AUDIO_FILES_FIELD, extensions)


def _configured_video_fps(config: Mapping) -> int:
    raw = config.get("video_fps", DEFAULT_VIDEO_FPS)
    if isinstance(raw, bool):
        raise ChartConfigError("视频帧率请从 60、90、120 FPS 中选择。")
    if isinstance(raw, str):
        raw = raw.strip()
        if not raw.isdigit():
            raise ChartConfigError("视频帧率请从 60、90、120 FPS 中选择。")
        value = int(raw)
    elif isinstance(raw, int):
        value = raw
    else:
        raise ChartConfigError("视频帧率请从 60、90、120 FPS 中选择。")
    if value not in SUPPORTED_VIDEO_FPS:
        raise ChartConfigError("视频帧率请从 60、90、120 FPS 中选择。")
    return value


def notes_in_bars(
    bars: list[str], last_measure_beats: int, meter_units: tuple[int, ...] = ()
) -> list[tuple[float, str]]:
    """Hit positions on the four-beat clock, independent of written meter."""
    notes = []
    start = 0.0
    for bar_index, bar in enumerate(bars):
        beats = last_measure_beats if bar_index == len(bars) - 1 else BEATS_PER_MEASURE
        bar_fraction = (
            meter_units[bar_index] / 16 if meter_units else beats / BEATS_PER_MEASURE
        )
        notes.extend(
            (start + bar_fraction * slot / len(bar), note)
            for slot, note in enumerate(bar)
            if note != "0"
        )
        start += bar_fraction
    return notes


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
    don_sound_path: Path | None = None
    ka_sound_path: Path | None = None
    show_title: bool = False
    difficulty_constant: float | None = None
    pressure: str = "mid"
    bar_pressures: tuple[str, ...] | None = None
    bar_bpms: tuple[float, ...] | None = None
    video_fps: int = DEFAULT_VIDEO_FPS
    model_run: str = ""
    model_version: str = ""
    hit_scrolls: tuple[float, ...] = ()
    song_start: int = 0
    song_duration: float | None = None
    # Only populated when a confirmed tempo change falls inside a measure.
    beat_bpms: tuple[float, ...] | None = None
    # Written measure lengths in sixteenth notes. Tempo data stays on the
    # original audio clock even when a barline falls between two beats.
    meter_units: tuple[int, ...] = ()
    reference_gain: float = 1.0

    @property
    def measures(self) -> int:
        return len(self.meter_units) or self.clock_measures

    @property
    def clock_measures(self) -> int:
        return (self.beats + BEATS_PER_MEASURE - 1) // BEATS_PER_MEASURE

    @cached_property
    def bar_lines(self) -> tuple[float, ...]:
        if self.meter_units:
            if min(self.meter_units) < 1 or sum(self.meter_units) != self.beats * 4:
                raise ChartConfigError("变拍小节长度与总拍数不符。")
            return tuple(i / 16 for i in accumulate(self.meter_units, initial=0))
        return (*range(self.measures), self.beats / BEATS_PER_MEASURE)

    @property
    def last_measure_beats(self) -> int:
        return self.beats % BEATS_PER_MEASURE or BEATS_PER_MEASURE

    @cached_property
    def _tempo_starts(self) -> tuple[float, ...]:
        """Seconds at each tempo interval, padding the last bar for inference."""
        if self.beat_bpms:
            if len(self.beat_bpms) != self.beats:
                raise ChartConfigError("逐拍速度与总拍数不一致。")
            starts = [0.0]
            for i in range(self.clock_measures * BEATS_PER_MEASURE):
                bpm = self.beat_bpms[min(i, self.beats - 1)]
                if not math.isfinite(bpm) or bpm <= 0:
                    raise ChartConfigError("节拍速度应为正数。")
                starts.append(starts[-1] + 60 / bpm)
            return tuple(starts)
        if not self.bar_bpms:
            return tuple(i * (240 / self.bpm) for i in range(self.clock_measures + 1))
        starts = [0.0]
        for i in range(self.clock_measures):
            bpm = self.bar_bpms[min(i, len(self.bar_bpms) - 1)]
            if not math.isfinite(bpm) or bpm <= 0:
                raise ChartConfigError("小节速度应为正数。")
            starts.append(starts[-1] + 240 / bpm)
        return tuple(starts)

    @cached_property
    def bar_starts(self) -> tuple[float, ...]:
        if self.beat_bpms:
            return self._tempo_starts[::BEATS_PER_MEASURE]
        return self._tempo_starts

    def bpm_at(self, position: float) -> float:
        rates = self.beat_bpms or self.bar_bpms or (self.bpm,)
        index = math.floor(position * BEATS_PER_MEASURE if self.beat_bpms else position)
        return rates[min(max(0, index), len(rates) - 1)]

    def seconds_at(self, position: float) -> float:
        """Fractional 4/4 bar to seconds, extrapolating for model padding."""
        starts = self._tempo_starts
        if self.beat_bpms:
            position *= BEATS_PER_MEASURE
        i = min(max(0, math.floor(position)), len(starts) - 2)
        return starts[i] + (position - i) * (starts[i + 1] - starts[i])

    def position_at(self, seconds: float) -> float:
        starts = self._tempo_starts
        i = min(max(0, bisect_right(starts, seconds) - 1), len(starts) - 2)
        position = i + (seconds - starts[i]) / (starts[i + 1] - starts[i])
        return position / BEATS_PER_MEASURE if self.beat_bpms else position

    @property
    def duration(self) -> float:
        return self.seconds_at(self.beats / BEATS_PER_MEASURE)

    @classmethod
    def from_config(
        cls,
        config: Mapping,
        data_dir: Path,
        audio_extensions: list[str],
        *,
        parameters: Mapping | None = None,
        song_duration: float | None = None,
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
        video_fps = _configured_video_fps(config)
        audio_name, audio_path = "", None
        if mode == "audio":
            audio_name, audio_path = _uploaded_audio(
                config.get(AUDIO_FILES_FIELD), data_dir, audio_extensions
            )
        sound_extensions = audio_extensions or list(DEFAULT_SOUND_EXTENSIONS)
        don_sound_path = resolve_optional_sound(
            config.get(DON_SOUND_FIELD),
            data_dir,
            DON_SOUND_FIELD,
            sound_extensions,
            "自定义咚音效",
        )
        ka_sound_path = resolve_optional_sound(
            config.get(KA_SOUND_FIELD),
            data_dir,
            KA_SOUND_FIELD,
            sound_extensions,
            "自定义咔音效",
        )
        model = config.get("model")
        model_map = model if isinstance(model, Mapping) else {}
        raw_pressure = model_map.get("pressure", "mid")
        pressure = raw_pressure if raw_pressure in ("low", "mid", "high") else "mid"
        try:
            const_val = configured_difficulty_constant(chart, model_map, parameters)
        except ChartConfigError:
            const_val = 0.0
        return cls(
            mode=mode,
            requirements=requirements.strip(),
            title=title,
            course=course,
            level=_integer(chart.get("level"), "星级", 1, 10),
            bpm=bpm,
            offset=_number(chart.get("offset"), "音频偏移"),
            beats=(
                _configured_beats(chart, parameters)
                if song_duration is None
                else _integer(chart.get("beats"), "总拍数", 1, MAX_SONG_BEATS)
            ),
            song_duration=song_duration,
            audio_name=audio_name,
            render_video=render_video,
            audio_path=audio_path,
            don_sound_path=don_sound_path,
            ka_sound_path=ka_sound_path,
            show_title=False,
            difficulty_constant=const_val or None,
            pressure=pressure,
            video_fps=video_fps,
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
        measures = []
        hit = 0
        last_beats = self.last_measure_beats
        tempo = self.bpm
        for i, bar in enumerate(bars):
            rate = self.bpm_at(self.bar_lines[i])
            if rate != tempo:
                tempo = rate
                measures.append(f"#BPMCHANGE {tempo}")
            beats = last_beats if i == len(bars) - 1 else BEATS_PER_MEASURE
            if self.meter_units:
                units = self.meter_units[i]
                if not i or units != self.meter_units[i - 1]:
                    measures.append(f"#MEASURE {units}/16")
            elif beats != BEATS_PER_MEASURE:
                measures.append(f"#MEASURE {last_beats}/{BEATS_PER_MEASURE}")
            changes = {}
            if self.meter_units and (self.beat_bpms or self.bar_bpms):
                # Split at exact beat boundaries, including changes halfway
                # through an odd measure, without quantizing existing notes.
                origin = int(self.bar_lines[i] * 16)
                cuts = {
                    j - origin: self.bpm_at(j / 16)
                    for j in range((origin // 4 + 1) * 4, origin + units, 4)
                    if self.bpm_at(j / 16) != self.bpm_at((j - 1) / 16)
                }
                if cuts:
                    stride = units // math.gcd(len(bar), units)
                    bar = "".join(d + "0" * (stride - 1) for d in bar)
                    changes = {j * len(bar) // units: v for j, v in cuts.items()}
            elif self.beat_bpms:
                start = i * BEATS_PER_MEASURE
                rates = self.beat_bpms[start : start + beats]
                if any(b != rate for b in rates):
                    # Compacted / silent measures can omit beat boundaries. Insert
                    # only rests, preserving each hit's original fractional position.
                    stride = beats // math.gcd(len(bar), beats)
                    bar = "".join(digit + "0" * (stride - 1) for digit in bar)
                    changes = {
                        j * len(bar) // beats: rates[j]
                        for j in range(1, beats)
                        if rates[j] != rates[j - 1]
                    }
            if not (self.hit_scrolls or changes):
                measures.append(f"{bar},")
                continue
            # A newline does not end a measure. Restore normal scrolling
            # immediately after the boosted digit, including at bar boundaries.
            start = 0
            for j, digit in enumerate(bar):
                if j in changes:
                    if start < j:
                        measures.append(bar[start:j])
                    tempo = changes[j]
                    measures.append(f"#BPMCHANGE {tempo}")
                    start = j
                if digit == "0" or not self.hit_scrolls:
                    continue
                speed = self.hit_scrolls[hit]
                hit += 1
                if speed == 1:
                    continue
                if start < j:
                    measures.append(bar[start:j])
                measures.append(f"#SCROLL {speed:g}")
                measures.append(digit + ("," if j == len(bar) - 1 else ""))
                measures.append("#SCROLL 1")
                start = j + 1
            if start < len(bar):
                measures.append(f"{bar[start:]},")
        return "\n".join([*headers, "#START", *measures, "#END", ""])
