"""Parse an existing TJA for playback only, without model inference or history."""

from __future__ import annotations

import json
import math
import os
import re
import subprocess
import sys
from bisect import bisect_right
from dataclasses import dataclass, field
from pathlib import Path

from .chart import MAX_SONG_SECONDS, ChartConfigError, ChartRequest
from .chat_audio import ChatChart, detect_audio_magic
from .tja_bundle import MAX_CHART, MUSIC, PackError, decode_chart

_COURSES = ("Easy", "Normal", "Hard", "Oni", "Edit")
_ALIASES = {
    **{name.lower(): name for name in _COURSES},
    **{str(i): name for i, name in enumerate(_COURSES)},
    "简单": "Easy",
    "普通": "Normal",
    "困难": "Hard",
    "鬼": "Oni",
    "里": "Edit",
    "裏": "Edit",
    "ura": "Edit",
}
_PREFERENCE = ("Oni", "Edit", "Hard", "Normal", "Easy")


def _options(args: str) -> tuple[int, str | None]:
    number, course = None, None
    for token in args.lower().split():
        if number is None and re.fullmatch(r"[#＃][1-9]\d{0,2}", token):
            number = int(token[1:])
        elif course is None and token in _ALIASES:
            course = _ALIASES[token]
        else:
            raise ChartConfigError(
                "引用谱包发 /tja 即可。可用 /tja 里 选难度，/tja #2 选包内第二份谱。"
            )
    return number or 1, course


def _unpack(path: Path, number: int) -> dict:
    # A separate interpreter bounds CPU, memory and native decoder failures.
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)}
    script = Path(__file__).with_name("tja_bundle.py")
    try:
        result = subprocess.run(
            [sys.executable, "-B", str(script), str(path), str(number)],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=25,
            check=True,
            env=env,
        )
        info = json.loads(result.stdout)
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        raise ChartConfigError("解压谱包失败或超时，请改发只含一首歌的 ZIP。") from exc
    if "error" in info:
        raise ChartConfigError(info["error"])
    return info


def _number(value: str, name: str, minimum: float, maximum: float) -> float:
    try:
        result = float(value)
    except ValueError as exc:
        raise ChartConfigError(f"谱面中的 {name} 不是有效数值。") from exc
    if not minimum <= result <= maximum:
        raise ChartConfigError(
            f"谱面中的 {name} 需在 {minimum:g} 到 {maximum:g} 之间。"
        )
    return result


def _course(text: str, requested: str | None):
    headers = {}
    sections = {}
    body = None
    for number, source in enumerate(text.splitlines(), 1):
        if number > 100000 or len(source) > 65536:
            raise ChartConfigError("TJA 行数过多或单行过长，请分段导入。")
        line = source.split("//", 1)[0].strip()
        if not line:
            continue
        command = line.split(maxsplit=1)[0].upper()
        if command == "#START":
            if body is not None:
                raise ChartConfigError("上一个谱面缺少 #END。")
            body = []
            player = line.upper().endswith("P2")
        elif command == "#END" and body is not None:
            course = _ALIASES.get(headers.get("COURSE", "oni").lower())
            if course and not player:
                sections.setdefault(course, (dict(headers), body))
            body = None
        elif body is not None:
            body.append(line)
        elif ":" in line:
            key, value = line.split(":", 1)
            key = key.strip().upper()
            if key == "COURSE":
                headers.pop("BALLOON", None)
            if key in {
                "COURSE",
                "BALLOON",
                "BPM",
                "OFFSET",
                "LEVEL",
                "TITLE",
                "TITLEJA",
            }:
                headers[key] = value.strip()
    if body is not None:
        raise ChartConfigError("TJA 缺少 #END。")
    if not sections:
        raise ChartConfigError("找不到有效的 TJA 谱面，请检查 COURSE、#START 和 #END。")
    if requested and requested not in sections:
        raise ChartConfigError("这份 TJA 可用的难度有 " + "、".join(sections) + "。")
    chosen = requested or next(c for c in _PREFERENCE if c in sections)
    return chosen, *sections[chosen]


def _branch(lines):
    """An autoplay preview follows the master route when a chart branches."""
    branch = None
    route = ""
    for line in lines:
        key = line.split(maxsplit=1)[0].upper()
        if key == "#BRANCHSTART":
            if branch is not None:
                raise ChartConfigError("暂不支持嵌套分歧谱面。")
            branch = {}
            route = ""
        elif branch is None:
            yield line
        elif key in ("#N", "#E", "#M"):
            route = key
            branch[route] = []
        elif key == "#BRANCHEND":
            yield from branch.get("#M", branch.get("#E", branch.get("#N", [])))
            branch = None
        elif route:
            branch[route].append(line)
    if branch is not None:
        raise ChartConfigError("分歧谱面缺少 #BRANCHEND。")


def _measures(lines):
    # Directives can split a written measure. Its comma determines the grid.
    digits, commands = [], {}
    for line in _branch(lines):
        if line.startswith("#"):
            parts = line.split(maxsplit=1)
            commands.setdefault(len(digits), []).append(
                (parts[0].upper(), parts[1] if len(parts) > 1 else "")
            )
            continue
        if ":" in line:
            continue
        for symbol in line.upper():
            if symbol == ",":
                yield "".join(digits) or "0", commands
                digits, commands = [], {}
            elif symbol in "0123456789AB":
                digits.append({"A": "3", "B": "4"}.get(symbol, symbol))
            elif not symbol.isspace():
                raise ChartConfigError("谱面含暂不支持的音符，请检查 TJA 内容。")
    if digits:
        raise ChartConfigError("TJA 最后一小节缺少逗号。")


@dataclass(frozen=True)
class Roll:
    start: float
    end: float
    speed: float
    kind: str
    strikes: int


class Timeline:
    """Piecewise tempo map in 4/4 units, including fractional changes inside bars."""

    def __init__(self, bpm: float):
        self.positions = [0.0]
        self.times = [0.0]
        self.rates = [bpm]
        self.lines = []
        self.notes = []
        self.scrolls = []
        self.rolls = []
        self.bars = []
        self.end = 0.0
        self.measure = 1.0
        self.speed = 1.0
        self.show_line = True

    def seconds(self, pos: float) -> float:
        i = max(0, bisect_right(self.positions, pos) - 1)
        return self.times[i] + (pos - self.positions[i]) * 240 / self.rates[i]

    def _command(self, key: str, arg: str, slot: int):
        if key == "#MEASURE":
            parts = arg.split("/")
            if len(parts) != 2 or slot:
                raise ChartConfigError("#MEASURE 应在小节开头使用，例如 #MEASURE 3/4。")
            self.measure = _number(parts[0], key, 1, 1024) / _number(
                parts[1], key, 1, 1024
            )
        elif key == "#BPMCHANGE":
            self.times.append(self.seconds(self.end))
            self.positions.append(self.end)
            self.rates.append(_number(arg, key, 1, 2000))
        elif key == "#DELAY":
            self.end += _number(arg, key, 0, MAX_SONG_SECONDS) * self.rates[-1] / 240
        elif key == "#SCROLL":
            self.speed = _number(arg, key, 0.01, 100)
        elif key in ("#BARLINEOFF", "#BARLINEON"):
            self.show_line = key == "#BARLINEON"

    def parse(self, lines, balloons):
        roll = None
        for digits, commands in _measures(lines):
            if len(self.bars) >= 4096 or len(digits) > 16384:
                raise ChartConfigError("谱面小节过多或单小节过长。")
            self.bars.append(digits)
            for slot, note in enumerate(digits):
                for key, arg in commands.get(slot, ()):
                    self._command(key, arg, slot)
                if slot == 0 and self.show_line:
                    self.lines.append(self.end)
                if note in "1234":
                    self.notes.append((self.end, note))
                    self.scrolls.append(self.speed)
                elif note in "5679":
                    count = next(balloons, 0) if note in "79" else 0
                    roll = (
                        self.seconds(self.end),
                        self.rates[-1] * self.speed / 240,
                        note,
                        count,
                    )
                elif note == "8" and roll:
                    start, speed, kind, count = roll
                    end = self.seconds(self.end)
                    strikes = max(1, math.ceil((end - start) * 12))
                    if count:
                        strikes = min(count, math.ceil((end - start) * 30))
                    self.rolls.append(Roll(start, end, speed, kind, strikes))
                    roll = None
                self.end += self.measure / len(digits)
            for key, arg in commands.get(len(digits), ()):
                self._command(key, arg, len(digits))
            if self.seconds(self.end) > MAX_SONG_SECONDS:
                raise ChartConfigError("谱面时长超过 10 分钟，请截短后重试。")
            if len(self.notes) > 20000 or len(self.rolls) > 2000:
                raise ChartConfigError("谱面音符过多，请分段导入。")
        if roll:
            raise ChartConfigError("谱面中的连打或气球缺少结束音符 8。")
        if not self.bars:
            raise ChartConfigError("所选难度没有小节。")
        if self.show_line:
            self.lines.append(self.end)


@dataclass(frozen=True, kw_only=True)
class ImportedChart(ChartRequest):
    timeline: Timeline = field(repr=False)

    @property
    def duration(self):
        return self.seconds_at(self.timeline.end)

    @property
    def bar_lines(self):
        return self.timeline.lines

    @property
    def measures(self):
        return len(self.timeline.bars)

    def bpm_at(self, position):
        i = max(0, bisect_right(self.timeline.positions, position) - 1)
        return self.timeline.rates[i]

    def seconds_at(self, position):
        return self.timeline.seconds(position)

    def position_at(self, seconds):
        t = self.timeline
        i = max(0, bisect_right(t.times, seconds) - 1)
        return t.positions[i] + (seconds - t.times[i]) * t.rates[i] / 240


def load_chart(
    source: ChatChart, args: str, base: ChartRequest
) -> tuple[ImportedChart, str]:
    number, requested = _options(args)
    path, audio = source.path, source.audio
    count = 1
    title = path.stem
    if audio is None:
        info = _unpack(path, number)
        path = path.parent / "selected.tja"
        ext = Path(info["audio"]).suffix.lower()
        if ext not in MUSIC:
            raise ChartConfigError("请选择 OGG 或 MP3 配乐。")
        audio = path.parent / ("music" + ext)
        title, count = Path(info["chart"]).stem, info["count"]
    elif number != 1:
        raise ChartConfigError("本次只收到一份 TJA 谱面。")
    with audio.open("rb") as stream:
        if detect_audio_magic(stream.read(64)) != audio.suffix[1:]:
            raise ChartConfigError("配乐与文件后缀不符，请使用有效的 OGG/MP3 音频。")
    try:
        with path.open("rb") as stream:
            text = decode_chart(stream.read(MAX_CHART + 1))
    except PackError as exc:
        raise ChartConfigError(str(exc)) from exc
    course, headers, lines = _course(text, requested)
    bpm = _number(headers.get("BPM", "120"), "BPM", 1, 2000)
    offset = _number(headers.get("OFFSET", "0"), "OFFSET", -600, 600)
    level = int(_number(headers.get("LEVEL", "0"), "LEVEL", 0, 99))
    timeline = Timeline(bpm)
    balloons = (
        int(x)
        for x in headers.get("BALLOON", "").split(",")
        if re.fullmatch(r"[0-9]{1,5}", x.strip())
    )
    timeline.parse(lines, balloons)
    title = (headers.get("TITLE") or headers.get("TITLEJA") or title)[:128]
    chart = ImportedChart(
        mode="audio",
        requirements="",
        title=title,
        course=course,
        level=level,
        bpm=bpm,
        offset=offset,
        beats=math.ceil(timeline.end * 4),
        audio_name=audio.name,
        audio_path=audio,
        render_video=True,
        show_title=True,
        video_fps=base.video_fps,
        don_sound_path=base.don_sound_path,
        ka_sound_path=base.ka_sound_path,
        timeline=timeline,
        hit_scrolls=tuple(timeline.scrolls),
    )
    note = f"正在渲染原谱《{title[:48]}》{course}★{level}，本次不存档。"
    if count > 1:
        note += f"包内共 {count} 份谱面，按路径排序使用第 {number} 份。可引用原包发 /tja #编号 切换。"
    return chart, note
