from __future__ import annotations

import asyncio
import base64
import binascii
import contextlib
import math
import re
import shutil
import stat
import subprocess
import unicodedata
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from shutil import which
from typing import Any
from urllib.parse import urljoin, urlsplit
from urllib.request import url2pathname

from .audio_analysis import MAX_MODEL_BPM, MIN_MODEL_BPM
from .chart import ChartConfigError
from .specialists import SPECIALISTS, Mayoi, specialist_for
from .tja_bundle import ARCHIVES, MUSIC

MAX_CHAT_AUDIO_BYTES = 50 * 1024 * 1024
_DOWNLOAD_CHUNK = 64 * 1024
_ACTION_TIMEOUT = 15.0
_DOWNLOAD_TIMEOUT = 20.0

AUDIO_FILE_EXTENSIONS = frozenset(
    {"wav", "ogg", "mp3", "flac", "m4a", "aac", "amr", "silk", "opus", "wma", "webm"}
)
KNOWN_NON_AUDIO_EXTENSIONS = frozenset(
    {
        "txt",
        "md",
        "json",
        "yaml",
        "yml",
        "xml",
        "csv",
        "pdf",
        "doc",
        "docx",
        "xls",
        "xlsx",
        "ppt",
        "pptx",
        "zip",
        "rar",
        "7z",
        "tar",
        "gz",
        "png",
        "jpg",
        "jpeg",
        "gif",
        "webp",
        "bmp",
        "svg",
        "exe",
        "apk",
        "dmg",
        "py",
        "js",
        "ts",
        "tja",
    }
)

_ONI_KEYWORDS = frozenset({"鬼", "鬼谱", "鬼譜", "oni"})
_EDIT_KEYWORDS = frozenset({"里", "裏", "里鬼", "裏鬼", "里谱", "裏譜", "edit", "ura"})
_BPM_TOKEN = re.compile(
    r"^(?:bpm\s*[:=：]?\s*(\d+(?:\.\d+)?)|(\d+(?:\.\d+)?)\s*bpm)$", re.IGNORECASE
)
_RATING_TOKEN = re.compile(
    r"^(?:(?:[★☆*]|lv\.?|level|星级?|定数)\s*[:=：]?\s*(\d+(?:\.\d+)?)|(\d+(?:\.\d+)?)\s*(?:星|★|☆|定数))$",
    re.IGNORECASE,
)
_TITLE_ASSIGN = re.compile(
    r'(?:^|[\s\u3000])(?:title|tittle|标题)\s*[=:：]\s*(?:"([^"]+)"|\'([^\']+)\'|“([^”]+)”|([^\s\u3000]+))',
    re.IGNORECASE,
)
# Retain source positions so a multi-word title (including parentheses) can
# be sliced verbatim while a note grid like 【16， 24】 stays a single token.
_COMMAND_TOKEN = re.compile(
    r"(【[^】]*】|\[[^\]]*\]|（[^）]*）|\([^)]*\))|[^\s【\[（(]+|[【\[（(]"
)
_NUMBER_TOKEN = re.compile(r"^\d+(?:\.\d+)?$")
_HASH_LIKE_STEM = re.compile(r"^[0-9a-f_-]{16,}$", re.IGNORECASE)
_SUPPORTED_NOTE_DIVISIONS = frozenset({4, 8, 12, 16, 24, 32, 48})
_SONG_QUOTES = {'"': '"', "'": "'", "“": "”", "‘": "’"}
_SONG_AUDIO_CONFLICT = "歌名和引用音频只能选一种。请取消引用，或去掉歌名。"
_SONG_PREFIX = re.compile(r"^歌名[=＝:：]\s*")
_SPECIALIST_NAMES = frozenset(model.name for model in SPECIALISTS if model is not Mayoi)
_AUDIO_STYLES = {
    "偏体力": "stamina",
    "体力": "stamina",
    "均衡": "balanced",
    "偏复合": "complex",
    "复合": "complex",
}
_OPTION_NAME = re.compile(
    r"(?:模型|model|大饼|温度|temp|temperature|bpm|星级?|定数|lv\.?|level|标题|title|tittle)[=＝:：]",
    re.IGNORECASE,
)

SONG_HELP = (
    "· 引用含 TJA 和 OGG/MP3 的 ZIP、7z、RAR 或 TAR 谱包发 /tja，按原谱生成视频，不存档。\n"
    "按歌名制谱\n"
    "· /tja 千本桜 默认整首，冷却中提示剩余时间并自动选段。\n"
    "· /tja 千本桜 黒うさP 片段 9.5 里 可直接试看片段。\n"
    "歌名可含空格，参数放最后。/tja 180 生成练习谱，/tja 歌名=180 搜歌。"
)

MODEL_HELP = (
    "特化模型（仅本次生效）\n"
    "· 超车只改变音符滚动速度，保留原节奏和鼓色。\n"
    "  引用音频 /tja 10 超车，练习谱 /tja 180 9.5 模型=超车。\n"
    "· 滚奏会加入 32 分短连。可省略音符限制，填写时须含 32，如【16，32】。\n"
    "  引用音频 /tja 10 滚奏，练习谱 /tja 180 9.5 模型=滚奏。\n"
    "· /tja 10 模型=里魔宵月 生成变拍练习谱（默认 105 BPM）。\n"
    "  引用音频可自动判拍。须写模型参数，不能限定细分。\n"
    "· /tjalist 查看本会话的历史谱面，/tjar #1 或 /tjar 曲名 重播。\n"
    "  缺少配乐时可重新引用音频发送 /tjar #1。\n"
    "· /tjatja 1 或 /tjatja 曲名 取谱，默认 -tja。用 /tjatja #1 -txt 可改为 .txt。"
)

USAGE_TEXT = (
    f"{SONG_HELP}\n"
    "· 引用语音/音频：/tja [定数/星级] [滚奏|超车] [【16，24】] [鬼|里] [title=标题]（自动识别 BPM）\n"
    "  Audio8 R2～R7-D 可加 偏体力、均衡 或 偏复合，以及 温度=0.75\n"
    "  R4～R7-D 省略 BPM 时自动跟拍，可加 大饼=关闭、克制、自然 或 强调\n"
    "  超过 8 小节时，R5、R6 和 R7-D 按乐段安排快打和留白，后两版还会校准定数\n"
    "  例：/tja 8.0 【16，24】、/tja 9.5 里 偏复合 温度=0.75\n"
    "· 练习谱：/tja <BPM> [定数/星级] [【16，24】] [鬼|里] [title=标题]\n"
    "  例：/tja 180、/tja 180 8.0 【16，24】\n" + MODEL_HELP
)


class CommandUsageError(ChartConfigError):
    """Raised when /tja command arguments are missing or invalid."""


class ChatAudioError(RuntimeError):
    """Raised when a quoted or attached chat audio clip cannot be retrieved."""


@dataclass(frozen=True)
class CommandSpec:
    bpm: float | None
    level: int | None
    difficulty_constant: float | None
    course: str | None
    allowed_subdivisions: tuple[int, ...] | None = None
    custom_title: str | None = None
    style: str | None = None
    temperature: float | None = None
    big_style: str | None = None
    specialist: str | None = None
    song_query: str | None = None
    clip_only: bool = False

    @property
    def base_subdivisions(self):
        # Even slots of the 32nd grid form an exact 16th grid. Neither base
        # model can represent its odd slots on their 48-cell time axis.
        if self.allowed_subdivisions and 32 in self.allowed_subdivisions:
            return tuple(sorted((set(self.allowed_subdivisions) - {32}) | {16}))
        return self.allowed_subdivisions


@dataclass(frozen=True)
class ChatAudio:
    path: Path
    name: str
    title_hint: str
    source_kind: str


@dataclass(frozen=True)
class ChatChart:
    path: Path
    audio: Path | None = None


def rating_to_level_and_constant(value: float) -> tuple[int, float]:
    """Convert star rating or chart constant (1..11.1) into (level 1..10, constant 2.0..11.1)."""
    if not math.isfinite(value) or not 1.0 <= value <= 11.1:
        raise CommandUsageError("星级/定数应为 1～11.1（定数去掉小数点后为星数）。")
    level = min(10, max(1, math.floor(value)))
    constant = round(max(2.0, value), 2)
    return level, constant


def extract_command_args(message_str: str, command: str = "tja") -> str:
    text = (message_str or "").strip()
    if not text:
        return ""
    stripped = text.lstrip("/／").strip()
    match = re.match(rf"^{re.escape(command)}(?:\s+|$)", stripped, re.IGNORECASE)
    if match:
        return stripped[match.end() :].strip()
    return stripped


def parse_tja_export(message_str: str) -> tuple[str, str]:
    query = extract_command_args(message_str, "tjatja")
    extension = "tja"
    flag = re.search(r"(?:^|\s)-(tja|txt)$", query, re.IGNORECASE)
    if flag:
        extension = flag[1].lower()
        query = query[: flag.start()].rstrip()
    if not query or re.fullmatch(r"[#＃]\s*\d+\s+-\S+", query):
        raise CommandUsageError(
            "请用 /tjatja 1、/tjatja #1 或 /tjatja 曲名 取谱，/tjalist 查看编号。\n"
            "末尾可加 -tja（默认）或 -txt，例如 /tjatja #1 -txt。"
        )
    return query, extension


def _parse_division_list(inner: str) -> tuple[int, ...]:
    parts = [
        part.strip()
        for part in re.split(r"[,，、/|\s\u3000]+", inner.strip())
        if part.strip()
    ]
    if not parts:
        raise CommandUsageError("音符限制不能为空（例如 【16，24】）。")
    divisions: list[int] = []
    for part in parts:
        cleaned = re.sub(r"分(?:音符)?$", "", part)
        if not cleaned.isdigit():
            raise CommandUsageError(
                f"无法识别音符限制「{part}」，支持 4、8、12、16、24、48，「滚奏」可用 32。"
            )
        value = int(cleaned)
        if value not in _SUPPORTED_NOTE_DIVISIONS:
            raise CommandUsageError(
                f"不支持 {value} 分音符限制，支持 4、8、12、16、24、48，「滚奏」可用 32。"
            )
        divisions.append(value)
    return tuple(sorted(set(divisions)))


def _is_option(part: re.Match[str]) -> bool:
    token = part[0]
    if part[1]:
        # Parenthesized album/artist information stays in the song query.
        return not token[1:-1].strip() or bool(
            re.fullmatch(r"[\d\s,，、/|.分音符]+", token[1:-1])
        )
    return bool(
        token == "片段"
        or token.lower() in _ONI_KEYWORDS | _EDIT_KEYWORDS
        or token in _AUDIO_STYLES
        or _OPTION_NAME.match(token)
        or _BPM_TOKEN.fullmatch(token)
        or _RATING_TOKEN.fullmatch(token)
        or _NUMBER_TOKEN.fullmatch(token)
    )


def _song_length(parts: list[re.Match[str]], *, explicit: bool) -> int:
    if not parts or (not explicit and _is_option(parts[0])):
        return 0
    # Read options from the end, keeping embedded words/numbers in the title.
    end = len(parts)
    while end > 1 and _is_option(parts[end - 1]):
        word = parts[end - 1][0]
        if word.isdecimal() and len(word) >= 4:  # Years, e.g. "Summer 2024".
            break
        end -= 1
    return end


def parse_tja_command(raw_args: str, *, has_audio: bool) -> CommandSpec:
    text = (raw_args or "").strip()
    custom_title: str | None = None
    song_query = None
    clip_only = False
    # Also accept older quoted commands, including titles containing option text.
    if text and text[0] in _SONG_QUOTES:
        if has_audio:
            raise CommandUsageError(_SONG_AUDIO_CONFLICT)
        value, closing, rest = text[1:].partition(_SONG_QUOTES[text[0]])
        if not closing or (rest and not rest[0].isspace()):
            raise CommandUsageError(
                "请直接写歌名，参数前留空格，例如 /tja 夏祭り 9.5。"
            )
        song_query = " ".join(value.split())
        text = rest.strip()

    def _capture_title(match: re.Match[str]) -> str:
        nonlocal custom_title
        if custom_title is not None:
            raise CommandUsageError("标题参数重复。")
        raw_value = next(group for group in match.groups() if group is not None)
        cleaned = _sanitize_single_line(raw_value)
        if not cleaned:
            raise CommandUsageError("自定义标题不能为空。")
        custom_title = cleaned[:96]
        return " "

    text = _TITLE_ASSIGN.sub(_capture_title, text).strip()
    explicit = _SONG_PREFIX.match(text) if song_query is None else None
    if explicit:
        text = text[explicit.end() :]
        if not text:
            raise CommandUsageError("请填写歌名，例如 /tja 歌名=180。")
    tokens = list(_COMMAND_TOKEN.finditer(text))
    # Only a supplied clip makes a bare model name unambiguous, even as
    # the first argument. Keep song searches and explicit titles intact.
    shortcuts = _SPECIALIST_NAMES if has_audio and not explicit else ()
    if song_query is None and not (tokens and tokens[0][0] in shortcuts):
        count = _song_length(tokens, explicit=bool(explicit))
        if count:
            song_query = " ".join(text[: tokens[count - 1].end()].split())
            tokens = tokens[count:]
    if song_query is not None:
        if has_audio:
            raise CommandUsageError(_SONG_AUDIO_CONFLICT)
        if not 1 <= len(song_query) <= 120:
            raise CommandUsageError("歌名需要 1～120 个字符。")
        has_audio = True

    bpm: float | None = None
    rating: float | None = None
    course: str | None = None
    allowed_subdivisions: tuple[int, ...] | None = None
    bare_numbers: list[float] = []
    style = temperature = big_style = None
    specialist = None
    for part in tokens:
        token = part[0]
        if part[1]:
            inner = token[1:-1].strip()
            # Keep backward compatibility for "/tja 【180】" when no audio is quoted.
            if (
                not has_audio
                and bpm is None
                and _NUMBER_TOKEN.fullmatch(inner)
                and MIN_MODEL_BPM <= float(inner) <= MAX_MODEL_BPM
            ):
                bpm = float(inner)
                continue
            if allowed_subdivisions is not None:
                raise CommandUsageError("音符限制参数重复。")
            allowed_subdivisions = _parse_division_list(inner)
            continue

        lower = token.lower()
        if token == "片段":
            if song_query is None or clip_only:
                raise CommandUsageError(
                    "「片段」只能在歌名后使用一次，例如 /tja 夏祭り 片段。"
                )
            clip_only = True
            continue
        model_arg = re.fullmatch(r"(?:模型|model)[=＝:：](.*)", lower)
        if model_arg or token in shortcuts:
            if specialist is not None:
                raise CommandUsageError("模型参数重复，请只指定一个特化模型。")
            try:
                specialist = specialist_for(model_arg[1] if model_arg else token)
            except ChartConfigError as exc:
                raise CommandUsageError(str(exc)) from exc
            continue
        if has_audio and (match := re.fullmatch(r"大饼[=＝](.*)", token)):
            if big_style is not None:
                raise CommandUsageError("大饼风格重复。")
            big_style = {
                "关闭": "off",
                "克制": "restrained",
                "自然": "natural",
                "强调": "bold",
            }.get(match.group(1))
            if not big_style:
                raise CommandUsageError("大饼风格请选择关闭、克制、自然或强调。")
            continue
        if has_audio and token in _AUDIO_STYLES:
            if style is not None:
                raise CommandUsageError("配色风格重复，请选择偏体力、均衡或偏复合。")
            style = _AUDIO_STYLES[token]
            continue
        if has_audio and (
            match := re.fullmatch(r"(?:温度|temp|temperature)[=＝](.*)", lower)
        ):
            if temperature is not None:
                raise CommandUsageError("配色温度重复。")
            value = match.group(1)
            if not _NUMBER_TOKEN.fullmatch(value) or not 0.1 <= float(value) <= 2:
                raise CommandUsageError("配色温度应为 0.1～2.0，例如 温度=0.75。")
            temperature = float(value)
            continue
        if lower in _ONI_KEYWORDS:
            if course is not None:
                raise CommandUsageError("难度参数重复，请选择「鬼」或「里」。")
            course = "Oni"
            continue
        if lower in _EDIT_KEYWORDS:
            if course is not None:
                raise CommandUsageError("难度参数重复，请选择「鬼」或「里」。")
            course = "Edit"
            continue

        if match := _BPM_TOKEN.fullmatch(token):
            if bpm is not None:
                raise CommandUsageError("BPM 参数重复。")
            bpm = float(match.group(1) or match.group(2))
            continue

        if match := _RATING_TOKEN.fullmatch(token):
            if rating is not None:
                raise CommandUsageError("星级/定数参数重复。")
            rating = float(match.group(1) or match.group(2))
            continue

        if _NUMBER_TOKEN.fullmatch(token):
            bare_numbers.append(float(token))
            continue

        raise CommandUsageError(f"无法识别参数「{token}」。\n{USAGE_TEXT}")

    min_bpm = MIN_MODEL_BPM
    if specialist is Mayoi:
        min_bpm = Mayoi.min_bpm
        course = course or "Edit"
        if (
            allowed_subdivisions is not None
            or style is not None
            or big_style is not None
        ):
            raise CommandUsageError(
                "里魔宵月自行生成变拍和鼓色，请去掉细分、配色与大饼参数。"
            )
        # A single rating also works without a quoted recording. Never
        # reinterpret the same bare number for other models.
        if (
            not has_audio
            and bpm is None
            and (
                not bare_numbers or (len(bare_numbers) == 1 and bare_numbers[0] <= 11.1)
            )
        ):
            bpm = Mayoi.default_bpm
    if allowed_subdivisions is not None:
        required = specialist.required_division if specialist else None
        if 32 in allowed_subdivisions and required != 32:
            raise CommandUsageError("只有「滚奏」支持 32 分音符，请加上 模型=滚奏。")
        if required and required not in allowed_subdivisions:
            raise CommandUsageError(
                f"「{specialist.name}」的音符限制须包含 {required}，请用【16，{required}】或省略限制。"
            )

    if has_audio:
        # When audio is quoted, BPM is auto-detected; bare number is difficulty constant/star rating.
        if len(bare_numbers) == 1:
            if rating is not None:
                raise CommandUsageError(f"参数过多。\n{USAGE_TEXT}")
            rating = bare_numbers[0]
        elif len(bare_numbers) == 2 and bpm is None and rating is None:
            # Tolerate legacy "<bpm> <rating>" ordering if user explicitly typed both numbers.
            if min_bpm <= bare_numbers[0] <= MAX_MODEL_BPM:
                bpm, rating = bare_numbers[0], bare_numbers[1]
            else:
                raise CommandUsageError(
                    f"音频会自动识别 BPM，直接填写定数即可。\n{USAGE_TEXT}"
                )
        elif len(bare_numbers) >= 2:
            raise CommandUsageError(f"参数过多。\n{USAGE_TEXT}")
    else:
        for num in bare_numbers:
            if bpm is None:
                bpm = num
            elif rating is None:
                rating = num
            else:
                raise CommandUsageError(f"参数过多。\n{USAGE_TEXT}")

    if bpm is not None:
        if not math.isfinite(bpm) or not min_bpm <= bpm <= MAX_MODEL_BPM:
            raise CommandUsageError(
                f"BPM 需要在 {int(min_bpm)}～{int(MAX_MODEL_BPM)} 之间。"
            )
    elif not has_audio:
        raise CommandUsageError(USAGE_TEXT)

    level: int | None = None
    constant: float | None = None
    if rating is not None:
        level, constant = rating_to_level_and_constant(rating)

    return CommandSpec(
        bpm=bpm,
        level=level,
        difficulty_constant=constant,
        course=course,
        allowed_subdivisions=allowed_subdivisions,
        custom_title=custom_title,
        style=style,
        temperature=temperature,
        big_style=big_style,
        specialist=specialist.name if specialist else None,
        song_query=song_query,
        clip_only=clip_only,
    )


def detect_audio_magic(header: bytes) -> str | None:
    for prefix, ext in (
        (b"\x02#!SILK_V3", "silk"),
        (b"\x03#!SILK_V3", "silk"),
        (b"#!SILK_V3", "silk"),
        (b"#!AMR", "amr"),
        (b"OggS", "ogg"),
        (b"fLaC", "flac"),
        (b"ID3", "mp3"),
        (b"\x1a\x45\xdf\xa3", "webm"),
    ):
        if header.startswith(prefix):
            return ext
    if len(header) >= 12 and header[:4] == b"RIFF" and header[8:12] == b"WAVE":
        return "wav"
    if len(header) >= 8 and header[4:8] == b"ftyp":
        return "m4a"
    if len(header) >= 2 and header[0] == 0xFF and (header[1] & 0xE0) == 0xE0:
        return "mp3" if (header[1] & 0x06) else "aac"
    return None


def _file_token(data: Mapping[str, Any]) -> str:
    for key in ("file_id", "file"):
        value = data.get(key)
        if not isinstance(value, str) or not value or len(value) > 4096:
            continue
        if value.startswith(("http:", "https:", "base64:", "data:")):
            continue
        if value.startswith(("/", "file:")) or "\\" in value:
            value = value.replace("\\", "/").rsplit("/", 1)[-1]
        if (
            value
            and not value.startswith(("/", "."))
            and ".." not in value
            and ":" not in value
        ):
            return value
    return ""


def _local_path(value: str) -> Path | None:
    if value.lower().startswith("file:"):
        parsed = urlsplit(value)
        if parsed.netloc not in ("", "localhost"):
            return None
        value = url2pathname(parsed.path)
    if not value or value.replace("\\", "/").startswith("//"):
        return None
    path = Path(value)
    return path if path.is_absolute() else None


def _http_url(value: str) -> bool:
    try:
        parsed = urlsplit(value)
        return parsed.scheme in ("http", "https") and bool(parsed.hostname)
    except ValueError:
        return False


def _sanitize_single_line(text: str) -> str:
    cleaned = "".join(
        " " if unicodedata.category(ch) in {"Cc", "Cs", "Zl", "Zp"} else ch
        for ch in text
    )
    cleaned = (
        cleaned.replace("//", " ")
        .replace("/", " ")
        .replace("\\", " ")
        .replace(":", " ")
    )
    return re.sub(r"\s+", " ", cleaned).strip()


def _safe_audio_name(raw_name: str, ext: str) -> str:
    stem = _sanitize_single_line(Path(raw_name).stem) if raw_name else ""
    if not stem or _HASH_LIKE_STEM.fullmatch(stem):
        stem = "chat_audio"
    stem = stem[:64].strip(". ") or "chat_audio"
    return f"{stem}.{ext}"


def _title_from_audio(raw_name: str, kind: str, sender_name: str) -> str:
    if kind == "file" and raw_name:
        stem = _sanitize_single_line(Path(raw_name).stem)
        if stem and not _HASH_LIKE_STEM.fullmatch(stem):
            return stem[:48]
    if kind == "record":
        nick = _sanitize_single_line(sender_name)
        if nick:
            return f"{nick[:20]}的语音"
    return ""


def _component_kind(component: Any) -> str:
    comp_type = getattr(component, "type", None)
    if comp_type is not None:
        raw = getattr(comp_type, "value", comp_type)
        if isinstance(raw, str) and raw.strip():
            return raw.strip().lower()
    return type(component).__name__.lower()


def _extract_component_data(component: Any) -> dict[str, Any]:
    data: dict[str, Any] = {}
    for key in (
        "file_id",
        "file",
        "file_",
        "url",
        "path",
        "name",
        "file_name",
        "busid",
        "base64",
    ):
        if key == "file" and _component_kind(component) == "file":
            # Avoid triggering AstrBot File.file synchronous download warning inside event loop.
            value = getattr(component, "file_", None)
        else:
            try:
                value = getattr(component, key, None)
            except Exception:  # noqa: BLE001
                value = None
        if isinstance(value, (str, int, float)) and value != "":
            target_key = "file" if key == "file_" else key
            data.setdefault(target_key, value)
    return data


def _find_reply_id(event: Any, chain: list[Any]) -> str | None:
    for seg in chain:
        if _component_kind(seg) == "reply":
            rid = getattr(seg, "id", None)
            if rid not in (None, ""):
                return str(rid)
    raw = getattr(getattr(event, "message_obj", None), "raw_message", None)
    if isinstance(raw, Mapping):
        parts = raw.get("message")
        if isinstance(parts, list):
            for part in parts:
                if (
                    isinstance(part, Mapping)
                    and str(part.get("type", "")).lower() == "reply"
                ):
                    rid = (part.get("data") or {}).get("id")
                    if rid not in (None, ""):
                        return str(rid)
    return None


def _is_rejected_file_name(name: str) -> bool:
    suffix = Path(name).suffix[1:].lower() if name else ""
    return bool(suffix and suffix in KNOWN_NON_AUDIO_EXTENSIONS)


def _stage_base64(value: str, target: Path, limit: int) -> None:
    payload = value.removeprefix("base64://")
    if len(payload) > 4 * ((limit + 2) // 3) + 16:
        raise ChatAudioError("引用的音频文件超过 50 MiB 限制。")
    total = 0
    with target.open("wb") as out:
        for i in range(0, len(payload), _DOWNLOAD_CHUNK):
            try:
                piece = base64.b64decode(
                    payload[i : i + _DOWNLOAD_CHUNK], validate=True
                )
            except (ValueError, binascii.Error) as exc:
                raise ChatAudioError("音频数据编码无效。") from exc
            total += len(piece)
            if total > limit:
                raise ChatAudioError("引用的音频文件超过 50 MiB 限制。")
            out.write(piece)
    if total == 0:
        raise ChatAudioError("引用的音频文件为空。")


def _stage_local(path: Path, target: Path, limit: int) -> None:
    info = path.stat()
    if not stat.S_ISREG(info.st_mode) or info.st_size <= 0:
        raise ChatAudioError("引用的音频文件不可用或为空。")
    if info.st_size > limit:
        raise ChatAudioError("引用的音频文件超过 50 MiB 限制。")
    shutil.copyfile(path, target)


async def _download_http(url: str, target: Path, limit: int) -> None:
    import aiohttp

    timeout = aiohttp.ClientTimeout(total=_DOWNLOAD_TIMEOUT)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        current = url
        for _ in range(5):
            if not _http_url(current):
                raise ChatAudioError("音频下载链接无效。")
            async with session.get(current, allow_redirects=False) as resp:
                if resp.status in (301, 302, 303, 307, 308):
                    location = resp.headers.get("Location", "")
                    if not location:
                        raise ChatAudioError("音频下载重定向无效。")
                    current = urljoin(current, location)
                    continue
                if resp.status != 200:
                    raise ChatAudioError("无法下载引用的音频文件。")
                if resp.content_length is not None and resp.content_length > limit:
                    raise ChatAudioError("引用的音频文件超过 50 MiB 限制。")
                total = 0
                with target.open("wb") as out:
                    async for chunk in resp.content.iter_chunked(_DOWNLOAD_CHUNK):
                        total += len(chunk)
                        if total > limit:
                            raise ChatAudioError("引用的音频文件超过 50 MiB 限制。")
                        await asyncio.to_thread(out.write, chunk)
                if total == 0:
                    raise ChatAudioError("下载到的音频文件为空。")
                return
    raise ChatAudioError("音频下载重定向次数过多。")


async def _call_action(event: Any, action: str, **params: Any) -> dict[str, Any] | None:
    bot = getattr(event, "bot", None)
    call = getattr(bot, "call_action", None)
    if not callable(call):
        return None
    self_id = None
    getter = getattr(event, "get_self_id", None)
    if callable(getter):
        try:
            self_id = getter()
        except Exception:  # noqa: BLE001
            self_id = None
    if self_id:
        params.setdefault("self_id", self_id)
    try:
        reply = await asyncio.wait_for(call(action, **params), timeout=_ACTION_TIMEOUT)
    except Exception:  # noqa: BLE001
        return None
    if isinstance(reply, Mapping):
        inner = reply.get("data", reply)
        if isinstance(inner, Mapping):
            return dict(inner)
    return None


async def _try_stage_mapping(
    data: Mapping[str, Any], target: Path, *, allow_local: bool
) -> bool:
    for field in ("base64", "url", "file", "path"):
        value = data.get(field)
        if not isinstance(value, str) or not value:
            continue
        try:
            if field == "base64" or value.startswith("base64://"):
                await asyncio.to_thread(
                    _stage_base64, value, target, MAX_CHAT_AUDIO_BYTES
                )
                return True
            if _http_url(value):
                await _download_http(value, target, MAX_CHAT_AUDIO_BYTES)
                return True
            if (
                allow_local
                and (path := _local_path(value)) is not None
                and path.is_file()
            ):
                await asyncio.to_thread(
                    _stage_local, path, target, MAX_CHAT_AUDIO_BYTES
                )
                return True
        except ChatAudioError as exc:
            if "超过" in str(exc):
                raise
            target.unlink(missing_ok=True)
        except Exception:  # noqa: BLE001
            target.unlink(missing_ok=True)
    return False


async def _try_component_fetch(component: Any, kind: str, target: Path) -> bool:
    if kind == "record":
        converter = getattr(component, "convert_to_file_path", None)
        if callable(converter):
            try:
                resolved = await asyncio.wait_for(
                    converter(), timeout=_DOWNLOAD_TIMEOUT
                )
                if resolved and (path := Path(str(resolved))).is_file():
                    await asyncio.to_thread(
                        _stage_local, path, target, MAX_CHAT_AUDIO_BYTES
                    )
                    return True
            except ChatAudioError:
                raise
            except Exception:  # noqa: BLE001
                target.unlink(missing_ok=True)
    elif kind == "file":
        getter = getattr(component, "get_file", None)
        if callable(getter):
            try:
                resolved = await asyncio.wait_for(getter(), timeout=_DOWNLOAD_TIMEOUT)
                if resolved and (path := Path(str(resolved))).is_file():
                    await asyncio.to_thread(
                        _stage_local, path, target, MAX_CHAT_AUDIO_BYTES
                    )
                    return True
            except ChatAudioError:
                raise
            except Exception:  # noqa: BLE001
                target.unlink(missing_ok=True)
    return False


async def _decode_silk_or_amr(raw_path: Path, wav_path: Path, magic: str) -> Path:
    with contextlib.suppress(Exception):
        from astrbot.core.utils.media_utils import ensure_wav

        converted = await ensure_wav(str(raw_path), str(wav_path))
        if (
            converted
            and Path(converted).is_file()
            and Path(converted).stat().st_size > 0
        ):
            return Path(converted)

    if magic == "amr":
        ffmpeg = which("ffmpeg")
        if ffmpeg is not None:
            with contextlib.suppress(Exception):
                await asyncio.to_thread(
                    subprocess.run,
                    [
                        ffmpeg,
                        "-nostdin",
                        "-hide_banner",
                        "-loglevel",
                        "error",
                        "-y",
                        "-i",
                        str(raw_path),
                        "-vn",
                        "-ac",
                        "1",
                        "-ar",
                        "44100",
                        str(wav_path),
                    ],
                    capture_output=True,
                    check=True,
                    timeout=20,
                )
                if wav_path.is_file() and wav_path.stat().st_size > 0:
                    return wav_path

    if magic == "silk":
        with contextlib.suppress(Exception):
            import wave

            import pilk  # type: ignore[import-not-found]

            pcm_path = raw_path.with_suffix(".pcm")
            await asyncio.to_thread(pilk.decode, str(raw_path), str(pcm_path))
            pcm_bytes = await asyncio.to_thread(pcm_path.read_bytes)
            with wave.open(str(wav_path), "wb") as out:
                out.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
                out.writeframes(pcm_bytes)
            pcm_path.unlink(missing_ok=True)
            if wav_path.is_file() and wav_path.stat().st_size > 0:
                return wav_path

    raise ChatAudioError(
        "无法解码该 QQ 语音（SILK/AMR），请确认协议端支持语音转码，或直接引用 MP3/WAV/OGG 音频文件。"
    )


async def _normalize_to_playable_audio(
    raw_path: Path, work_dir: Path, raw_name: str
) -> tuple[Path, str]:
    header = await asyncio.to_thread(lambda: raw_path.read_bytes()[:64])
    magic = detect_audio_magic(header)

    if magic in ("silk", "amr"):
        wav_path = work_dir / "voice_decoded.wav"
        converted = await _decode_silk_or_amr(raw_path, wav_path, magic)
        return converted, "wav"

    ext = magic or Path(raw_name).suffix[1:].lower()
    if ext not in ("wav", "ogg", "mp3", "flac", "m4a"):
        # Transcode exotic audio containers (e.g. aac/opus/webm/wma) to WAV so video.py and analysis always work.
        ffmpeg = which("ffmpeg")
        if ffmpeg is None:
            raise ChatAudioError(
                "引用的文件不是受支持的音频格式（支持 WAV/OGG/MP3/FLAC/M4A）。"
            )
        wav_path = work_dir / "chat_audio_decoded.wav"
        try:
            await asyncio.to_thread(
                subprocess.run,
                [
                    ffmpeg,
                    "-nostdin",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-y",
                    "-protocol_whitelist",
                    "file",
                    "-i",
                    str(raw_path),
                    "-vn",
                    "-ac",
                    "2",
                    "-ar",
                    "44100",
                    str(wav_path),
                ],
                capture_output=True,
                check=True,
                timeout=30,
            )
        except Exception as exc:
            raise ChatAudioError("无法识别或解码被引用的音频文件。") from exc
        if not wav_path.is_file() or wav_path.stat().st_size == 0:
            raise ChatAudioError("无法解码被引用的音频文件。")
        return wav_path, "wav"

    target = work_dir / f"source.{ext}"
    if raw_path != target:
        shutil.copyfile(raw_path, target)
    return target, ext


def _raw_segments_from_get_msg(
    payload: Mapping[str, Any],
) -> tuple[list[dict[str, Any]], str]:
    sender = payload.get("sender")
    sender_name = ""
    if isinstance(sender, Mapping):
        sender_name = str(sender.get("card") or sender.get("nickname") or "")
    raw_parts = payload.get("message")
    segments = (
        [
            dict(part)
            for part in raw_parts
            if isinstance(part, Mapping) and isinstance(part.get("type"), str)
        ]
        if isinstance(raw_parts, list)
        else []
    )
    return segments, sender_name


def _find_candidate_in_components(
    components: list[Any], *, sender_name: str = ""
) -> tuple[str, Any | None, dict[str, Any], str] | None:
    for comp in components:
        kind = _component_kind(comp)
        if kind == "record":
            return "record", comp, _extract_component_data(comp), sender_name
        if kind == "file":
            data = _extract_component_data(comp)
            return "file", comp, data, sender_name
    return None


def _find_candidate_in_raw_segments(
    segments: list[dict[str, Any]], *, sender_name: str = ""
) -> tuple[str, Any | None, dict[str, Any], str] | None:
    for seg in segments:
        kind = str(seg.get("type", "")).lower()
        data = seg.get("data")
        if not isinstance(data, Mapping):
            continue
        if kind in ("record", "file"):
            return kind, None, dict(data), sender_name
    return None


def _message_chain(event: Any) -> list:
    getter = getattr(event, "get_messages", None)
    try:
        return list(getter() if callable(getter) else event.message_obj.message)
    except Exception:  # noqa: BLE001
        return []


def has_audio_or_reply(event: Any) -> bool:
    chain = _message_chain(event)
    return (
        any(_component_kind(c) in {"record", "file", "reply"} for c in chain)
        or _find_reply_id(event, chain) is not None
    )


def audio_message_id(event: Any) -> str:
    """Direct attachments take precedence over a quotation, as in extraction."""
    chain = _message_chain(event)
    if _find_candidate_in_components(chain) is None:
        return _find_reply_id(event, chain) or ""
    message = getattr(event, "message_obj", None)
    value = getattr(message, "message_id", None)
    raw = getattr(message, "raw_message", None)
    if value is None and isinstance(raw, Mapping):
        value = raw.get("message_id")
    return str(value) if value is not None else ""


def _same_conversation(event: Any, message: Mapping) -> bool:
    """Reject a recycled OneBot message ID that now points into another chat."""
    group = str(event.get_group_id() or "")
    if "group_id" in message and str(message["group_id"] or "") != group:
        return False
    kind = message.get("message_type")
    if kind and kind != ("group" if group else "private"):
        return False
    if not group:
        sender = message.get("user_id") or (message.get("sender") or {}).get("user_id")
        if sender and str(sender) != str(event.get_sender_id()):
            return False
    return True


def _file_name(data: Mapping) -> str:
    name = str(data.get("name") or data.get("file_name") or data.get("file") or "")
    if name.startswith(("base64:", "data:")):
        return ""
    return name.split("?", 1)[0].lower()


def _chart_files(parts, *, raw=False):
    find = _find_candidate_in_raw_segments if raw else _find_candidate_in_components
    return [item for part in parts if (item := find([part])) and item[0] == "file"]


async def _quoted_chart(event, folder, files, reply_id, raw_segments):
    for item in files:
        name = _file_name(item[2])
        suffix = next((ext for ext in ARCHIVES if name.endswith(ext)), None)
        if suffix:
            path = folder / ("pack" + suffix)
            try:
                await _stage_candidate(event, item, path, reply_id, raw_segments)
            except ChatAudioError as exc:
                if "超过" in str(exc):
                    raise ChatAudioError("压缩包不得超过 50 MiB。") from exc
                raise ChatAudioError(
                    "无法读取谱包，请重新上传并引用压缩包发送 /tja。"
                ) from exc
            return ChatChart(path)
    charts = [f for f in files if _file_name(f[2]).endswith(".tja")]
    if not charts:
        return None
    songs = [f for f in files if _file_name(f[2]).endswith(MUSIC)]
    if len(charts) != 1 or len(songs) != 1:
        raise ChatAudioError(
            "请把一份 TJA 和对应的 OGG/MP3 一起发送，或打包后引用压缩包发 /tja。"
        )
    chart = folder / "direct.tja"
    music = folder / ("music" + Path(_file_name(songs[0][2])).suffix)
    await _stage_candidate(event, charts[0], chart, reply_id, raw_segments)
    await _stage_candidate(event, songs[0], music, reply_id, raw_segments)
    return ChatChart(chart, music)


async def extract_chat_audio(
    event: Any,
    work_dir: Path,
    *,
    command_args: str = "",
    original_id: str = "",
    allow_chart: bool = False,
) -> ChatAudio | ChatChart | None:
    """Fetch an attachment. Only /tja can opt into importing an existing chart."""
    chain = [] if original_id else _message_chain(event)

    candidate = _find_candidate_in_components(chain)
    reply_id = original_id or _find_reply_id(event, chain)
    reply_sender = ""
    files = _chart_files(chain) if allow_chart else []
    wanted = ()
    # One file can accompany the command while the other is in its quotation.
    if len(files) == 1 and _file_name(files[0][2]).endswith((".tja", *MUSIC)):
        wanted = MUSIC if _file_name(files[0][2]).endswith(".tja") else (".tja",)

    if candidate is None or wanted:
        for seg in chain:
            if _component_kind(seg) == "reply":
                reply_sender = str(getattr(seg, "sender_nickname", "") or "")
                quoted_chain = list(getattr(seg, "chain", None) or ())
                if wanted:
                    quoted = _chart_files(quoted_chain)
                    files.extend(
                        item for item in quoted if _file_name(item[2]).endswith(wanted)
                    )
                    if quoted:
                        wanted = ()
                    break
                if allow_chart:
                    files = _chart_files(quoted_chain)
                candidate = _find_candidate_in_components(
                    quoted_chain, sender_name=reply_sender
                )
                if candidate is not None:
                    break

    raw_reply_segments: list[dict[str, Any]] | None = None
    if (candidate is None or wanted) and reply_id is not None:
        msg_id: int | str = int(reply_id) if reply_id.isdigit() else reply_id
        fetched_msg = await _call_action(event, "get_msg", message_id=msg_id)
        if fetched_msg:
            if (original_id or allow_chart) and not _same_conversation(
                event, fetched_msg
            ):
                raise ChatAudioError("原音频消息已失效。")
            raw_reply_segments, fetched_sender = _raw_segments_from_get_msg(fetched_msg)
            if wanted:
                quoted = _chart_files(raw_reply_segments, raw=True)
                files.extend(
                    item for item in quoted if _file_name(item[2]).endswith(wanted)
                )
            else:
                if allow_chart:
                    files = _chart_files(raw_reply_segments, raw=True)
                reply_sender = reply_sender or fetched_sender
                candidate = _find_candidate_in_raw_segments(
                    raw_reply_segments, sender_name=reply_sender
                )

    if candidate is None:
        return None
    if files:
        bundle = await _quoted_chart(
            event, work_dir, files, reply_id, raw_reply_segments
        )
        if bundle:
            return bundle
    if command_args:
        # Resolve conflicts and bad parameters before downloading a quoted file.
        parse_tja_command(command_args, has_audio=True)

    kind, _, data, _ = candidate
    raw_name = str(data.get("name") or data.get("file_name") or data.get("file") or "")
    if kind == "file" and _is_rejected_file_name(raw_name):
        raise ChatAudioError("被引用的文件不是支持的音频格式。")

    raw_target = work_dir / "raw_audio.bin"
    raw_name, sender_name, raw_reply_segments = await _stage_candidate(
        event, candidate, raw_target, reply_id, raw_reply_segments
    )
    if allow_chart and kind == "file":
        # Some adapters only provide a token until get_msg resolves the attachment.
        with raw_target.open("rb") as stream:
            header = stream.read(264)
        for magic, suffix in (
            (b"PK\x03\x04", ".zip"),
            (b"7z\xbc\xaf'\x1c", ".7z"),
            (b"Rar!\x1a\x07", ".rar"),
            (b"\x1f\x8b", ".tgz"),
            (b"BZh", ".tbz2"),
            (b"\xfd7zXZ\x00", ".txz"),
        ):
            if header.startswith(magic):
                return ChatChart(raw_target.rename(work_dir / ("pack" + suffix)))
        if header[257:262] == b"ustar":
            return ChatChart(raw_target.rename(work_dir / "pack.tar"))
    return await _finish_audio(
        event,
        raw_target,
        raw_name,
        sender_name,
        kind,
        data,
        reply_id,
        raw_reply_segments,
    )


async def _stage_candidate(event, candidate, raw_target, reply_id, raw_reply_segments):
    kind, component, data, sender_name = candidate
    raw_name = str(data.get("name") or data.get("file_name") or data.get("file") or "")
    staged = False

    # 1) Try AstrBot component helper first (e.g. Record.convert_to_file_path / File.get_file).
    if component is not None and not (
        kind == "file" and _http_url(str(data.get("url", "")))
    ):
        staged = await _try_component_fetch(component, kind, raw_target)

    # 2) Try direct URL / base64 / path on the component data.
    if not staged:
        staged = await _try_stage_mapping(data, raw_target, allow_local=True)

    # 3) If still missing (e.g. remote NapCat container), enrich raw segment via get_msg and query OneBot actions.
    if not staged:
        merged_data = dict(data)
        if reply_id is not None and raw_reply_segments is None:
            msg_id = int(reply_id) if reply_id.isdigit() else reply_id
            fetched_msg = await _call_action(event, "get_msg", message_id=msg_id)
            if fetched_msg:
                if not _same_conversation(event, fetched_msg):
                    raise ChatAudioError("引用的文件不属于当前会话。")
                raw_reply_segments, fetched_sender = _raw_segments_from_get_msg(
                    fetched_msg
                )
                sender_name = sender_name or fetched_sender
                raw_candidate = _find_candidate_in_raw_segments(
                    raw_reply_segments, sender_name=sender_name
                )
                if kind == "file":
                    matches = _chart_files(raw_reply_segments, raw=True)
                    if len(matches) > 1:
                        raw_candidate = next(
                            (
                                f
                                for f in matches
                                if _file_name(f[2]) == _file_name(data)
                            ),
                            None,
                        )
                if raw_candidate is not None and raw_candidate[0] == kind:
                    merged_data = {**raw_candidate[2], **merged_data}
                    raw_name = raw_name or str(
                        merged_data.get("name")
                        or merged_data.get("file_name")
                        or merged_data.get("file")
                        or ""
                    )

        staged = await _try_stage_mapping(merged_data, raw_target, allow_local=True)

        if not staged:
            token = _file_token(merged_data)
            file_arg = _file_token({"file": merged_data.get("file")}) or token
            actions: list[tuple[str, dict[str, Any]]] = []
            if kind == "record" and file_arg:
                actions.append(("get_record", {"file": file_arg, "out_format": "wav"}))
                actions.append(("get_record", {"file": file_arg, "out_format": "mp3"}))
            if kind == "file" and token:
                group_getter = getattr(event, "get_group_id", None)
                group_id = str(group_getter() or "") if callable(group_getter) else ""
                busid = merged_data.get("busid")
                if group_id:
                    group_params: dict[str, Any] = {
                        "group_id": int(group_id) if group_id.isdigit() else group_id,
                        "file_id": token,
                    }
                    if busid not in (None, ""):
                        actions.append(
                            (
                                "get_group_file_url",
                                {
                                    **group_params,
                                    "busid": int(busid)
                                    if str(busid).isdigit()
                                    else busid,
                                },
                            )
                        )
                    actions.append(("get_group_file_url", group_params))
                else:
                    actions.append(("get_private_file_url", {"file_id": token}))
            if token:
                actions.append(("get_file", {"file_id": token}))

            for action_name, action_params in actions:
                reply = await _call_action(event, action_name, **action_params)
                if not reply:
                    continue
                if await _try_stage_mapping(reply, raw_target, allow_local=True):
                    staged = True
                    break

    if not staged or not raw_target.is_file() or raw_target.stat().st_size == 0:
        raise ChatAudioError(
            "无法读取引用消息中的语音或音频，可能已过期或协议端不支持下载。"
        )

    return raw_name, sender_name, raw_reply_segments


async def _finish_audio(
    event, raw_target, raw_name, sender_name, kind, data, reply_id, raw_reply_segments
):
    work_dir = raw_target.parent
    # If the staged record is SILK and protocol supports get_record transcode, try get_record(wav) first if decoding fails.
    try:
        playable_path, ext = await _normalize_to_playable_audio(
            raw_target, work_dir, raw_name
        )
    except ChatAudioError:
        if kind == "record":
            token = _file_token(data)
            if not token and reply_id is not None and raw_reply_segments is None:
                msg_id = int(reply_id) if reply_id.isdigit() else reply_id
                fetched_msg = await _call_action(event, "get_msg", message_id=msg_id)
                if fetched_msg:
                    raw_reply_segments, _ = _raw_segments_from_get_msg(fetched_msg)
            if raw_reply_segments:
                raw_cand = _find_candidate_in_raw_segments(raw_reply_segments)
                if raw_cand:
                    token = token or _file_token(raw_cand[2])
            if token:
                for out_fmt in ("wav", "mp3"):
                    reply = await _call_action(
                        event, "get_record", file=token, out_format=out_fmt
                    )
                    if reply and await _try_stage_mapping(
                        reply, raw_target, allow_local=True
                    ):
                        playable_path, ext = await _normalize_to_playable_audio(
                            raw_target, work_dir, f"voice.{out_fmt}"
                        )
                        break
                else:
                    raise
            else:
                raise
        else:
            raise

    safe_name = _safe_audio_name(raw_name, ext)
    title_hint = _title_from_audio(raw_name, kind, sender_name)
    return ChatAudio(
        path=playable_path,
        name=safe_name,
        title_hint=title_hint,
        source_kind=kind,
    )
