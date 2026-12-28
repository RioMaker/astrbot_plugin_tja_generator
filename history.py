"""Permanent chart records with a separately bounded, content-addressed soundtrack cache."""

import hashlib
import json
import re
import shutil
import sqlite3
import threading
from collections.abc import Mapping
from contextlib import closing
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from tempfile import NamedTemporaryFile

from .chart import (
    AUDIO_FILES_FIELD,
    DEFAULT_SOUND_EXTENSIONS,
    DON_SOUND_FIELD,
    KA_SOUND_FIELD,
    ChartConfigError,
    ChartRequest,
    audio_filename,
    file_directory,
)

MIB = 1024 * 1024
DEFAULT_LIMIT_MB = 1024
PAGE_SIZE = 10
_MEDIA = re.compile(r"[0-9a-f]{64}\.(?:wav|ogg|mp3|flac|m4a|aac)")
_TUPLES = ("bar_pressures", "bar_bpms", "beat_bpms", "hit_scrolls", "meter_units")
_UPLOADS = {
    "audio_path": AUDIO_FILES_FIELD,
    "don_sound_path": DON_SOUND_FIELD,
    "ka_sound_path": KA_SOUND_FIELD,
}


def archive_limit(config: Mapping) -> int:
    section = config.get("generation")
    value = section.get("history_limit_mb") if isinstance(section, Mapping) else None
    return value if type(value) is int and 1 <= value <= 1048576 else DEFAULT_LIMIT_MB


def chat_scope(event) -> str:
    """Separate platforms, bot accounts and group/private histories."""

    def read(method):
        getter = getattr(event, method, None)
        return str(getter() or "") if callable(getter) else ""

    platform = read("get_platform_id") or read("get_platform_name")
    group = read("get_group_id")
    peer = group or read("get_sender_id") or read("get_session_id")
    if not peer:
        return ""
    key = [platform, read("get_self_id"), "group" if group else "private", peer]
    return hashlib.sha256(json.dumps(key).encode()).hexdigest()


class InvalidRecordNumber(ChartConfigError):
    """A malformed record ID or page number, distinct from a missing record."""


def _number(value: object) -> int:
    if not re.fullmatch(r"[1-9][0-9]{0,17}", str(value)):
        raise InvalidRecordNumber("请选择有效的谱面编号。")
    return int(value)


def _checked(path: Path) -> Path:
    if path.resolve() != path:
        raise ChartConfigError("存档路径无效。")
    return path


def _digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(MIB), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class Replay:
    id: int
    chart: ChartRequest
    bars: list[str]
    source: str
    message_id: str
    audio_key: str


class ChartHistory:
    def __init__(self, data_dir: Path, limit_mb: int = DEFAULT_LIMIT_MB):
        self.data_dir = data_dir.resolve()
        self.root = self.data_dir / "history"
        self.database = self.root / "charts.sqlite3"
        self.media = self.root / "media"
        self.limit_mb = limit_mb
        self._lock = threading.RLock()

    def _connect(self) -> sqlite3.Connection:
        _checked(self.root).mkdir(parents=True, exist_ok=True)
        db = sqlite3.connect(_checked(self.database))
        db.row_factory = sqlite3.Row
        try:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS charts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created TEXT NOT NULL, scope TEXT NOT NULL, source TEXT NOT NULL,
                    title TEXT NOT NULL, message_id TEXT NOT NULL, audio_key TEXT NOT NULL,
                    hits INTEGER NOT NULL, seed INTEGER NOT NULL,
                    settings TEXT NOT NULL, bars TEXT NOT NULL, tja TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS by_chat ON charts(scope, id);
            """)
        except Exception:
            db.close()
            raise
        return db

    def _usage(self, *, prune: bool = False) -> dict:
        # Never traverse the upload library, chat video cache or arbitrary files.
        db = _checked(self.database)
        fixed = db.stat().st_size if db.is_file() else 0
        files = []
        if _checked(self.media).is_dir():
            for path in self.media.iterdir():
                if (
                    _MEDIA.fullmatch(path.name)
                    and not path.is_symlink()
                    and path.is_file()
                ):
                    info = path.stat()
                    files.append((info.st_mtime_ns, path, info.st_size))
        size = sum(row[2] for row in files)
        count = len(files)
        if prune:
            for _, path, length in sorted(files):
                if fixed + size <= self.limit_mb * MIB:
                    break
                path.unlink(missing_ok=True)
                size -= length
                count -= 1
        return {
            "limit_mb": self.limit_mb,
            "chart_bytes": fixed,
            "audio_bytes": size,
            "audio_count": count,
            "total_bytes": fixed + size,
        }

    def set_limit(self, limit_mb: int) -> dict:
        if type(limit_mb) is not int or not 1 <= limit_mb <= 1048576:
            raise ChartConfigError("存档上限应为 1～1048576 MiB 的整数。")
        with self._lock:
            self.limit_mb = limit_mb
            return self._usage(prune=True)

    def _cache(self, path: Path, filename: str) -> None:
        if not _MEDIA.fullmatch(filename) or not path.is_file():
            raise ChartConfigError("无法保存音频。")
        size = path.stat().st_size
        if not size or size + self.database.stat().st_size > self.limit_mb * MIB:
            return  # One oversized recording should not evict the entire library.
        _checked(self.media).mkdir(exist_ok=True)
        target = _checked(self.media / filename)
        if target.is_file() and _digest(target) == target.stem:
            target.touch()
            return
        temp = None
        try:
            with NamedTemporaryFile(dir=self.media, delete=False) as output:
                temp = Path(output.name)
                with path.open("rb") as source:
                    shutil.copyfileobj(source, output, MIB)
            temp.replace(target)
        finally:
            if temp:
                temp.unlink(missing_ok=True)

    def save(
        self,
        chart: ChartRequest,
        result: dict,
        source: str,
        *,
        keep_audio: bool,
        scope: str = "",
        message_id: str = "",
    ) -> str:
        settings = asdict(chart)
        settings["requirements"] = ""
        # Uploads already persist under files/. Never store absolute or temporary paths.
        for field in _UPLOADS:
            path = settings.pop(field)
            if path and (source == "page" or field != "audio_path"):
                settings[field] = path.name
        filename = ""
        warning = ""
        audio = chart.audio_path
        if keep_audio and source != "page" and audio:
            try:
                filename = f"{_digest(audio)}{audio.suffix.lower()}"
            except OSError:
                warning = "TJA 已存档，但配乐读取失败。"
        with self._lock:
            # Commit the TJA before copying audio or starting FFmpeg. The original
            # text and renderer inputs share the same permanent, never-reused ID.
            with closing(self._connect()) as db, db:
                db.execute(
                    """INSERT INTO charts
                       (created, scope, source, title, message_id, audio_key,
                        hits, seed, settings, bars, tja)
                       VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
                    (
                        datetime.now().astimezone().isoformat(),
                        scope,
                        source,
                        chart.title,
                        message_id,
                        filename,
                        int(result["hits"]),
                        int(result["seed"]),
                        json.dumps(settings, ensure_ascii=False, allow_nan=False),
                        json.dumps(result["bars"]),
                        result["tja"],
                    ),
                )
            try:
                if filename:
                    self._cache(audio, filename)
            except (OSError, RuntimeError, ChartConfigError):
                warning = "TJA 已存档，但配乐保存失败。"
            try:
                self._usage(prune=True)
            except (OSError, RuntimeError, ChartConfigError):
                warning = "TJA 已存档，但配乐空间清理失败，请检查存储目录。"
        return warning

    def recache(self, replay: Replay, path: Path) -> None:
        # Only an exact match may refill a shared cache entry. A manually
        # supplied track is for this playback alone.
        if replay.audio_key and _digest(path) == Path(replay.audio_key).stem:
            with self._lock:
                self._cache(path, replay.audio_key)
                self._usage(prune=True)

    def _uploaded(self, field: str, name: str) -> Path | None:
        name = audio_filename(name, list(DEFAULT_SOUND_EXTENSIONS))
        path = _checked(file_directory(self.data_dir, _UPLOADS[field]) / name)
        return path if path.is_file() else None

    def _audio(self, row, settings, *, verify: bool = False) -> Path | None:
        if row["source"] == "page" and settings.get("audio_path"):
            return self._uploaded("audio_path", settings["audio_path"])
        key = row["audio_key"]
        if _MEDIA.fullmatch(key):
            path = _checked(self.media / key)
            if path.is_file() and (not verify or _digest(path) == path.stem):
                return path
        return None

    def _get(self, key, scope: str | None = None):
        with closing(self._connect()) as db:
            row = db.execute(
                "SELECT * FROM charts WHERE id=?", (_number(key),)
            ).fetchone()
        if row is None or (scope is not None and (not scope or row["scope"] != scope)):
            raise ChartConfigError("找不到这份谱面，请用 /tjalist 查看本会话的记录。")
        return row

    def tja(self, key: str | int, *, scope: str | None = None) -> str:
        return self._get(key, scope)["tja"]

    def audio(self, key: str):
        with self._lock:
            row = self._get(key)
            path = self._audio(row, json.loads(row["settings"]), verify=True)
            if path is None:
                raise ChartConfigError("本地未保留这份配乐。")
            return path.open("rb"), path.suffix

    def restore(self, key, work: Path, scope: str | None = None) -> Replay:
        row = self._get(key, scope)
        settings = json.loads(row["settings"])
        with self._lock:
            audio = self._audio(row, settings, verify=True)
            if audio and row["source"] != "page":
                # Keep this playback alive across a concurrent quota reduction.
                local = work / ("cached" + audio.suffix)
                try:
                    local.hardlink_to(audio)
                except OSError:
                    shutil.copyfile(audio, local)
                audio = local
        settings["audio_path"] = audio
        for field in ("don_sound_path", "ka_sound_path"):
            if settings.get(field):
                settings[field] = self._uploaded(field, settings[field])
        for field in _TUPLES:
            if settings.get(field) is not None:
                settings[field] = tuple(settings[field])
        chart = ChartRequest(**settings)
        bars = json.loads(row["bars"])
        if len(bars) != chart.measures or chart.render_tja(bars) != row["tja"]:
            raise ChartConfigError("谱面与存档参数不一致，无法重渲染。")
        return Replay(
            row["id"], chart, bars, row["source"], row["message_id"], row["audio_key"]
        )

    def page(self, page=1, *, scope: str | None = None, name: str = "") -> dict:
        page = _number(page)
        if page > 100000000:
            raise InvalidRecordNumber("页码超出范围。")
        if scope == "":
            raise ChartConfigError("无法读取该页或识别当前会话。")
        where, args = "", []
        if scope is not None:
            where = " WHERE scope=?"
            args.append(scope)
        if name:
            where += " AND title=? COLLATE NOCASE"
            args.append(name)
        with self._lock, closing(self._connect()) as db:
            count = db.execute("SELECT count(*) FROM charts" + where, args).fetchone()[
                0
            ]
            rows = db.execute(
                "SELECT id, created, title, source, audio_key, settings, hits, seed FROM charts"
                + where
                + " ORDER BY id DESC LIMIT ? OFFSET ?",
                [*args, PAGE_SIZE, (page - 1) * PAGE_SIZE],
            )
            items = []
            for row in rows:
                chart = json.loads(row["settings"])
                items.append(
                    {
                        "id": row["id"],
                        "created": row["created"],
                        "source": row["source"],
                        "title": row["title"],
                        "level": chart["level"],
                        "course": chart["course"],
                        "bpm": chart["bpm"],
                        "model": chart["model_version"] or "First8",
                        "hits": row["hits"],
                        "seed": row["seed"],
                        "audio_name": chart["audio_name"],
                        "has_audio": self._audio(row, chart) is not None,
                    }
                )
            data = {
                "items": items,
                "page": page,
                "count": count,
                "pages": (count + PAGE_SIZE - 1) // PAGE_SIZE,
            }
            if scope is None:
                data["storage"] = self._usage()
            return data
