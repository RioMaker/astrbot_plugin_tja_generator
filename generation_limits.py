"""Admission is synchronous on AstrBot's event loop. Only successful full sends count."""

import asyncio
import hashlib
import json
import math
import time
from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

from .chart import ChartConfigError
from .generator import InferenceBusyError


@dataclass(frozen=True)
class Limits:
    clip_seconds: int
    cooldown_seconds: int
    max_concurrent: int
    admins: frozenset[str]

    @classmethod
    def from_config(cls, config: Mapping):
        section = config.get("generation", {})
        if not isinstance(section, Mapping):
            section = {}

        def number(key, default, minimum, maximum):
            value = section.get(key)
            return (
                value if type(value) is int and minimum <= value <= maximum else default
            )

        admins = section.get("admin_qq_ids")
        return cls(
            number("clip_seconds", 30, 5, 180),
            number("full_cooldown_minutes", 15, 0, 1440) * 60,
            number("max_concurrent", 1, 1, 8),
            frozenset(
                str(item).strip()
                for item in (admins if isinstance(admins, list) else [])
                if str(item).strip().isascii() and str(item).strip().isdigit()
            ),
        )


@dataclass(frozen=True)
class SongPlan:
    clip_seconds: int | None
    notice: str = ""
    key: str | None = None


class GenerationLimits:
    def __init__(self, data_dir: Path):
        self.active = 0
        self.pending = set()
        self.file = data_dir / "full-song-cooldowns.json"
        self.write_lock = asyncio.Lock()
        self.sent = self._read()

    def _read(self):
        try:
            rows = json.loads(self.file.read_text("utf-8"))
        except (OSError, ValueError):
            return {}
        now = time.time()
        return {
            key: timestamp
            for key, timestamp in (rows.items() if isinstance(rows, dict) else ())
            if type(timestamp) in (int, float) and now - 86400 < timestamp <= now
        }

    @contextmanager
    def slot(self, limits: Limits):
        if self.active >= limits.max_concurrent:
            raise InferenceBusyError(
                f"已达到全局生成上限（{limits.max_concurrent} 个任务），请稍后再试。"
            )
        self.active += 1
        try:
            yield
        finally:
            self.active -= 1

    @contextmanager
    def song(self, event, limits: Limits, *, clip_only: bool):
        if clip_only:
            yield SongPlan(limits.clip_seconds)
            return
        sender = str(event.get_sender_id() or "").strip()
        platform = event.get_platform_name()
        if not sender:
            raise ChartConfigError("无法识别发送者，请重试或指定「片段」。")
        if not limits.cooldown_seconds or (
            platform == "aiocqhttp" and sender in limits.admins
        ):
            yield SongPlan(None)
            return

        # Same account across groups and private messages, distinct across platforms.
        key = hashlib.sha256(f"{platform}:{sender}".encode()).hexdigest()
        last = self.sent.get(key)
        remaining = (
            math.ceil(last + limits.cooldown_seconds - time.time())
            if last is not None
            else 0
        )
        if key in self.pending:
            reason = "你的整首视频仍在生成"
        elif remaining > 0:
            minutes, seconds = divmod(remaining, 60)
            reason = f"整首冷却还剩 {minutes} 分 {seconds:02d} 秒"
        else:
            self.pending.add(key)
            try:
                yield SongPlan(None, key=key)
            finally:
                self.pending.remove(key)
            return
        yield SongPlan(
            limits.clip_seconds,
            f"{reason}，本次自动生成 {limits.clip_seconds} 秒推荐片段。",
        )

    async def complete(self, plan: SongPlan):
        if plan.key is None:
            return
        now = time.time()
        self.sent[plan.key] = now
        async with self.write_lock:
            self.sent = {k: v for k, v in self.sent.items() if v > now - 86400}
            await run_worker(self._write, self.sent.copy())

    def _write(self, rows):
        self.file.parent.mkdir(parents=True, exist_ok=True)
        path = None
        try:
            with NamedTemporaryFile(dir=self.file.parent, delete=False) as tmp:
                path = Path(tmp.name)
                tmp.write(json.dumps(rows).encode())
            path.replace(self.file)
        finally:
            if path is not None:
                path.unlink(missing_ok=True)


async def run_worker(func, /, *args, **kwargs):
    """Do not free a slot or delete input files while a cancelled worker is still running."""
    task = asyncio.create_task(asyncio.to_thread(func, *args, **kwargs))
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        await asyncio.gather(task, return_exceptions=True)
        raise
