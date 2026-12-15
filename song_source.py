"""Anonymous NetEase search and playback, adapted from astrbot_plugin_song/netease.py."""

import asyncio
import json
import re
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urljoin, urlsplit

import aiohttp
import numpy as np

from .audio_analysis import ANALYSIS_SAMPLE_RATE, AudioAnalysisError, decode_mono_pcm
from .chart import MAX_SONG_SECONDS
from .chat_audio import (
    ChatAudio,
    ChatAudioError,
    _sanitize_single_line,
    detect_audio_magic,
)
from .generation_limits import run_worker
from .song_clip import clip_start

API = "https://music.163.com/api/"
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/126.0.0.0 Safari/537.36",
    "Referer": "https://music.163.com/",
}
MAX_BYTES = 40 * 1024 * 1024
_VARIANT = re.compile(
    "翻唱|伴奏|加速|慢速|串烧|片段|现场|cover|remix|live|dj", re.IGNORECASE
)
_CDN = re.compile(r"https?://[a-zA-Z0-9-]+\.music\.126\.net/[!-~]{1,4096}")
_NETWORK_ERRORS = (aiohttp.ClientError, asyncio.TimeoutError, ValueError)


@dataclass(frozen=True)
class Recording:
    id: int
    title: str
    artist: str
    seconds: float
    aliases: tuple[str, ...]


@dataclass(frozen=True)
class SongAudio(ChatAudio):
    pcm: np.ndarray
    start: int
    full: bool
    preview: bool

    @property
    def duration(self):
        return len(self.pcm) / ANALYSIS_SAMPLE_RATE


def _duration(value):
    return value / 1000 if type(value) in (int, float) and 0 < value < 1e9 else 0


def _key(value):
    return re.sub(r"[\W_]", "", value).casefold() or value.strip().casefold()


def ranked(query: str, rows: list) -> list[Recording]:
    songs = {}
    for row in rows:
        if not isinstance(row, dict):
            continue
        name, song_id = row.get("name"), row.get("id")
        if not (
            type(song_id) is int
            and song_id > 0
            and isinstance(name, str)
            and name.strip()
        ):
            continue
        artists = row.get("artists") or row.get("ar") or []
        artist = "、".join(
            a["name"]
            for a in (artists if isinstance(artists, list) else [])
            if isinstance(a, dict) and isinstance(a.get("name"), str)
        )
        aliases = []
        for field in ("transNames", "tns", "alias", "alia", "transName"):
            values = row.get(field)
            if isinstance(values, str):
                values = [values]
            if isinstance(values, list):
                aliases.extend(s for s in values if isinstance(s, str) and s.strip())
        songs[song_id] = Recording(
            song_id,
            name.strip(),
            artist,
            _duration(row.get("duration") or row.get("dt")),
            tuple(aliases),
        )

    wanted = _key(query)

    def score(song):
        artists = {_key(a) for a in song.artist.split("、") if a} | {_key(song.artist)}
        titles = [_key(t) for t in (song.title, *song.aliases)]
        if any(wanted in (t + a, a + t) for t in titles for a in artists if a):
            return 5
        if wanted in titles:
            return 4
        match = max(
            3 if t.startswith(wanted) else 2 if wanted in t else 1 for t in titles
        )
        return match - int(bool(_VARIANT.search(song.title)))

    matches = sorted(songs.values(), key=score, reverse=True)
    # When a title + artist pair matches, trying other artists can spend the
    # user's full-song opportunity on a different recording.
    if matches and score(matches[0]) == 5:
        matches = [song for song in matches if score(song) == 5]
    return matches[:5]


async def _json(session, endpoint, **params):
    async with session.get(
        API + endpoint,
        params=params,
        allow_redirects=False,
        timeout=aiohttp.ClientTimeout(total=6),
    ) as response:
        response.raise_for_status()
        data = bytearray()
        async for chunk in response.content.iter_chunked(65536):
            data.extend(chunk)
            if len(data) > 1024 * 1024:
                raise ValueError("网易云响应过大")
        payload = json.loads(data)
        if not isinstance(payload, dict):
            raise ValueError("网易云响应无效")  # noqa: TRY004 - malformed JSON value
        return payload


async def _lyrics(session, song):
    try:
        payload = await _json(session, "song/lyric", id=song.id, lv=1, kv=1, tv=-1)
    except _NETWORK_ERRORS:
        return ""
    lrc = payload.get("lrc")
    text = lrc.get("lyric") if isinstance(lrc, dict) else None
    return text if isinstance(text, str) else ""


async def _download(session, url, directory, size):
    path = directory / "recording.bin"
    for _ in range(4):
        if not isinstance(url, str) or not _CDN.fullmatch(url):
            raise ValueError("非网易云音乐 CDN 链接")
        url = urlsplit(url)._replace(scheme="https").geturl()
        async with session.get(url, allow_redirects=False) as response:
            if response.status in (301, 302, 303, 307, 308):
                url = urljoin(url, response.headers.get("Location", ""))
                continue
            if response.status != 200 or (response.content_length or 0) > MAX_BYTES:
                raise ValueError("音源不可用或超出 40 MiB")
            total = 0
            with path.open("wb") as stream:
                async for chunk in response.content.iter_chunked(128 * 1024):
                    total += len(chunk)
                    if total > MAX_BYTES:
                        raise ValueError("音源超出 40 MiB")
                    await run_worker(stream.write, chunk)
            if not total or (type(size) is int and size > 0 and size != total):
                raise ValueError("音源文件不完整")
            with path.open("rb") as stream:
                ext = detect_audio_magic(stream.read(64))
            if ext not in {"wav", "ogg", "mp3", "flac", "m4a", "aac"}:
                raise ValueError("音源格式不可用")
            return path.replace(path.with_suffix("." + ext))
    raise ValueError("音频重定向过多")


def _decode(path):
    pcm, truncated = decode_mono_pcm(path, max_seconds=MAX_SONG_SECONDS)
    if (
        len(pcm) < ANALYSIS_SAMPLE_RATE
        or not np.isfinite(pcm).all()
        or np.max(np.abs(pcm)) < 1e-5
    ):
        raise ValueError("音源过短或静音")
    return pcm, truncated


async def _resolve(session, query, directory, clip_seconds):
    try:
        payload = await _json(session, "search/get", s=query, type=1, limit=8)
    except _NETWORK_ERRORS as exc:
        raise ChatAudioError("网易云搜索暂时不可用，请稍后重试。") from exc
    result = payload.get("result")
    rows = result.get("songs") if isinstance(result, dict) else None
    candidates = ranked(query, rows if isinstance(rows, list) else [])
    if not candidates:
        raise ChatAudioError("网易云没有搜到这首歌，请检查歌名或在歌名后加上歌手名。")

    previews = []
    too_long = False

    async def read(song, row, *, preview):
        path = await _download(session, row["url"], directory, row.get("size"))
        pcm, truncated = await run_worker(_decode, path)
        total = len(pcm) / ANALYSIS_SAMPLE_RATE
        start = 0
        if not preview:
            expected = max(song.seconds, _duration(row.get("time")))
            if not truncated and expected and total + 2 < expected:
                raise ValueError("音源时长不足")
            if clip_seconds is None and (truncated or not expected):
                raise ValueError("无法确认完整音源")
            if clip_seconds and total > clip_seconds:
                lyrics = await _lyrics(session, song)
                start = await run_worker(clip_start, pcm, clip_seconds, lyrics)
        if clip_seconds:
            first = start * ANALYSIS_SAMPLE_RATE
            pcm = pcm[first : first + clip_seconds * ANALYSIS_SAMPLE_RATE].copy()
        label = _sanitize_single_line(
            f"{song.title} - {song.artist}" if song.artist else song.title
        )
        return SongAudio(
            path,
            path.name,
            label[:96] or "网易云音乐",
            "song",
            pcm,
            start,
            clip_seconds is None,
            preview,
        )

    for song in candidates:
        try:
            payload = await _json(
                session, "song/enhance/player/url", ids=f"[{song.id}]", br=320000
            )
            data = payload.get("data")
            row = data[0] if isinstance(data, list) and data else None
            if (
                not isinstance(row, dict)
                or row.get("id") != song.id
                or not row.get("url")
            ):
                continue
            if row.get("freeTrialInfo") not in (None, "null"):
                previews.append((song, row))
                continue
            if (
                clip_seconds is None
                and max(song.seconds, _duration(row.get("time"))) > MAX_SONG_SECONDS
            ):
                too_long = True
                continue
            return await read(song, row, preview=False)
        except (*_NETWORK_ERRORS, AudioAnalysisError):
            continue
    if clip_seconds:
        for song, row in previews:
            try:
                return await read(song, row, preview=True)
            except (*_NETWORK_ERRORS, AudioAnalysisError):
                continue
    if too_long:
        raise ChatAudioError(
            f"整首超过 {MAX_SONG_SECONDS // 60} 分钟，请在歌名后加「片段」。"
        )
    if previews and not clip_seconds:
        raise ChatAudioError(
            "网易云仅提供试听，未消耗整首冷却。可在歌名后加「片段」试用试听音源。"
        )
    raise ChatAudioError(
        "未找到可用的网易云音源（可能需要会员）。可在歌名后加上歌手名，或直接引用音频发 /tja。"
    )


async def fetch_song(
    query: str, directory: Path, clip_seconds: int | None
) -> SongAudio:
    timeout = aiohttp.ClientTimeout(total=30, connect=6, sock_read=12)
    try:
        async with aiohttp.ClientSession(timeout=timeout, headers=HEADERS) as session:
            return await asyncio.wait_for(
                _resolve(session, query, directory, clip_seconds), 60
            )
    except asyncio.TimeoutError as exc:  # noqa: UP041 - also support Python 3.10
        raise ChatAudioError("网易云音源获取超时，请稍后再试。") from exc
