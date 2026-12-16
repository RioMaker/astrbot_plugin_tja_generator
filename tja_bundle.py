"""Read a single chart and soundtrack from an untrusted, temporary song pack.

Run in a short-lived worker. Member names are lookup keys, never output paths.
"""

import json
import re
import stat
import sys
import tarfile
import unicodedata
import zipfile
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from pathlib import Path, PurePosixPath

MIB = 1024 * 1024
MAX_FILES = 512
MAX_EXPANDED = 128 * MIB
MAX_CHART = 2 * MIB
MAX_AUDIO = 50 * MIB
ARCHIVES = (
    ".zip",
    ".7z",
    ".rar",
    ".tar",
    ".tar.gz",
    ".tgz",
    ".tar.bz2",
    ".tbz2",
    ".tar.xz",
    ".txz",
)
MUSIC = (".ogg", ".mp3")


class PackError(ValueError):
    pass


def _decode(raw: bytes) -> str:
    # GBK ideographs can also decode as a run of half-width Shift-JIS kana.
    fallback = None
    for encoding in ("utf-8-sig", "cp932", "gb18030"):
        try:
            text = raw.decode(encoding)
        except UnicodeError:
            continue
        if encoding == "cp932" and re.search(r"[\uff61-\uff9f\ue000-\uf8ff]", text):
            fallback = text
            continue
        return text
    if fallback is not None:
        return fallback
    raise PackError("无法读取 TJA 文本，请将谱面另存为 UTF-8。")


def decode_chart(raw: bytes) -> str:
    if not 0 < len(raw) <= MAX_CHART:
        raise PackError("TJA 文件为空或超过 2 MiB。")
    return _decode(raw)


def _path(name: str) -> PurePosixPath:
    name = unicodedata.normalize("NFC", name.replace("\\", "/"))
    path = PurePosixPath(name)
    if (
        len(name) > 1024
        or path.is_absolute()
        or ".." in path.parts
        or ":" in name
        or any(ord(c) < 32 for c in name)
    ):
        raise PackError("谱包内的文件路径无效，请使用包内相对路径。")
    return path


@dataclass
class Entry:
    path: PurePosixPath
    size: int
    read: Callable[[], bytes]

    def contents(self, limit: int) -> bytes:
        if not 0 < self.size <= limit:
            raise PackError("文件为空或过大，TJA 限 2 MiB，配乐限 50 MiB。")
        data = self.read()
        if len(data) != self.size:
            raise PackError("谱包文件不完整，请重新打包。")
        return data


def _match(chart: Entry, text: str, songs: list[Entry]) -> Entry:
    wave = re.search(r"(?im)^[ \t]*WAVE[ \t]*:([^\r\n]*)", text)
    name = wave[1].split("//", 1)[0].strip().strip('"') if wave else ""
    ref = _path(name) if name else PurePosixPath(chart.path.stem)
    relative = chart.path.parent / ref
    for key, target in (
        (lambda p: str(p), str(relative)),
        (lambda p: str(p), str(ref)),
        (lambda p: p.name, ref.name),
        (
            lambda p: str(p.with_suffix("")),
            str(relative.with_suffix("")) if name else str(relative),
        ),
        (lambda p: p.stem, ref.stem if name else ref.name),
    ):
        matches = [s for s in songs if key(s.path).casefold() == target.casefold()]
        if len(matches) == 1:
            return matches[0]
    nearby = [s for s in songs if s.path.parent == chart.path.parent]
    if len(nearby) == 1 and not name:
        return nearby[0]
    if len(songs) == 1:
        return songs[0]
    raise PackError("无法确定对应配乐，请把 OGG/MP3 放在谱面旁并核对 WAVE 文件名。")


def _select(entries, folder: Path, index: int) -> dict:
    charts, songs = [], []
    total = 0
    seen = set()
    for i, entry in enumerate(entries, 1):
        total += entry.size
        if i > MAX_FILES or entry.size < 0 or total > MAX_EXPANDED:
            raise PackError("谱包过大，最多 512 个条目，解压总大小不得超过 128 MiB。")
        path = entry.path
        ext = path.suffix.lower()
        if "__MACOSX" in path.parts or path.name.startswith("._"):
            continue
        if ext not in (".tja", *MUSIC):
            continue
        if str(path).casefold() in seen:
            raise PackError("谱包内有重名文件，请去重后重新打包。")
        seen.add(str(path).casefold())
        (charts if ext == ".tja" else songs).append(entry)
    if not charts:
        raise PackError("压缩包里没有找到 .tja 谱面。")
    if not songs:
        raise PackError("压缩包里没有找到 .ogg 或 .mp3 配乐。")
    charts.sort(key=lambda item: str(item.path).casefold())
    if not 1 <= index <= len(charts):
        raise PackError(
            f"谱包内有 {len(charts)} 份 TJA，请引用原包发送 /tja #1 等有效编号。"
        )
    chart = charts[index - 1]
    raw = chart.contents(MAX_CHART)
    song = _match(chart, decode_chart(raw), songs)
    ext = song.path.suffix.lower()
    (folder / "selected.tja").write_bytes(raw)
    (folder / ("music" + ext)).write_bytes(song.contents(MAX_AUDIO))
    return {"chart": chart.path.name, "audio": song.path.name, "count": len(charts)}


def _zip_entries(archive):
    for member in archive.infolist():
        name = member.filename
        if not (member.flag_bits & 0x800) and not name.isascii():
            # Older Chinese and Japanese ZIP tools omit the UTF-8 flag.
            try:
                name = _decode(name.encode("cp437"))
            except (UnicodeError, PackError):
                name = member.filename
        path = _path(name)
        mode = stat.S_IFMT(member.external_attr >> 16)
        if mode not in (0, stat.S_IFREG, stat.S_IFDIR) or member.flag_bits & 1:
            raise PackError("不支持含链接、特殊文件或密码的 ZIP，请重新打包。")
        if not member.is_dir():
            yield Entry(path, member.file_size, partial(archive.read, member))


def _tar_entries(archive):
    def read(member):
        with archive.extractfile(member) as stream:
            return stream.read(member.size + 1)

    for i, member in enumerate(archive, 1):
        path = _path(member.name)
        if i > MAX_FILES or member.offset_data + member.size > MAX_EXPANDED:
            raise PackError("TAR 谱包超过 512 个条目或解压后超过 128 MiB。")
        if member.isdir():
            continue
        if not member.isfile() or member.issparse():
            raise PackError("TAR 谱包不能包含链接或特殊文件。")
        yield Entry(path, member.size, partial(read, member))


def _native_pack(path: Path, index: int) -> dict:
    try:
        import pybit7z as seven
    except (ImportError, OSError) as exc:
        raise PackError("当前环境缺少 7z/RAR 解压组件，请改发 ZIP。") from exc
    raw = path.read_bytes()
    if raw.startswith(b"7z\xbc\xaf'\x1c"):
        fmt = seven.FormatSevenZip
    elif raw.startswith(b"Rar!\x1a\x07\x01\x00"):
        fmt = seven.FormatRar5
    elif raw.startswith(b"Rar!\x1a\x07\x00"):
        fmt = seven.FormatRar
    else:
        raise PackError("7z 或 RAR 压缩包格式无效。")
    with seven.lib7zip_context(large_page_mode=False) as library:
        reader = seven.BitArchiveReader(library, raw, fmt)
        if reader.items_count() > MAX_FILES or reader.is_multi_volume():
            raise PackError("请发送单卷谱包，最多 512 个条目。")
        entries = []
        for member in reader.items():
            key = _path(member.path())
            links = (seven.BitProperty.SymLink, seven.BitProperty.HardLink)
            if (
                member.is_encrypted()
                or member.attributes() & 0x400
                or stat.S_ISLNK(member.attributes() >> 16)
                or any(link in member.item_properties() for link in links)
            ):
                raise PackError("不支持带密码或链接的谱包。")
            if not member.is_dir():
                entries.append(
                    Entry(
                        key, member.size(), partial(reader.extract_to, member.index())
                    )
                )
        return _select(entries, path.parent, index)


def unpack(path: Path, index: int) -> dict:
    if path.stat().st_size > MAX_AUDIO:
        raise PackError("压缩包不得超过 50 MiB。")
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as archive:
            if len(archive.infolist()) > MAX_FILES:
                raise PackError("ZIP 谱包最多 512 个条目。")
            return _select(_zip_entries(archive), path.parent, index)
    if path.suffix in (".7z", ".rar"):
        return _native_pack(path, index)
    with tarfile.open(path, mode="r:*") as archive:
        return _select(_tar_entries(archive), path.parent, index)


if __name__ == "__main__":
    try:
        if sys.platform.startswith("linux"):
            import resource

            for limit, maximum in (
                (resource.RLIMIT_AS, 512 * MIB),
                (resource.RLIMIT_CPU, 15),
            ):
                soft, hard = resource.getrlimit(limit)
                if soft == resource.RLIM_INFINITY or soft > maximum:
                    resource.setrlimit(limit, (maximum, hard))
        result = unpack(Path(sys.argv[1]), int(sys.argv[2]))
    except PackError as exc:
        result = {"error": str(exc)}
    except Exception:  # noqa: BLE001 - do not send native errors or local paths to chat
        result = {"error": "无法读取谱包，请确认文件完整、未加密且没有分卷。"}
    print(json.dumps(result))
