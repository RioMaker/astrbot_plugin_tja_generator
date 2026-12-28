import asyncio
import base64
import copy
import math
import sys
import tempfile
import types
import unittest
import wave
from importlib import import_module
from pathlib import Path
from shutil import which
from threading import Event
from unittest.mock import AsyncMock, patch

import numpy as np
from test_chart import SCHEMA, defaults
from test_first8 import ROOT

chat_audio = import_module(f"{ROOT.name}.chat_audio")


def _write_test_wav(
    path: Path,
    *,
    duration: float = 14.0,
    bpm: float = 180.0,
    sr: int = 16000,
    pulses_per_beat: int = 2,
) -> Path:
    beat_sec = 60.0 / bpm
    n = round(duration * sr)
    pcm = np.zeros(n, dtype=np.float32)
    total_beats = int(duration / beat_sec)
    rng = np.random.default_rng(11)
    for beat in range(total_beats):
        # Quiet first half, intense second half so bar pressures vary.
        amp = 0.14 if beat < total_beats // 2 else 0.85
        sub_count = 1 if beat < total_beats // 2 else pulses_per_beat
        for sub in range(sub_count):
            start = round((0.3 + (beat + sub / sub_count) * beat_sec) * sr)
            if start >= n:
                continue
            length = min(int(sr * 0.05), n - start)
            t = np.arange(length) / sr
            sig = np.sin(2 * math.pi * (180 if sub_count == 1 else 320) * t)
            if sub_count > 1:
                sig = sig + 0.5 * rng.standard_normal(length)
            pcm[start : start + length] += (amp * sig * np.exp(-t * 45)).astype(
                np.float32
            )
    pcm = np.clip(pcm, -1.0, 1.0)
    with wave.open(str(path), "wb") as handle:
        handle.setparams((1, 2, sr, 0, "NONE", "not compressed"))
        handle.writeframes(np.rint(pcm * 32767).astype("<i2").tobytes())
    return path


class Plain:
    type = "Plain"

    def __init__(self, text: str):
        self.text = text


class Record:
    type = "Record"

    def __init__(
        self,
        file: str = "",
        url: str = "",
        path: str = "",
        converted: Path | None = None,
    ):
        self.file = file
        self.url = url
        self.path = path
        self._converted = converted

    async def convert_to_file_path(self) -> str:
        if self._converted is None:
            raise OSError("unavailable")
        return str(self._converted)


class File:
    type = "File"

    def __init__(
        self, name: str, file: str = "", url: str = "", resolved: Path | None = None
    ):
        self.name = name
        self.file_ = file
        self.url = url
        self._resolved = resolved

    async def get_file(self) -> str:
        if self._resolved is None:
            raise OSError("unavailable")
        return str(self._resolved)


class Reply:
    type = "Reply"

    def __init__(self, id: str = "100", chain=None, sender_nickname: str = ""):
        self.id = id
        self.chain = list(chain or [])
        self.sender_nickname = sender_nickname


class Image:
    type = "Image"

    @classmethod
    def fromBytes(cls, data: bytes):
        image = cls()
        image.data = data
        return image


class Video:
    type = "Video"

    def __init__(self, file: str, path: str = ""):
        self.file = file
        self.path = path

    @classmethod
    def fromFileSystem(cls, path: str):
        p = Path(path).resolve()
        return cls(file=p.as_uri(), path=str(p))

    @classmethod
    def fromBase64(cls, data: str):
        return cls(file=f"base64://{data}")


_Plain = Plain
_Record = Record
_File = File
_Reply = Reply
_Video = Video


class _MessageChain:
    def __init__(self, chain=None):
        self.chain = list(chain or [])


class _FakeConfig(dict):
    def __init__(self, data, schema):
        super().__init__(data)
        self.schema = schema

    def save_config(self):
        pass


class _FakeContext:
    def __init__(self):
        self.registered_web_apis = []

    def register_web_api(self, route, handler, methods, desc):
        self.registered_web_apis.append((route, handler, methods, desc))


class _FakeEvent:
    def __init__(
        self,
        message_str: str,
        chain=None,
        *,
        group_id: str = "123456",
        bot=None,
        raw_message=None,
        send_side_effect=None,
    ):
        self.message_str = message_str
        self._chain = list(chain or [])
        self._group_id = group_id
        self.bot = bot
        self.message_obj = types.SimpleNamespace(
            message=self._chain,
            raw_message=raw_message or {},
        )
        self.stopped = False
        self.sent: list = []
        self._send_side_effect = send_side_effect

    def get_messages(self):
        return self._chain

    def get_group_id(self):
        return self._group_id

    def get_self_id(self):
        return "999999"

    def stop_event(self):
        self.stopped = True

    def plain_result(self, text: str):
        return _MessageChain([_Plain(text)])

    def chain_result(self, items):
        return _MessageChain(items)

    async def send(self, message):
        if self._send_side_effect is not None:
            result = self._send_side_effect(message)
            if isinstance(result, Exception):
                raise result
        self.sent.append(message)


def _install_astrbot_stubs(data_dir: Path):
    """Install minimal astrbot.* stubs for testing main.TjaGenerator without AstrBot installed."""
    saved = {
        name: sys.modules.get(name)
        for name in list(sys.modules)
        if name == "astrbot" or name.startswith("astrbot.")
    }

    astrbot_pkg = types.ModuleType("astrbot")
    api_mod = types.ModuleType("astrbot.api")
    api_mod.AstrBotConfig = _FakeConfig
    api_mod.logger = types.SimpleNamespace(
        info=lambda *a, **k: None,
        warning=lambda *a, **k: None,
        exception=lambda *a, **k: None,
        error=lambda *a, **k: None,
        debug=lambda *a, **k: None,
    )

    comp_mod = types.ModuleType("astrbot.api.message_components")
    comp_mod.Plain = _Plain
    comp_mod.Record = _Record
    comp_mod.File = _File
    comp_mod.Reply = _Reply
    comp_mod.Image = Image
    comp_mod.Video = _Video

    event_mod = types.ModuleType("astrbot.api.event")
    event_mod.AstrMessageEvent = _FakeEvent
    event_mod.MessageChain = _MessageChain

    class _Filter:
        @staticmethod
        def command(*args, **kwargs):
            def decorator(fn):
                return fn

            return decorator

    event_mod.filter = _Filter

    star_mod = types.ModuleType("astrbot.api.star")

    class _Star:
        def __init__(self, context):
            self.context = context

    class _StarTools:
        @staticmethod
        def get_data_dir(_name):
            return data_dir

    star_mod.Context = _FakeContext
    star_mod.Star = _Star
    star_mod.StarTools = _StarTools

    web_mod = types.ModuleType("astrbot.api.web")
    web_mod.PluginUploadFile = object
    web_mod.error_response = lambda msg, status_code=400: {
        "error": msg,
        "status": status_code,
    }
    web_mod.json_response = lambda data, headers=None: data
    web_mod.request = types.SimpleNamespace(query={}, method="GET")
    web_mod.stream_response = lambda *a, **k: None

    sys.modules["astrbot"] = astrbot_pkg
    sys.modules["astrbot.api"] = api_mod
    sys.modules["astrbot.api.message_components"] = comp_mod
    sys.modules["astrbot.api.event"] = event_mod
    sys.modules["astrbot.api.star"] = star_mod
    sys.modules["astrbot.api.web"] = web_mod
    return saved


def _restore_astrbot_stubs(saved):
    for name in list(sys.modules):
        if (
            name == "astrbot"
            or name.startswith("astrbot.")
            or name == f"{ROOT.name}.main"
        ):
            sys.modules.pop(name, None)
    for name, mod in saved.items():
        if mod is not None:
            sys.modules[name] = mod


class CommandParserTests(unittest.TestCase):
    def test_audio_specialist_shortcuts_match_explicit_options(self):
        for args, name in (
            ("10 滚奏", "滚奏"),
            ("10 超车", "超车"),
            ("滚奏", "滚奏"),
            ("超车 9.5 里 【16，24】", "超车"),
            ("10 里 滚奏 【16，32】 偏复合", "滚奏"),
        ):
            with self.subTest(args=args):
                short = chat_audio.parse_tja_command(args, has_audio=True)
                full = chat_audio.parse_tja_command(
                    args.replace(name, f"模型={name}"), has_audio=True
                )
                self.assertEqual(short, full)
                self.assertEqual(short.specialist, name)

        for args in ("10 滚奏 超车", "滚奏 模型=滚奏", "model=C1 滚奏"):
            with (
                self.subTest(args=args),
                self.assertRaisesRegex(chat_audio.CommandUsageError, "模型参数重复"),
            ):
                chat_audio.parse_tja_command(args, has_audio=True)
        for args in (
            "10 滚奏 【16】",
            "超车 【32】",
            "10 C1",
            "10 滚奏版",
            "歌名=滚奏",
        ):
            with (
                self.subTest(args=args),
                self.assertRaises(chat_audio.CommandUsageError),
            ):
                chat_audio.parse_tja_command(args, has_audio=True)

    def test_audio_shortcuts_leave_titles_and_song_queries_intact(self):
        spec = chat_audio.parse_tja_command('10 title="滚奏 超车"', has_audio=True)
        self.assertEqual(spec.custom_title, "滚奏 超车")
        self.assertIsNone(spec.specialist)
        for title in ("滚奏", "超车", "夏祭り 滚奏"):
            with self.subTest(title=title):
                spec = chat_audio.parse_tja_command(title, has_audio=False)
                self.assertEqual(spec.song_query, title)
                self.assertIsNone(spec.specialist)

    def test_model_is_an_explicit_request_only_allowlist(self):
        for audio, args in (
            (False, "180 9.5 模型=滚奏 【32】"),
            (True, "model=滚奏 9.5 【16，32】"),
            (False, '180 9.5 【32】 模型＝S1 title="model=R1"'),
            (True, "9.5 里 MODEL=s1 【16，32】 偏复合"),
            (False, "180 9.5 模型=雨燕 【32】"),
            (True, "model=Swift32 9.5 【16，32】"),
        ):
            spec = chat_audio.parse_tja_command(args, has_audio=audio)
            self.assertEqual(spec.specialist, "滚奏")
            self.assertIn(32, spec.allowed_subdivisions)
            self.assertEqual(spec.base_subdivisions, (16,))
        for args, audio in (
            ("180 model=超车", False),
            ("180 模型=C1", False),
            ("9.5 model=c1 【16，24】", True),
            ("模型=超车", True),
        ):
            spec = chat_audio.parse_tja_command(args, has_audio=audio)
            self.assertEqual(spec.specialist, "超车")
        self.assertIsNone(
            chat_audio.parse_tja_command("title=模型=滚奏", has_audio=True).specialist
        )
        for item in (
            "滚奏1",
            "超车2",
            "超车 模型=滚奏",
            "R99",
            "S",
            "S01",
            "S2",
            "C",
            "C2",
            "C01",
            "C1 【32】",
            "C1 模型=S1",
            "../S1",
            "audio8",
            "first8",
            "main",
            "../swift32",
            "",
            "S1 model=swift32",
            "S1 【16，24】",
            "雨燕 【16，24】",
        ):
            with (
                self.subTest(model=item),
                self.assertRaises(chat_audio.CommandUsageError),
            ):
                chat_audio.parse_tja_command("模型=" + item, has_audio=True)

    def test_can_request_specific_audio8_release_versions(self):
        for has_audio, args, expected in (
            (True, "模型=R10", "audio8-r10"),
            (True, "9.5 r10", "audio8-r10"),
            (False, "夏祭り 片段 模型=R10", "audio8-r10"),
            (False, "夏祭り 版本=R10", "audio8-r10"),
            (True, "模型=R9", "audio8-r9"),
            (True, "model=r9", "audio8-r9"),
            (True, "版本=R9", "audio8-r9"),
            (True, "9.5 R9", "audio8-r9"),
            (False, "夏祭り R9", "audio8-r9"),
            (False, "夏祭り 9.5 模型=R1", "audio8-r1"),
            (True, "版本=r2 9.0", "audio8-r2"),
            (True, "9.5 R4-GRU", "audio8-r4-gru"),
            (True, "9.5 model=audio8-r7-d", "audio8-r7-d"),
            (False, "夏祭り 片段 R8", "audio8-r8"),
        ):
            with self.subTest(args=args):
                spec = chat_audio.parse_tja_command(args, has_audio=has_audio)
                self.assertEqual(spec.audio_version, expected)
                self.assertIsNone(spec.specialist)

        combo = chat_audio.parse_tja_command("9.5 R9 超车", has_audio=True)
        self.assertEqual(combo.audio_version, "audio8-r9")
        self.assertEqual(combo.specialist, "超车")

        for bad in (
            (False, "180 9.5 模型=R10"),
            (True, "R9 R10"),
            (True, "R10 【12，24】"),
            (False, "180 9.5 模型=R9"),
            (False, "180 9.5 版本=R1"),
            (True, "9.5 模型=R9 版本=R2"),
            (True, "9.5 R1 R9"),
            (True, "10 模型=R9 模型=里魔宵月"),
            (True, "9.5 版本=超车"),
        ):
            with (
                self.subTest(bad=bad),
                self.assertRaises(chat_audio.CommandUsageError),
            ):
                chat_audio.parse_tja_command(bad[1], has_audio=bad[0])

    def test_specialist_errors_use_only_public_names(self):
        for args, hint in (
            ("【32】", "模型=滚奏"),
            ("模型=超车 【32】", "模型=滚奏"),
            ("模型=S1 【16】", "「滚奏」"),
            ("模型=未知", "滚奏、超车"),
            ("【21】", "「滚奏」"),
        ):
            with self.subTest(args=args):
                with self.assertRaises(chat_audio.CommandUsageError) as caught:
                    chat_audio.parse_tja_command(args, has_audio=True)
                self.assertIn(hint, str(caught.exception))
                self.assertNotRegex(str(caught.exception), r"C1|S1")

    def test_readme_covers_generation_import_and_history(self):
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        for example in (
            "/tja 9 夏祭り",
            "/tja 夏祭り 9",
            "/tja 9 Song 2",
            "/tja 夏祭り 片段",
            "/tja 歌名=180",
            "/tja 9.5 里",
            "/tja 180 9.5 鬼",
            "/tja 10 滚奏",
            "/tja 10 超车",
            "模型=超车",
            "模型=滚奏",
            "/tja 10 模型=里魔宵月",
            "/tja #2 里",
            "不存档",
            "/tjalist 2",
            "/tjatja #1 -txt",
            "/tjar #1",
            "/tja 夏祭り 模型=R9",
            "/tja 夏祭り 片段 模型=R10",
            "省略版本时跟随管理员设置",
            "R2～R10",
            "R4～R10",
        ):
            with self.subTest(example=example):
                self.assertIn(example, readme)

    def test_style_and_temperature_are_audio_only(self):
        for token, style in (
            ("偏体力", "stamina"),
            ("偏复合", "complex"),
            ("均衡", "balanced"),
        ):
            spec = chat_audio.parse_tja_command(
                f"9.0 里 {token} 温度=0.75", has_audio=True
            )
            self.assertEqual(
                (spec.style, spec.temperature, spec.course), (style, 0.75, "Edit")
            )
        for text in (
            "复合 体力",
            "均衡 均衡",
            "temp=0.5 温度=1",
            "温度=NaN",
            "温度=0",
            "temp=2.1",
        ):
            with (
                self.subTest(text=text),
                self.assertRaises(chat_audio.CommandUsageError),
            ):
                chat_audio.parse_tja_command(text, has_audio=True)
        with self.assertRaises(chat_audio.CommandUsageError):
            chat_audio.parse_tja_command("180 复合", has_audio=False)

    def test_parses_bpm_rating_and_course_variants(self):
        spec = chat_audio.parse_tja_command("180", has_audio=False)
        self.assertEqual(
            (spec.bpm, spec.level, spec.difficulty_constant, spec.course),
            (180.0, None, None, None),
        )

        spec = chat_audio.parse_tja_command("【180.5】", has_audio=False)
        self.assertEqual(spec.bpm, 180.5)

        spec = chat_audio.parse_tja_command("180 8.5", has_audio=False)
        self.assertEqual(
            (spec.bpm, spec.level, spec.difficulty_constant), (180.0, 8, 8.5)
        )

        spec = chat_audio.parse_tja_command("180 10.8 里", has_audio=False)
        self.assertEqual(
            (spec.bpm, spec.level, spec.difficulty_constant, spec.course),
            (180.0, 10, 10.8, "Edit"),
        )

        spec = chat_audio.parse_tja_command("180 11.1 鬼", has_audio=False)
        self.assertEqual(
            (spec.bpm, spec.level, spec.difficulty_constant, spec.course),
            (180.0, 10, 11.1, "Oni"),
        )

        spec = chat_audio.parse_tja_command("180 ★7", has_audio=False)
        self.assertEqual(
            (spec.bpm, spec.level, spec.difficulty_constant), (180.0, 7, 7.0)
        )

        spec = chat_audio.parse_tja_command("180 7.9星", has_audio=False)
        self.assertEqual(
            (spec.bpm, spec.level, spec.difficulty_constant), (180.0, 7, 7.9)
        )

        spec = chat_audio.parse_tja_command("180 1", has_audio=False)
        self.assertEqual(
            (spec.bpm, spec.level, spec.difficulty_constant), (180.0, 1, 2.0)
        )

    def test_parses_audio_auto_bpm_and_rejects_invalid_inputs(self):
        spec = chat_audio.parse_tja_command("", has_audio=True)
        self.assertIsNone(spec.bpm)
        self.assertIsNone(spec.level)

        spec = chat_audio.parse_tja_command("8.7 里", has_audio=True)
        self.assertEqual(
            (spec.bpm, spec.level, spec.difficulty_constant, spec.course),
            (None, 8, 8.7, "Edit"),
        )

        # Quoted audio requires no BPM; supports note limits and title/tittle custom titles.
        spec = chat_audio.parse_tja_command("8.0 【16，24】", has_audio=True)
        self.assertEqual(spec.bpm, None)
        self.assertEqual((spec.level, spec.difficulty_constant), (8, 8.0))
        self.assertEqual(spec.allowed_subdivisions, (16, 24))
        self.assertIsNone(spec.custom_title)

        spec = chat_audio.parse_tja_command(
            '9.5 里 [12, 16] tittle="夏祭 2026"', has_audio=True
        )
        self.assertEqual(spec.bpm, None)
        self.assertEqual(
            (spec.level, spec.difficulty_constant, spec.course), (9, 9.5, "Edit")
        )
        self.assertEqual(spec.allowed_subdivisions, (12, 16))
        self.assertEqual(spec.custom_title, "夏祭 2026")

        spec = chat_audio.parse_tja_command(
            "180 8.0 【16，24】 title=千本樱", has_audio=False
        )
        self.assertEqual(
            (
                spec.bpm,
                spec.level,
                spec.difficulty_constant,
                spec.allowed_subdivisions,
                spec.custom_title,
            ),
            (180.0, 8, 8.0, (16, 24), "千本樱"),
        )

        for bad, has_audio in (
            ("", False),
            ("119", False),
            ("241", False),
            ("180 12", False),
            ("180 0.5", False),
            ("180 未知词", False),
            ("8.0 【32】", True),
            ("8.0 【】", True),
        ):
            with (
                self.subTest(bad=bad, has_audio=has_audio),
                self.assertRaises(chat_audio.CommandUsageError),
            ):
                chat_audio.parse_tja_command(bad, has_audio=has_audio)

    def test_extract_command_args(self):
        self.assertEqual(chat_audio.extract_command_args("/tja 180 8.5"), "180 8.5")
        self.assertEqual(chat_audio.extract_command_args("/TJA 180"), "180")
        self.assertEqual(chat_audio.extract_command_args("／tja"), "")


class ChatAudioExtractionTests(unittest.TestCase):
    def test_extracts_quoted_record_via_component_converter(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            src = _write_test_wav(root / "voice.wav", duration=2.0)
            work = root / "work"
            work.mkdir()
            event = _FakeEvent(
                "/tja 180",
                chain=[
                    _Reply(
                        id="10",
                        chain=[_Record(file="abc.amr", converted=src)],
                        sender_nickname="咚酱",
                    )
                ],
            )
            extracted = asyncio.run(chat_audio.extract_chat_audio(event, work))
            self.assertIsNotNone(extracted)
            assert extracted is not None
            self.assertEqual(extracted.source_kind, "record")
            self.assertEqual(extracted.title_hint, "咚酱的语音")
            self.assertTrue(extracted.path.is_file())

    def test_extracts_quoted_record_via_remote_napcat_get_msg_and_get_record_base64(
        self,
    ):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            src = _write_test_wav(root / "voice.wav", duration=2.0)
            b64 = base64.b64encode(src.read_bytes()).decode("ascii")
            work = root / "work"
            work.mkdir()

            async def call_action(action, **params):
                if action == "get_msg":
                    return {
                        "sender": {"card": "鼓手小明"},
                        "message": [
                            {
                                "type": "record",
                                "data": {
                                    "file": "opaque_voice.amr",
                                    "file_id": "fid_1",
                                },
                            }
                        ],
                    }
                if action == "get_record" and params.get("out_format") == "wav":
                    return {"base64": f"base64://{b64}"}
                return None

            bot = types.SimpleNamespace(call_action=AsyncMock(side_effect=call_action))
            event = _FakeEvent("/tja 180", chain=[_Reply(id="2026", chain=[])], bot=bot)
            extracted = asyncio.run(chat_audio.extract_chat_audio(event, work))
            self.assertIsNotNone(extracted)
            assert extracted is not None
            self.assertEqual(extracted.source_kind, "record")
            self.assertEqual(extracted.title_hint, "鼓手小明的语音")
            self.assertTrue(extracted.path.is_file())

    def test_extracts_quoted_group_audio_file_and_rejects_non_audio_file(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            src = _write_test_wav(root / "夏祭.wav", duration=2.0)
            b64 = base64.b64encode(src.read_bytes()).decode("ascii")
            work = root / "work"
            work.mkdir()

            async def call_action(action, **params):
                if action == "get_msg":
                    return {
                        "message": [
                            {
                                "type": "file",
                                "data": {
                                    "name": "夏祭.wav",
                                    "file_id": "f_song",
                                    "busid": 102,
                                },
                            }
                        ],
                    }
                if action == "get_file" and params.get("file_id") == "f_song":
                    return {"base64": b64}
                return None

            bot = types.SimpleNamespace(call_action=AsyncMock(side_effect=call_action))
            event = _FakeEvent("/tja 180", chain=[_Reply(id="88", chain=[])], bot=bot)
            extracted = asyncio.run(chat_audio.extract_chat_audio(event, work))
            self.assertIsNotNone(extracted)
            assert extracted is not None
            self.assertEqual(extracted.source_kind, "file")
            self.assertEqual(extracted.title_hint, "夏祭")
            self.assertEqual(extracted.name, "夏祭.wav")

            non_audio_event = _FakeEvent(
                "/tja 180",
                chain=[_Reply(id="89", chain=[_File(name="notes.txt")])],
            )
            with self.assertRaisesRegex(
                chat_audio.ChatAudioError, "不是支持的音频格式"
            ):
                asyncio.run(chat_audio.extract_chat_audio(non_audio_event, work))

    def test_quoted_plain_text_returns_none_and_silk_falls_back_to_get_record(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            work = root / "work"
            work.mkdir()
            text_reply = _FakeEvent(
                "/tja 180", chain=[_Reply(id="1", chain=[_Plain("来一首")])]
            )
            self.assertIsNone(
                asyncio.run(chat_audio.extract_chat_audio(text_reply, work))
            )

            # SILK payload that needs NapCat get_record transcoding fallback when ensure_wav is absent
            silk_file = root / "raw.amr"
            silk_file.write_bytes(b"\x02#!SILK_V3fake_payload_bytes")
            wav_src = _write_test_wav(root / "transcoded.wav", duration=2.0)
            wav_b64 = base64.b64encode(wav_src.read_bytes()).decode("ascii")

            async def call_action(action, **params):
                if action == "get_record" and params.get("out_format") == "wav":
                    return {"base64": wav_b64}
                return None

            bot = types.SimpleNamespace(call_action=AsyncMock(side_effect=call_action))
            silk_event = _FakeEvent(
                "/tja 180",
                chain=[
                    _Reply(
                        id="2",
                        chain=[_Record(file="voice123.amr", converted=silk_file)],
                    )
                ],
                bot=bot,
            )
            extracted = asyncio.run(chat_audio.extract_chat_audio(silk_event, work))
            self.assertIsNotNone(extracted)
            assert extracted is not None
            self.assertTrue(extracted.path.name.endswith(".wav"))


class TjaCommandIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.data_dir = Path(self.temp.name)
        saved = _install_astrbot_stubs(self.data_dir)
        self.addCleanup(_restore_astrbot_stubs, saved)
        self.main_mod = import_module(f"{ROOT.name}.main")
        self.context = _FakeContext()
        cfg = copy.deepcopy(defaults(SCHEMA))
        cfg["chart"]["beats"] = 16
        cfg["chart"]["level"] = 7
        cfg["model"]["seed"] = 17
        self.config = _FakeConfig(cfg, SCHEMA)
        self.plugin = self.main_mod.TjaGenerator(self.context, self.config)

    def test_api_rejects_bad_requests_and_stale_switches_and_unloads(self):
        routes = {
            route.rsplit("/", 1)[-1]: methods
            for route, _, methods, _ in self.context.registered_web_apis
        }
        self.assertEqual((routes["models"], routes["switch"]), (["GET"], ["POST"]))

        def switch(payload):
            with patch.object(
                self.main_mod.request,
                "json",
                AsyncMock(return_value=payload),
                create=True,
            ):
                return asyncio.run(self.plugin.switch_model())

        catalog = asyncio.run(self.plugin.models())
        payload = {"version": "audio8-r3", "expected": catalog["active"]}
        for invalid in (
            None,
            {},
            [],
            {"version": "audio8-r3"},
            dict(payload, version="unknown"),
        ):
            self.assertEqual(switch(invalid)["status"], 400)
        with patch.object(
            self.plugin.model, "_save", side_effect=OSError("private path")
        ):
            failure = switch(payload)
            self.assertEqual(failure["status"], 503)
            self.assertNotIn("private path", failure["error"])
        self.assertEqual(switch(payload)["active"], "audio8-r3")
        self.assertEqual(switch(payload)["status"], 409)
        asyncio.run(self.plugin.terminate())
        self.assertEqual(self.context.registered_web_apis, [])

    def test_chat_override_and_saved_audio_settings(self):
        path = self.data_dir / "music.wav"
        _write_test_wav(path, duration=6.0)
        audio = chat_audio.ChatAudio(path, path.name, "music", "file")
        self.config["model"]["audio_style"] = "stamina"
        self.config["sampling"]["audio_temperature"] = 1.1
        for args, expected in (
            ("9 里 偏复合 temp=0.55", ("complex", 0.55)),
            ("9 里", ("stamina", 1.1)),
        ):
            spec = chat_audio.parse_tja_command(args, has_audio=True)
            chart, options = self.plugin._build_chat_request(spec, audio)
            result = self.plugin.model.generate(chart, options)
            self.assertEqual((result["color_style"], result["temperature"]), expected)

    def test_r4_chat_and_page_share_timing_and_allow_locking(self):
        from test_r4 import SR, changing_rhythm

        pcm, _ = changing_rhythm([150] * 18 + [200] * 14)
        folder = self.data_dir / "files" / "audio_files"
        folder.mkdir(parents=True)
        path = folder / "swing.wav"
        with wave.open(str(path), "wb") as stream:
            stream.setparams((1, 2, SR, 0, "NONE", "not compressed"))
            stream.writeframes(np.rint(pcm * 32767).astype("<i2").tobytes())
        clip = chat_audio.ChatAudio(path, path.name, "swing", "file")
        for bad, quoted in (
            ("大饼=关闭 大饼=强调", True),
            ("大饼=很多", True),
            ("180 大饼=关闭", False),
        ):
            with self.assertRaises(chat_audio.CommandUsageError):
                chat_audio.parse_tja_command(bad, has_audio=quoted)
        spec = chat_audio.parse_tja_command("8.5 大饼=关闭", has_audio=True)
        with self.assertRaisesRegex(chat_audio.ChartConfigError, "R4"):
            self.plugin._build_chat_request(spec, clip)
        self.plugin.model.switch("audio8-r4", "audio8-r2")
        self.config["model"]["audio_big"] = "restrained"
        auto, option = self.plugin._build_chat_request(spec, clip)
        self.assertEqual(option.big_style, "off")
        self.assertGreater(len(set(auto.bar_bpms)), 1)
        self.assertIsNotNone(auto.beat_bpms)
        self.assertEqual(self.plugin.model.generate(auto, option)["big_after"], 0)
        manual, defaults = self.plugin._build_chat_request(
            chat_audio.parse_tja_command("170 8.5", has_audio=True), clip
        )
        self.assertEqual(defaults.big_style, "restrained")
        self.assertEqual(set(manual.bar_bpms), {170})
        self.assertIsNone(manual.beat_bpms)

        for grid, timing in (("auto", "auto"), ("16", "auto"), ("16", "manual")):
            settings = {
                "input_mode": "audio",
                "chart": {"beats": 32, "bpm": 168, "offset": -0.5},
                "audio_files": ["files/audio_files/swing.wav"],
                "model": {
                    "subdivision": grid,
                    "audio_timing": timing,
                    "audio_big": "bold",
                },
            }
            payload = {
                "settings": settings,
                "expected_version": "audio8-r4",
                "render_video": True,
            }
            with (
                patch.object(
                    self.main_mod.request,
                    "json",
                    AsyncMock(return_value=payload),
                    create=True,
                ),
                patch.object(
                    self.main_mod, "render_mp4", return_value=b"mp4"
                ) as render,
            ):
                result = asyncio.run(self.plugin.generate())
            clock = render.call_args.args[0]
            self.assertEqual(result["big_style"], "bold")
            self.assertEqual(result["offset"], clock.offset)
            self.assertAlmostEqual(result["duration"], clock.duration)
            if timing == "auto":
                self.assertEqual(clock.bar_bpms, auto.bar_bpms)
                self.assertEqual(clock.beat_bpms, auto.beat_bpms)
                self.assertIn("#BPMCHANGE", result["tja"])
            else:
                self.assertEqual((clock.bpm, clock.offset), (168, -0.5))
                self.assertIsNone(clock.beat_bpms)
                self.assertNotIn("#BPMCHANGE", result["tja"])
        self.plugin.model.switch("audio8-r2", "audio8-r4")
        with self.assertRaises(self.main_mod.InferenceBusyError):
            self.plugin.model.generate(auto, option)

    def test_page_uses_audio8_with_manual_timing_and_both_grid_modes(self):
        folder = self.data_dir / "files" / "audio_files"
        folder.mkdir(parents=True)
        _write_test_wav(folder / "pulse.wav", duration=6.0)
        settings = {
            "input_mode": "audio",
            "audio_files": ["files/audio_files/pulse.wav"],
            "chart": {"bpm": 180.0, "beats": 13, "offset": -0.3},
        }
        for grid in ("16", "auto"):
            with self.subTest(grid=grid):
                settings["model"] = {"subdivision": grid, "audio_style": "stamina"}
                settings["sampling"] = {"audio_temperature": 1.15}
                with (
                    patch.object(
                        self.main_mod.request,
                        "json",
                        AsyncMock(
                            return_value={"settings": settings, "render_video": True}
                        ),
                        create=True,
                    ),
                    patch.object(
                        self.main_mod, "render_mp4", return_value=b"mp4"
                    ) as render,
                ):
                    result = asyncio.run(self.plugin.generate())
                self.assertEqual(result["model"], "20261212-152124-audio8")
                self.assertEqual(result["model_version"], "audio8-r2")
                self.assertEqual(
                    (result["color_style"], result["temperature"]), ("stamina", 1.15)
                )
                self.assertEqual(
                    render.call_args.args[0].model_version, result["model_version"]
                )
                self.assertEqual(render.call_args.args[0].model_run, result["model"])
                self.assertFalse(render.call_args.kwargs.get("for_chat", False))
                self.assertIn("WAVE:pulse.wav\nOFFSET:-0.3\n", result["tja"])
                self.assertIn("#MEASURE 1/4", result["tja"])
                self.assertGreater(result["hits"], 0)
                self.assertNotIn("bars", result)
        self.assertEqual(self.config["input_mode"], "parameters")

    def test_pinned_test_versions_apply_to_page_and_quoted_audio_without_overrides(
        self,
    ):
        folder = self.data_dir / "files" / "audio_files"
        folder.mkdir(parents=True)
        wav = _write_test_wav(folder / "pulse.wav", duration=6.0)
        settings = {
            "input_mode": "audio",
            "audio_files": ["files/audio_files/pulse.wav"],
            "model": {"subdivision": "auto"},
        }
        for version in ("audio8-r10", "audio8-r9"):
            switch = {
                "version": version,
                "expected": self.plugin.model.audio_release.id,
            }
            with patch.object(
                self.main_mod.request,
                "json",
                AsyncMock(return_value=switch),
                create=True,
            ):
                catalog = asyncio.run(self.plugin.switch_model())
            self.assertEqual(catalog["active"], version)
            self.assertTrue(catalog["pinned"])
            payload = {"settings": settings, "fit_audio": True, "render_video": False}
            with patch.object(
                self.main_mod.request,
                "json",
                AsyncMock(return_value=payload),
                create=True,
            ):
                result = asyncio.run(self.plugin.generate())
            self.assertEqual(result["model_version"], version)
            event = _FakeEvent(
                "/tja 9.5",
                chain=[_Reply(chain=[_Record(file="pulse.wav", converted=wav)])],
            )
            with patch.object(
                self.main_mod, "render_mp4", return_value=b"mp4"
            ) as render:
                self.assertEqual(self._run_command(event), [])
            self.assertEqual(render.call_args.args[0].model_version, version)

    def test_page_checks_and_generates_with_one_time_override(self):
        folder = self.data_dir / "files" / "audio_files"
        folder.mkdir(parents=True)
        _write_test_wav(folder / "pulse.wav", duration=6.0)
        settings = {
            "input_mode": "audio",
            "audio_files": ["files/audio_files/pulse.wav"],
            "chart": {"bpm": 180.0, "beats": 13, "offset": -0.3},
            "model": {"subdivision": "auto", "seed": 17},
        }
        for override, version in (
            ({"audio_version": "audio8-r10", "fit_audio": True}, "audio8-r10"),
            ({}, "audio8-r2"),
        ):
            payload = {"settings": settings, "render_video": False, **override}
            with (
                patch.object(self.main_mod.request, "method", "POST"),
                patch.object(
                    self.main_mod.request,
                    "json",
                    AsyncMock(return_value=payload),
                    create=True,
                ),
            ):
                report = asyncio.run(self.plugin.check())
                self.assertEqual(report["generation_error"], "")
                result = asyncio.run(self.plugin.generate())
            self.assertEqual(result["model_version"], version)
            if not override:
                self.assertIn("#MEASURE 1/4", result["tja"])
            self.assertEqual(self.plugin.model.audio_release.id, "audio8-r2")
            self.assertNotIn("audio_version", self.config)

    def test_page_does_not_fall_back_to_first8_for_invalid_audio(self):
        folder = self.data_dir / "files" / "audio_files"
        folder.mkdir(parents=True)
        (folder / "bad.wav").write_bytes(b"invalid audio")
        settings = {"input_mode": "audio", "audio_files": ["files/audio_files/bad.wav"]}
        with patch.object(
            self.main_mod.request,
            "json",
            AsyncMock(return_value={"settings": settings}),
            create=True,
        ):
            result = asyncio.run(self.plugin.generate())
        self.assertEqual(result["status"], 400)
        self.assertIn("音频", result["error"])
        self.assertNotIn("tja", result)

    def _run_command(self, event):
        async def run():
            return [item async for item in self.plugin.cmd_tja(event)]

        return asyncio.run(run())

    def _assert_notice_and_video(self, event):
        self.assertEqual(len(event.sent), 2)
        notice, video = event.sent
        self.assertEqual(len(notice.chain), 1)
        self.assertIsInstance(notice.chain[0], _Plain)
        self.assertEqual(notice.chain[0].text, "已开始生成谱面视频，请稍候。")
        self.assertEqual(len(video.chain), 1)
        self.assertIsInstance(video.chain[0], _Video)
        return video.chain[0]

    def _assert_help_image(self, event):
        expected = (ROOT / "assets" / "tja-help.png").read_bytes()
        self.assertTrue(expected.startswith(b"\x89PNG\r\n\x1a\n"))
        with patch.object(self.plugin.model, "generate") as generate:
            self.assertEqual(self._run_command(event), [])
            generate.assert_not_called()
        self.assertTrue(event.stopped)
        self.assertEqual(len(event.sent), 1)
        (image,) = event.sent[0].chain
        self.assertIsInstance(image, Image)
        self.assertEqual(image.data, expected)

    def test_cmd_tja_help_sends_only_image_and_skips_audio(self):
        for event in (
            _FakeEvent("/tja help"),
            _FakeEvent("/tja 帮助", chain=[_Reply(chain=[_File(name="song.zip")])]),
            _FakeEvent(
                "/TJA   HELP  ",
                group_id="",
                chain=[_Reply(chain=[_Record(file="clip.wav")])],
            ),
        ):
            with (
                self.subTest(command=event.message_str),
                patch.object(self.main_mod, "extract_chat_audio") as extract,
            ):
                self._assert_help_image(event)
                extract.assert_not_called()

    def test_cmd_tja_without_args_or_audio_sends_help_image(self):
        self._assert_help_image(_FakeEvent("/tja"))
        self._assert_help_image(
            _FakeEvent("/TJA   ", group_id="", chain=[_Reply(chain=[_Plain("你好")])])
        )

    def test_quoted_audio_shortcuts_reach_the_video_renderer(self):
        wav = _write_test_wav(
            self.data_dir / "drums.wav", duration=10, pulses_per_beat=4
        )
        for name, version in (("滚奏", "S1"), ("超车", "C1")):
            event = _FakeEvent(
                f"/tja 10 {name}",
                chain=[_Reply(chain=[_Record(file="drums.wav", converted=wav)])],
            )
            with (
                self.subTest(name=name),
                patch.object(
                    self.main_mod, "render_mp4", return_value=b"mp4"
                ) as render,
            ):
                self.assertEqual(self._run_command(event), [])
                self._assert_notice_and_video(event)
                chart, _ = render.call_args.args
                self.assertEqual(chart.mode, "audio")
                self.assertEqual(chart.difficulty_constant, 10)
                self.assertEqual(chart.model_version, version)

    def test_specialist_chat_preserves_admin_selection_in_both_modes(self):
        self.plugin.model.switch("audio8-r4-gru", "audio8-r2")
        saved = self.data_dir / "audio8-selection.json"
        pin = saved.read_bytes()
        wav = _write_test_wav(
            self.data_dir / "drums.wav", duration=10, pulses_per_beat=4
        )
        for audio in (False, True):
            chain = (
                [_Reply(chain=[_Record(file="drums.wav", converted=wav)])]
                if audio
                else []
            )
            command = "/tja 180 10.5 【16，32】 模型=滚奏"
            if audio:
                command += " 大饼=关闭"
            event = _FakeEvent(command, chain=chain)
            with (
                self.subTest(audio=audio),
                patch.object(
                    self.main_mod, "render_mp4", return_value=b"mp4"
                ) as render,
            ):
                self.assertEqual(self._run_command(event), [])
                self._assert_notice_and_video(event)
                chart, bars = render.call_args.args
                self.assertEqual(chart.model_version, "S1")
                self.assertTrue(chart.model_run.endswith("-swift32"))
                self.assertTrue(any(len(bar) == 32 for bar in bars))
                if audio:
                    self.assertTrue(set("".join(bars)) <= set("012"))
                self.assertEqual(saved.read_bytes(), pin)
            event = _FakeEvent("/tja 180 9.5 【16】 模型=超车", chain=chain)
            with patch.object(
                self.main_mod, "render_mp4", return_value=b"mp4"
            ) as render:
                self.assertEqual(self._run_command(event), [])
                self._assert_notice_and_video(event)
                chart, bars = render.call_args.args
                self.assertEqual(chart.model_version, "C1")
                self.assertIn("#SCROLL", chart.render_tja(bars))
                self.assertEqual(saved.read_bytes(), pin)
        for name in ("audio8-r1", "R3", "first8"):
            event = _FakeEvent("/tja 180 模型=" + name)
            (error,) = self._run_command(event)
            self.assertEqual(error.chain[0].text, self.main_mod.USAGE_HINT)
            self.assertFalse(event.sent)
        self.assertEqual(self.plugin.model.audio_release.id, "audio8-r4-gru")
        self.assertEqual(saved.read_bytes(), pin)

    def test_cmd_tja_without_args_with_quoted_audio_auto_generates(self):
        wav = _write_test_wav(self.data_dir / "beat.wav", duration=10, bpm=180)
        event = _FakeEvent(
            "/tja", chain=[_Reply(chain=[_Record(file="beat.wav", converted=wav)])]
        )
        with patch.object(self.main_mod, "render_mp4", return_value=b"mp4") as render:
            self.assertEqual(self._run_command(event), [])
        self._assert_notice_and_video(event)
        chart = render.call_args.args[0]
        self.assertEqual(chart.mode, "audio")
        self.assertAlmostEqual(chart.bpm, 180, delta=3)

    def test_quiet_quoted_audio_requests_gain_without_changing_model_input(self):
        rate = 16000
        wav = self.data_dir / "quiet.wav"
        tone = 320 * np.sin(2 * np.pi * 440 * np.arange(2 * rate) / rate)
        with wave.open(str(wav), "wb") as sample:
            sample.setparams((1, 2, rate, 0, "NONE", "not compressed"))
            sample.writeframes(np.rint(tone).astype("<i2").tobytes())
        audio = chat_audio.ChatAudio(wav, wav.name, "quiet", "record")
        spec = chat_audio.parse_tja_command("180 8.5", has_audio=True)
        chart, options = self.plugin._build_chat_request(spec, audio)
        self.assertGreater(chart.reference_gain, 12)
        self.assertAlmostEqual(
            np.abs(options.audio_pcm).max(), 320 / 32768, delta=0.001
        )

    def test_cmd_tja_failed_help_image_only_suggests_retry(self):
        for command, chain in (
            ("/tja", []),
            ("/tja help", []),
            ("/tja 帮助", []),
            ("/tja", [_Reply(chain=[_Plain("你好")])]),
        ):
            with self.subTest(command=command, quoted=bool(chain)):
                event = _FakeEvent(
                    command,
                    chain=chain,
                    send_side_effect=lambda _: RuntimeError("image send failed"),
                )
                (reply,) = self._run_command(event)
                self.assertEqual(event.sent, [])
                (message,) = reply.chain
                self.assertEqual(message.text, "帮助图发送失败，请稍后再试。")

    def test_cmd_tja_bad_arguments_only_suggest_help(self):
        for event in (
            _FakeEvent("/tja 里"),
            _FakeEvent("/tja 180 错误参数"),
            _FakeEvent("/tja 180 9 10"),
            _FakeEvent("/tja 999"),
            _FakeEvent("/tja 180 里 鬼"),
            _FakeEvent("/tja “夏祭り” 9 10"),
            _FakeEvent("/tja 9 10", chain=[_Reply(chain=[_Record()])]),
        ):
            with (
                self.subTest(command=event.message_str),
                patch.object(self.main_mod, "fetch_song") as fetch,
            ):
                (reply,) = self._run_command(event)
                fetch.assert_not_called()
                self.assertTrue(event.stopped)
                self.assertEqual(event.sent, [])
                (message,) = reply.chain
                self.assertEqual(
                    message.text, "指令格式有误，请发送 /tja 帮助 查看用法。"
                )

    def test_cmd_tja_busy_sends_only_error(self):
        busy = _FakeEvent("/tja 180")
        with self.plugin.model._lock:
            errors = self._run_command(busy)
        self.assertEqual(busy.sent, [])
        self.assertEqual(
            [e.chain[0].text for e in errors], ["正在生成另一份谱面，请稍后再试。"]
        )

    def test_cmd_tja_notice_arrives_during_inference_before_error(self):
        received = Event()
        event = _FakeEvent(
            "/TJA 180", group_id="", send_side_effect=lambda msg: received.set()
        )

        def fail_generation(chart, options):
            self.assertTrue(received.wait(timeout=3))
            raise self.main_mod.ChartConfigError("无法生成谱面")

        with patch.object(
            self.plugin.model._parameters, "generate", side_effect=fail_generation
        ):
            errors = self._run_command(event)
        self.assertEqual(len(event.sent), 1)
        self.assertIn("已开始生成", event.sent[0].chain[0].text)
        self.assertEqual([e.chain[0].text for e in errors], ["无法生成谱面"])

    def test_cmd_tja_notice_failure_still_sends_video(self):
        def reject_notice(message):
            if isinstance(message.chain[0], _Plain):
                return RuntimeError("text send failed")

        event = _FakeEvent("/tja 180", send_side_effect=reject_notice)
        with patch.object(self.main_mod, "render_mp4", return_value=b"mp4"):
            self.assertEqual(self._run_command(event), [])
        self.assertEqual(len(event.sent), 1)
        self.assertIsInstance(event.sent[0].chain[0], _Video)

    @unittest.skipUnless(which("ffmpeg"), "FFmpeg is required for MP4 encoding")
    def test_cmd_tja_without_audio_uses_config_defaults_and_sends_notice_then_mp4(self):
        event = _FakeEvent("/tja 180")

        with patch.object(
            self.main_mod, "render_mp4", wraps=self.main_mod.render_mp4
        ) as render:
            yielded = self._run_command(event)
        self.assertEqual(render.call_args.args[0].model_run, "20261209-111400-first8")
        self.assertTrue(render.call_args.kwargs["for_chat"])
        self.assertTrue(event.stopped)
        self.assertEqual(yielded, [])
        video_seg = self._assert_notice_and_video(event)
        mp4_path = Path(video_seg.path)
        self.assertTrue(mp4_path.is_file())
        data = mp4_path.read_bytes()
        self.assertEqual(data[4:8], b"ftyp")
        self.assertIn(b"avc1", data)

    @unittest.skipUnless(which("ffmpeg"), "FFmpeg is required for MP4 encoding")
    def test_cmd_tja_with_quoted_audio_auto_extends_and_applies_rating_and_sections(
        self,
    ):
        # The second half really has six attacks per beat. Let the audio drive
        # the 24th notes even when the saved parameter-only grid is 16.
        self.config["model"]["subdivision"] = "16"
        wav_path = _write_test_wav(
            self.data_dir / "long_clip.wav", duration=14.0, bpm=180.0, pulses_per_beat=6
        )
        event = _FakeEvent(
            "/tja 180 9.6 里",
            chain=[
                _Reply(
                    id="500",
                    chain=[_Record(file="clip.wav", converted=wav_path)],
                    sender_nickname="阿咚",
                )
            ],
        )

        captured = {}
        orig_generate = self.plugin.model.generate

        def spy_generate(chart, options, **kwargs):
            captured["chart"] = chart
            captured["options"] = options
            res = orig_generate(chart, options, **kwargs)
            captured["model"] = res["model"]
            captured["bars"] = res["bars"]
            return res

        with patch.object(self.plugin.model, "generate", side_effect=spy_generate):
            self.assertEqual(self._run_command(event), [])
        self._assert_notice_and_video(event)

        chart = captured["chart"]
        options = captured["options"]
        self.assertEqual(captured["model"], "20261212-152124-audio8")
        self.assertEqual(chart.mode, "audio")
        self.assertEqual(chart.bpm, 180.0)
        self.assertEqual(chart.course, "Edit")
        self.assertEqual(chart.level, 9)
        self.assertEqual(options.source_constant, 9.6)
        self.assertEqual(chart.title, "阿咚的语音")
        self.assertGreater(chart.beats, 32)
        self.assertTrue(options.allow_extended)
        self.assertIsNotNone(options.bar_pressures)
        self.assertEqual(len(options.bar_pressures), chart.measures)
        self.assertGreater(len(set(options.bar_pressures)), 1)
        self.assertIsNotNone(options.bar_subdivisions)
        self.assertGreater(max(options.bar_subdivisions), 16)
        self.assertGreater(len(set(options.bar_rhythm_roles)), 1)
        self.assertTrue(any(len(bar) > 16 for bar in captured["bars"]))
        self.assertTrue(
            any(note != "0" for bar in captured["bars"][8:] for note in bar)
        )
        self.assertFalse(chart.show_title)

    @unittest.skipUnless(which("ffmpeg"), "FFmpeg is required for MP4 encoding")
    def test_cmd_tja_quoted_audio_auto_bpm_note_limit_and_custom_title(self):
        wav_path = _write_test_wav(
            self.data_dir / "auto_bpm_clip.wav", duration=10.0, bpm=180.0
        )
        event = _FakeEvent(
            "/tja 8.0 【16，24】 tittle=自定义练习曲",
            chain=[
                _Reply(
                    id="501",
                    chain=[_Record(file="clip.wav", converted=wav_path)],
                    sender_nickname="阿咚",
                )
            ],
        )

        captured = {}
        orig_generate = self.plugin.model.generate

        def spy_generate(chart, options, **kwargs):
            captured["chart"] = chart
            captured["options"] = options
            res = orig_generate(chart, options, **kwargs)
            captured["bars"] = res["bars"]
            return res

        with patch.object(self.plugin.model, "generate", side_effect=spy_generate):
            self.assertEqual(self._run_command(event), [])
        self._assert_notice_and_video(event)
        chart = captured["chart"]
        options = captured["options"]
        self.assertAlmostEqual(chart.bpm, 180.0, delta=3.0)
        self.assertTrue(chart.show_title)
        self.assertEqual(chart.title, "自定义练习曲")
        self.assertEqual(chart.difficulty_constant, 8.0)
        self.assertEqual(options.allowed_subdivisions, (16, 24))
        for bar in captured["bars"]:
            self.assertNotEqual(len(bar), 48)

    @unittest.skipUnless(which("ffmpeg"), "FFmpeg is required for MP4 encoding")
    def test_cmd_tja_falls_back_to_base64_video_when_filesystem_send_fails(self):
        attempts = []

        def flaky_send(message):
            if not isinstance(message.chain[0], _Video):
                return None
            attempts.append(message)
            if len(attempts) == 1:
                return RuntimeError("remote napcat cannot read local path")
            return None

        event = _FakeEvent("/tja 180", send_side_effect=flaky_send)

        self.assertEqual(self._run_command(event), [])
        self.assertEqual(len(attempts), 2)
        video_seg = self._assert_notice_and_video(event)
        self.assertTrue(video_seg.file.startswith("base64://"))

    def test_cmd_tja_can_select_trial_and_legacy_versions_without_changing_default(
        self,
    ):
        wav_path = _write_test_wav(
            self.data_dir / "version_override.wav", duration=12.0, bpm=170.0
        )
        chain = [_Reply(id="601", chain=[_Record(file="clip.wav", converted=wav_path)])]
        for args, expected_id, label in (
            ("170 8.5 模型=R10", "audio8-r10", "R10"),
            ("170 8.5 模型=R9", "audio8-r9", "R9"),
            ("170 8.5 R1", "audio8-r1", "R1"),
        ):
            event = _FakeEvent("/tja " + args, chain=chain)
            with patch.object(
                self.main_mod, "render_mp4", return_value=b"mp4"
            ) as render:
                self.assertEqual(self._run_command(event), [])
            self.assertEqual(len(event.sent), 2)
            self.assertIn(label, event.sent[0].chain[0].text)
            self.assertIsInstance(event.sent[1].chain[0], _Video)
            chart, _ = render.call_args.args
            self.assertEqual(chart.model_version, expected_id)
            self.assertEqual(self.plugin.model.audio_release.id, "audio8-r2")
