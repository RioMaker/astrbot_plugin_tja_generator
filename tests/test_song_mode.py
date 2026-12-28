import asyncio
import json
import tempfile
import threading
import unittest
from importlib import import_module
from pathlib import Path
from unittest.mock import patch

import numpy as np
from test_chart import SCHEMA, defaults
from test_chat_command import (
    Image,
    _FakeConfig,
    _FakeContext,
    _FakeEvent,
    _install_astrbot_stubs,
    _Record,
    _Reply,
    _restore_astrbot_stubs,
    _write_test_wav,
    chat_audio,
)
from test_first8 import ROOT

source = import_module(f"{ROOT.name}.song_source")
limits = import_module(f"{ROOT.name}.generation_limits")
rate = source.ANALYSIS_SAMPLE_RATE


class SongEvent(_FakeEvent):
    def __init__(
        self, command="/tja 夏祭り", *, sender="12345", platform="aiocqhttp", **kwargs
    ):
        super().__init__(command, **kwargs)
        self.sender = sender
        self.platform = platform

    def get_sender_id(self):
        return self.sender

    def get_platform_name(self):
        return self.platform


class SongParserTests(unittest.TestCase):
    def test_rating_before_or_after_multiword_song(self):
        for title in (
            "夏祭り",
            "Bad Apple!! feat. nomico",
            "Fly 2 the Moon",
            "Song 2",
            "Track 01 02",
            "Summer 2024",
            "99 Luftballons",
            "24 小时 2",
        ):
            with self.subTest(title=title):
                first = chat_audio.parse_tja_command(f"9 {title}", has_audio=False)
                last = chat_audio.parse_tja_command(f"{title} 9", has_audio=False)
                self.assertEqual(first, last)
                self.assertEqual(first.song_query, title)
                self.assertEqual((first.level, first.difficulty_constant), (9, 9.0))
                self.assertIsNone(first.bpm)

    def test_leading_rating_keeps_numbers_and_respects_explicit_song_names(self):
        for args, title in (
            ("9.5　Route 180 里", "Route 180"),
            ("9.5 2 Minutes 9 里", "2 Minutes 9"),
            ("9.5 歌名=180 里", "180"),
            ('9.5 "鬼 片段 2 title=曲名" 里', "鬼 片段 2 title=曲名"),
            ("9.5 “R9” 里", "R9"),
            ("“2 Minutes 9” 9.5 里", "2 Minutes 9"),
        ):
            with self.subTest(args=args):
                spec = chat_audio.parse_tja_command(args, has_audio=False)
                self.assertEqual(spec.song_query, title)
                self.assertEqual((spec.difficulty_constant, spec.course), (9.5, "Edit"))
                self.assertIsNone(spec.custom_title)
                self.assertIsNone(spec.bpm)

    def test_rating_prefix_does_not_turn_options_or_practice_into_songs(self):
        for args in (
            "9",
            "9 里",
            "9 片段",
            "9 R9",
            "9 【16，24】",
            "9 歌名=",
            '9 "未闭合',
            "12 夏祭り",
            "9 夏祭り 定数=8",
        ):
            with (
                self.subTest(args=args),
                self.assertRaises(chat_audio.CommandUsageError),
            ):
                chat_audio.parse_tja_command(args, has_audio=False)
        for args, audio, query, bpm in (
            ("180 9", False, None, 180),
            ("9 模型=里魔宵月", False, None, 105),
            ("9 里", True, None, None),
            ("9 滚奏", True, None, None),
            ("180 超车 9", True, None, 180),
            ("夏祭り 180 9", False, "夏祭り", 180),
            ("夏祭り 模型=里魔宵月 105 9", False, "夏祭り", 105),
        ):
            with self.subTest(args=args):
                spec = chat_audio.parse_tja_command(args, has_audio=audio)
                self.assertEqual(
                    (spec.song_query, spec.bpm, spec.level), (query, bpm, 9)
                )

    def test_plain_song_titles_keep_spaces_punctuation_and_artist(self):
        for title in (
            "千本桜",
            "千本桜 黒うさP",
            "Bad Apple!! feat. nomico",
            "Don't Stop Me Now (Live)",
            "夏祭り（现场版）",
            "Summer 2024",
            "Fly 2 the Moon",
            "青花瓷 周杰伦",
        ):
            with self.subTest(title=title):
                spec = chat_audio.parse_tja_command(title, has_audio=False)
                self.assertEqual(spec.song_query, title)
                self.assertIsNone(spec.bpm)
                self.assertIsNone(spec.level)
                self.assertFalse(spec.clip_only)

    def test_song_suffix_can_mix_audio_options_and_spaced_grids(self):
        spec = chat_audio.parse_tja_command(
            'Bad Apple!! (Live) 片段 bpm=180 9.5 里 【16， 32】 模型=滚奏 偏复合 温度=0.8 大饼=自然 title="标题 1"',
            has_audio=False,
        )
        self.assertEqual(spec.song_query, "Bad Apple!! (Live)")
        self.assertTrue(spec.clip_only)
        self.assertEqual(
            (spec.bpm, spec.difficulty_constant, spec.course), (180, 9.5, "Edit")
        )
        self.assertEqual(
            (spec.style, spec.temperature, spec.big_style), ("complex", 0.8, "natural")
        )
        self.assertEqual(
            (spec.specialist, spec.allowed_subdivisions), ("滚奏", (16, 32))
        )
        self.assertEqual(spec.custom_title, "标题 1")
        first = chat_audio.parse_tja_command(
            '9.5 Bad Apple!! (Live) 片段 bpm=180 里 【16， 32】 模型=滚奏 偏复合 温度=0.8 大饼=自然 title="标题 1"',
            has_audio=False,
        )
        self.assertEqual(first, spec)

    def test_numeric_and_reserved_names_do_not_steal_existing_commands(self):
        for name in ("180", "鬼", "片段", "help", "帮助"):
            spec = chat_audio.parse_tja_command(f"歌名={name} 片段", has_audio=False)
            self.assertEqual(spec.song_query, name)
            self.assertTrue(spec.clip_only)
        for args, audio in (
            ("180【16，24】", False),
            ("【180】 9.5 里", False),
            ("9.5 里 模型=超车", True),
            ("180 9.5 title=夏祭り", False),
        ):
            self.assertIsNone(
                chat_audio.parse_tja_command(args, has_audio=audio).song_query
            )

    def test_song_preserves_numbers_options_and_punctuation_inside_quotes(self):
        for arg in ('"180"', "“180”", "‘180’", "'180'"):
            spec = chat_audio.parse_tja_command(arg, has_audio=False)
            self.assertEqual(spec.song_query, "180")
            self.assertIsNone(spec.bpm)
            self.assertFalse(spec.clip_only)
        spec = chat_audio.parse_tja_command(
            '“鬼 片段 (Live) title=曲名” 片段 9.5 里 【16，32】 模型=滚奏 偏复合 温度=0.8 title="片段 2026"',
            has_audio=False,
        )
        self.assertEqual(spec.song_query, "鬼 片段 (Live) title=曲名")
        self.assertEqual(spec.custom_title, "片段 2026")
        self.assertTrue(spec.clip_only)
        self.assertEqual(
            (spec.course, spec.level, spec.difficulty_constant), ("Edit", 9, 9.5)
        )
        self.assertEqual(
            (spec.specialist, spec.style, spec.temperature), ("滚奏", "complex", 0.8)
        )
        self.assertEqual(spec.allowed_subdivisions, (16, 32))
        for args, audio in [('180 title="歌曲名"', False), ("title=“歌曲名”", True)]:
            spec = chat_audio.parse_tja_command(args, has_audio=audio)
            self.assertIsNone(spec.song_query)
            self.assertEqual(spec.custom_title, "歌曲名")

    def test_ambiguous_combinations_are_rejected(self):
        for args, audio in [
            ('"歌名"', True),
            ('"歌名" 片段 片段', False),
            ("“歌名”片段", False),
            ('“歌名"', False),
            ('"  "', False),
            ("180 片段", False),
            ("片段", True),
            ("歌名", True),
            ("歌名=", False),
            ("千本桜 片段 片段", False),
            ("千本桜 模型=不存在", False),
            ("千本桜 温度=3", False),
            ("歌" * 121, False),
            ('"一" "二"', False),
            ('"一" 模型=超车 【32】', False),
        ]:
            with (
                self.subTest(args=args),
                self.assertRaises(chat_audio.CommandUsageError),
            ):
                chat_audio.parse_tja_command(args, has_audio=audio)


class SongModeTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        saved = _install_astrbot_stubs(self.root)
        self.addCleanup(_restore_astrbot_stubs, saved)
        self.main = import_module(f"{ROOT.name}.main")
        self.config = _FakeConfig(defaults(SCHEMA), SCHEMA)
        self.config["model"]["seed"] = 17
        self.settings = self.config["generation"]
        self.plugin = self.main.TjaGenerator(_FakeContext(), self.config)
        self.calls = []

        async def fetch(query, folder, seconds):
            self.calls.append((query, seconds))
            return source.SongAudio(
                folder / "music.mp3",
                "music.mp3",
                "曲名 - 歌手",
                "song",
                np.ones(rate * (seconds or 60), np.float32),
                60 if seconds else 0,
                seconds is None,
                False,
            )

        self.fetch = patch.object(self.main, "fetch_song", side_effect=fetch)
        self.fetch.start()
        self.addCleanup(self.fetch.stop)
        render = patch.object(
            self.plugin, "_render_chat", return_value=(self.root / "test.mp4", b"mp4")
        )
        self.render = render.start()
        self.addCleanup(render.stop)

    async def command(self, event):
        return [r.chain[0].text async for r in self.plugin.cmd_tja(event)]

    async def test_defaults_expiry_persistence_and_cross_group_user_scope(self):
        self.assertEqual(
            limits.Limits.from_config(self.config),
            limits.Limits(30, 900, 1, frozenset()),
        )
        self.assertEqual(await self.command(SongEvent()), [])
        self.assertEqual(self.calls, [("夏祭り", None)])
        saved = json.loads(self.plugin.jobs.file.read_text("utf-8"))
        self.assertNotIn("12345", saved)
        self.plugin.jobs = limits.GenerationLimits(self.root)
        key, sent = next(iter(self.plugin.jobs.sent.items()))
        self.settings.update(clip_seconds=42, full_cooldown_minutes=3)
        other = SongEvent("/tja 另一首", group_id="999")

        async def check_notice(event, spec, audio):
            self.assertIn("冷却还剩 2 分 50 秒", event.sent[0].chain[0].text)
            self.assertIn("42 秒", event.sent[0].chain[0].text)
            return self.root / "test.mp4", b"mp4"

        self.render.side_effect = check_notice
        with patch.object(limits.time, "time", return_value=sent + 10):
            self.assertEqual(await self.command(other), [])
        self.assertEqual(self.calls[-1], ("另一首", 42))
        self.assertEqual(self.plugin.jobs.sent[key], sent)
        self.render.side_effect = None
        for event, expected in [
            (SongEvent(sender="12346"), None),
            (SongEvent(group_id=""), 42),
        ]:
            self.assertEqual(await self.command(event), [])
            self.assertEqual(self.calls[-1][1], expected)
        with patch.object(limits.time, "time", return_value=sent + 180):
            self.assertEqual(await self.command(SongEvent()), [])
        self.assertIsNone(self.calls[-1][1])

    async def test_direct_clip_is_free_and_only_qq_admins_bypass(self):
        self.settings["admin_qq_ids"] = [" 12345 ", 9876]
        for user, platform, modes in [
            ("12345", "aiocqhttp", [None, None]),
            ("9876", "aiocqhttp", [None, None]),
            ("12345", "discord", [None, 30]),
            ("98765", "aiocqhttp", [None, 30]),
        ]:
            for mode in modes:
                event = SongEvent(sender=user, platform=platform)
                self.assertEqual(await self.command(event), [])
                self.assertEqual(self.calls[-1][1], mode)
        self.assertEqual(
            await self.command(SongEvent("/tja 歌名=180 片段", sender="777")), []
        )
        self.assertEqual(self.calls[-1], ("180", 30))
        self.assertEqual(await self.command(SongEvent(sender="777")), [])
        self.assertIsNone(self.calls[-1][1])
        self.settings["full_cooldown_minutes"] = 0
        self.assertEqual(await self.command(SongEvent(sender="777")), [])
        self.assertIsNone(self.calls[-1][1])

    async def test_failure_never_consumes_cooldown_or_slot(self):
        for target, attr, failure in (
            (self.main, "fetch_song", chat_audio.ChatAudioError("没找到")),
            (self.plugin, "_render_chat", self.main.VideoRenderError("解码失败")),
            (self.plugin, "_send_video", RuntimeError("发送失败")),
        ):
            with patch.object(target, attr, side_effect=failure):
                self.assertTrue(await self.command(SongEvent()))
            self.assertFalse(self.plugin.jobs.sent)
            self.assertFalse(self.plugin.jobs.pending)
            self.assertEqual(self.plugin.jobs.active, 0)
        self.assertEqual(await self.command(SongEvent()), [])
        self.assertIsNone(self.calls[-1][1])

    async def test_both_orders_send_the_complete_song_to_search(self):
        for cmd in ("/tja 9 Song 2 片段", "/TJA Song 2 9 片段"):
            with self.subTest(cmd=cmd):
                self.assertEqual(await self.command(SongEvent(cmd)), [])
                self.assertEqual(self.calls[-1], ("Song 2", 30))
                self.assertEqual(self.render.await_args.args[1].difficulty_constant, 9)

    async def test_conflicting_audio_is_rejected_before_any_download(self):
        for cmd in ("/tja 夏祭り", "/tja 9 夏祭り", "/tja 夏祭り 9"):
            event = SongEvent(cmd, chain=[_Reply(chain=[_Record(file="unknown")])])
            with patch.object(chat_audio, "_try_component_fetch") as download:
                self.assertEqual(await self.command(event), [self.main.USAGE_HINT])
                download.assert_not_called()
        self.assertFalse(self.calls)
        self.assertEqual(self.plugin.jobs.active, 0)

    async def test_global_slots_include_admin_page_and_practice_but_not_help(self):
        self.settings["admin_qq_ids"] = ["12345"]
        ready, release = asyncio.Event(), asyncio.Event()

        async def wait(*args):
            ready.set()
            await release.wait()
            return self.root / "test.mp4", b"mp4"

        self.render.side_effect = wait
        ongoing = asyncio.create_task(self.command(SongEvent(sender="2000")))
        await asyncio.wait_for(ready.wait(), 3)
        try:
            for cmd in ("/tja B", "/tja 180"):
                self.assertIn("全局生成上限", (await self.command(SongEvent(cmd)))[0])
            self.assertEqual((await self.plugin.generate())["status"], 409)
            self.assertEqual(len(self.calls), 1)
            for cmd in ("/tja", "/tja 帮助"):
                event = SongEvent(cmd)
                self.assertEqual(await self.command(event), [])
                (reply,) = event.sent
                (image,) = reply.chain
                self.assertIsInstance(image, Image)
            self.settings["max_concurrent"] = 2
            self.render.side_effect = None
            second = SongEvent(sender="2000", group_id="123")
            self.assertEqual(await self.command(second), [])
            self.assertIn("仍在生成", second.sent[0].chain[0].text)
            self.assertEqual(self.calls[-1][1], 30)
        finally:
            release.set()
            await ongoing
        self.assertEqual(self.plugin.jobs.active, 0)
        self.assertEqual(len(self.plugin.jobs.sent), 1)

    async def test_worker_cancellation_keeps_capacity_until_thread_finishes(self):
        ready, release = threading.Event(), threading.Event()

        def work():
            ready.set()
            release.wait(4)

        async def job():
            with self.plugin.jobs.slot(limits.Limits.from_config(self.config)):
                await limits.run_worker(work)

        task = asyncio.create_task(job())
        self.assertTrue(await asyncio.to_thread(ready.wait, 2))
        task.cancel()
        await asyncio.sleep(0)
        try:
            self.assertEqual(self.plugin.jobs.active, 1)
        finally:
            release.set()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertEqual(self.plugin.jobs.active, 0)

    async def test_full_song_beyond_old_template_and_analysis_limits(self):
        pcm = np.zeros(rate * 260, dtype=np.float32)
        pcm[:: rate // 4] = 0.8
        song = source.SongAudio(
            self.root / "song.wav", "song.wav", "夏祭り", "song", pcm, 0, True, False
        )
        spec = chat_audio.parse_tja_command("夏祭り bpm=240 9.0", has_audio=False)
        chart, options = await asyncio.to_thread(
            self.plugin._build_chat_request, spec, song
        )
        self.assertGreater(chart.beats, 1024)
        self.assertEqual(chart.song_duration, 260)
        self.assertTrue(chart.show_title)
        self.assertIs(options.audio_pcm, pcm)
        self.assertEqual(len(options.bar_pressures), chart.measures)
        self.assertEqual(chart.title, "夏祭り")

    async def test_song_selection_passes_same_interval_and_options_to_model_and_render(
        self,
    ):
        # Exercise the actual handler, model and notice with no network or FFmpeg encoding.
        self.fetch.stop()
        await asyncio.to_thread(self.plugin.model.switch, "audio8-r10", "audio8-r2")
        with patch.object(
            self.plugin,
            "_render_chat",
            self.main.TjaGenerator._render_chat.__get__(self.plugin),
        ):
            path = _write_test_wav(self.root / "beat.wav", duration=7)
            pcm, _ = source.decode_mono_pcm(path)
            audio = source.SongAudio(
                path, path.name, "曲名 - 歌手", "song", pcm, 61, False, False
            )
            event = SongEvent('/tja 千本桜 黒うさP 片段 9.5 里 title="我的标题"')
            with (
                patch.object(self.main, "fetch_song", return_value=audio) as fetch,
                patch.object(self.main, "render_mp4", return_value=b"mp4") as render,
            ):
                self.assertEqual(await self.command(event), [])
            self.assertEqual(fetch.await_args.args[0], "千本桜 黒うさP")
            self.assertEqual(fetch.await_args.args[2], 30)
            self.assertIn("1:01", event.sent[0].chain[0].text)
            self.assertIn("曲名 - 歌手", event.sent[0].chain[0].text)
            chart, bars = render.call_args.args
            self.assertEqual(chart.model_version, "audio8-r10")
            self.assertEqual(
                (chart.title, chart.course, chart.difficulty_constant),
                ("我的标题", "Edit", 9.5),
            )
            self.assertEqual((chart.song_start, chart.song_duration), (61, 7))
            self.assertEqual(len(bars), chart.measures)
            self.assertFalse(self.plugin.jobs.sent)
