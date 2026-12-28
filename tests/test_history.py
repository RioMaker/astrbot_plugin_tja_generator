import asyncio
import base64
import json
import os
import subprocess
import tempfile
import unittest
import wave
from dataclasses import replace
from importlib import import_module
from pathlib import Path
from shutil import which
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import numpy as np
from test_chart import SCHEMA, defaults
from test_chat_command import (
    _FakeConfig,
    _FakeContext,
    _FakeEvent,
    _File,
    _install_astrbot_stubs,
    _Record,
    _Reply,
    _restore_astrbot_stubs,
    _Video,
    _write_test_wav,
)
from test_first8 import ROOT, chart_module

history = import_module(f"{ROOT.name}.history")


class HistoryTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        saved = _install_astrbot_stubs(self.root)
        self.addCleanup(_restore_astrbot_stubs, saved)
        self.main = import_module(f"{ROOT.name}.main")
        self.config = _FakeConfig(defaults(SCHEMA), SCHEMA)
        self.config["model"]["seed"] = 17
        self.context = _FakeContext()
        self.plugin = self.main.TjaGenerator(self.context, self.config)
        self.store = self.plugin.history
        self.wav = _write_test_wav(self.root / "music.wav", duration=4)

    async def post(self, handler, payload):
        with patch.object(
            self.main.request, "json", AsyncMock(return_value=payload), create=True
        ):
            return await handler()

    async def command(self, event, handler="cmd_tja"):
        return [x.chain[0].text async for x in getattr(self.plugin, handler)(event)]

    def quoted(self, title="鼓点"):
        return _FakeEvent(
            f"/tja 180 9.5 title={title}",
            chain=[
                _Reply(id="5566", chain=[_Record(file="music.wav", converted=self.wav)])
            ],
        )

    def save(self, path=None, *, title="练习曲", source="record", scope=None, **kwargs):
        chart = chart_module.ChartRequest.from_config(
            self.config, self.root, SCHEMA["audio_files"]["file_types"]
        )
        chart = replace(
            chart,
            beats=4,
            title=title,
            mode="audio" if path else "parameters",
            audio_path=path,
            audio_name=path.name if path else "",
            **kwargs,
        )
        result = {
            "bars": ["1020"],
            "hits": 2,
            "seed": 17,
            "tja": chart.render_tja(["1020"]),
        }
        warning = self.store.save(
            chart,
            result,
            source,
            keep_audio=True,
            scope=history.chat_scope(_FakeEvent("")) if scope is None else scope,
            message_id="5566" if path else "",
        )
        self.assertFalse(warning)
        return result["tja"]

    async def test_page_keeps_final_tja_and_render_settings_even_on_video_error(self):
        self.assertTrue((await self.plugin.check())["valid"])
        self.assertEqual(self.store.page()["count"], 0)
        payload = {
            "specialist": "超车",
            "settings": {
                "chart": {"title": "大鼓", "bpm": 180, "difficulty_constant": 9.5},
                "model": {"subdivision": "16"},
                "video_fps": "90",
            },
        }
        first = await self.post(self.plugin.generate, payload)
        self.assertIn("#SCROLL", first["tja"])
        with patch.object(
            self.main, "render_mp4", side_effect=self.main.VideoRenderError("失败")
        ):
            second = await self.post(
                self.plugin.generate, dict(payload, render_video=True)
            )
        self.assertTrue(second["video_error"])
        self.assertEqual([i["id"] for i in self.store.page()["items"]], [2, 1])
        with patch.object(self.main.request, "query", {"id": "1"}):
            self.assertEqual((await self.plugin.records())["tja"], first["tja"])
        self.config["video_fps"] = "60"
        with (
            patch.object(self.plugin.model, "generate", side_effect=AssertionError),
            patch.object(self.main, "render_mp4", return_value=b"movie") as render,
        ):
            result = await self.post(self.plugin.render_record, {"id": 1})
        self.assertEqual(base64.b64decode(result["video_mp4"]), b"movie")
        chart, bars = render.call_args.args
        self.assertEqual(chart.render_tja(bars), first["tja"])
        self.assertTrue(chart.hit_scrolls)
        self.assertTrue(chart.show_title)
        self.assertEqual(chart.video_fps, 90)
        self.assertFalse(render.call_args.kwargs["for_chat"])
        self.assertEqual(self.store.page()["count"], 2)
        await self.plugin.terminate()
        self.assertEqual(self.context.registered_web_apis, [])

    async def test_chat_replays_by_name_or_id_after_restart_without_inference(self):
        with patch.object(self.main, "render_mp4", return_value=b"first") as original:
            self.assertEqual(await self.command(self.quoted()), [])
        chart, bars = original.call_args.args
        self.assertFalse(chart.audio_path.exists())
        self.wav.unlink()
        self.plugin = self.main.TjaGenerator(_FakeContext(), self.config)
        self.assertEqual(self.plugin.history.tja("1"), chart.render_tja(bars))
        (listing,) = await self.command(_FakeEvent("/tjalist"), "cmd_tjalist")
        self.assertIn("#1 鼓点", listing)
        self.assertIn("配乐已存", listing)
        self.assertIn("/tjatja 1", listing)
        self.assertIn("-txt", listing)

        def verify(replayed, notes, *, for_chat):
            self.assertTrue(for_chat)
            self.assertTrue(replayed.audio_path.is_file())
            self.assertEqual(replace(replayed, audio_path=chart.audio_path), chart)
            self.assertEqual(notes, bars)
            return b"replay"

        for key in ("#1", "鼓点"):
            event = _FakeEvent(f"/tjar {key}")
            with (
                patch.object(
                    self.main, "extract_chat_audio", side_effect=AssertionError
                ),
                patch.object(self.plugin.model, "generate", side_effect=AssertionError),
                patch.object(self.main, "render_mp4", side_effect=verify),
            ):
                self.assertEqual(await self.command(event, "cmd_tjar"), [])
            self.assertIsInstance(event.sent[-1].chain[0], _Video)
        self.assertEqual(self.store.page()["count"], 1)

    async def test_download_original_by_number_or_name_without_audio_or_render(self):
        original = self.save(self.wav, title="鼓点 Mix", beat_bpms=(120, 120, 180, 180))
        self.wav.unlink()
        next(self.store.media.iterdir()).unlink()
        received = []

        def capture(message):
            (file,) = message.chain
            self.assertIsInstance(file, _File)
            self.assertEqual(file.name, "chart-1.tja")
            received.append(Path(file.file_).read_bytes())

        with (
            self.plugin.jobs.slot(self.main.Limits.from_config(self.config)),
            patch.object(self.store, "restore", side_effect=AssertionError),
            patch.object(self.main, "extract_chat_audio", side_effect=AssertionError),
            patch.object(self.plugin.model, "generate", side_effect=AssertionError),
            patch.object(self.main, "render_mp4", side_effect=AssertionError),
        ):
            for query in ("1", "#1", "＃1", "鼓点 mix"):
                event = _FakeEvent(f"/TJATJA {query}", send_side_effect=capture)
                self.assertEqual(await self.command(event, "cmd_tjatja"), [])
                self.assertTrue(event.stopped)
                self.assertEqual(len(event.sent), 1)
                self.assertFalse(Path(event.sent[0].chain[0].file_).exists())
        self.assertEqual(received, [original.encode("utf-8")] * 4)
        self.assertEqual(self.store.page()["count"], 1)

    async def test_export_suffix_only_changes_attachment_name(self):
        original = self.save(title="180 -Mix-txt")
        received = []

        def capture(message):
            (file,) = message.chain
            path = Path(file.file_)
            self.assertEqual(path.name, file.name)
            received.append((file.name, path.read_bytes()))

        for query, suffix in (
            ("#1", "tja"),
            ("1 -tja", "tja"),
            ("#1 -txt", "txt"),
            ("180 -Mix-txt", "tja"),
            ("180 -Mix-txt  -TXT", "txt"),
        ):
            with self.subTest(query=query):
                event = _FakeEvent(f"/tjatja {query}", send_side_effect=capture)
                self.assertEqual(await self.command(event, "cmd_tjatja"), [])
                self.assertEqual(len(event.sent), 1)
                self.assertEqual(received[-1], (f"chart-1.{suffix}", original.encode()))
        self.assertEqual(self.store.tja(1), original)
        self.assertEqual(self.store.page()["count"], 1)

    async def test_invalid_history_commands_only_suggest_help(self):
        self.save()
        for command in (
            "/tjatja",
            "/tjatja -txt",
            "/tjatja -tja",
            "/tjatja #1 -pdf",
            "/tjatja #1 -txt -tja",
            "/tjatja #1 -../txt",
            "/tjatja 歌名=",
            "/tjatja #0",
            "/tjar",
            "/tjar #abc",
            "/tjalist abc",
            "/tjalist 100000001",
        ):
            with self.subTest(command=command):
                event = _FakeEvent(command)
                handler = "cmd_" + command.split()[0][1:]
                self.assertEqual(
                    await self.command(event, handler), [self.main.USAGE_HINT]
                )
                self.assertFalse(event.sent)

    async def test_missing_record_still_points_to_the_list(self):
        for command in ("tjatja", "tjar"):
            with self.subTest(command=command):
                event = _FakeEvent(f"/{command} #42")
                (reply,) = await self.command(event, f"cmd_{command}")
                self.assertIn("/tjalist", reply)
                self.assertFalse(event.sent)

    async def test_download_by_numeric_title_and_onebot_transport(self):
        event = _FakeEvent("/tjatja 歌名=180", group_id="")
        event.get_sender_id = lambda: "678"
        event.get_platform_name = lambda: "aiocqhttp"
        expected = self.save(title="180", scope=history.chat_scope(event))
        for callback, option, suffix in (
            (False, "", "tja"),
            (False, " -txt", "txt"),
            (True, " -tja", "tja"),
            (True, " -txt", "txt"),
        ):
            event.message_str = "/tjatja 歌名=180" + option
            with patch.object(
                self.main, "_callback_api_configured", return_value=callback
            ):
                self.assertEqual(await self.command(event, "cmd_tjatja"), [])
            (file,) = event.sent[-1].chain
            self.assertEqual(file.name, f"chart-1.{suffix}")
            if callback:
                self.assertFalse(file.url)
            else:
                self.assertTrue(file.url.startswith("base64://"))
                data = base64.b64decode(file.url.removeprefix("base64://"))
                self.assertEqual(data, expected.encode("utf-8"))

    async def test_download_denies_other_chats_and_page_and_handles_bad_arguments(self):
        self.save(title="私密谱")
        self.save(title="后台谱", source="page", scope="")
        for group, query in (
            ("other", "1"),
            ("other", "#1 -txt"),
            ("other", "私密谱"),
            ("", "#1"),
            ("123456", "#2"),
            ("123456", "后台谱"),
            ("123456", "歌名="),
            ("123456", "#../1"),
            ("123456", "0"),
        ):
            event = _FakeEvent(f"/tjatja {query}", group_id=group)
            event.get_sender_id = lambda: "123456"
            (error,) = await self.command(event, "cmd_tjatja")
            self.assertNotIn("私密谱", error)
            self.assertNotIn("后台谱", error)
            self.assertFalse(event.sent)

    async def test_download_disambiguates_titles_and_cleans_up_failed_send(self):
        self.save(title="Echo")
        self.save(title="Echo")
        event = _FakeEvent("/tjatja echo")
        (choices,) = await self.command(event, "cmd_tjatja")
        self.assertIn("/tjatja #编号", choices)
        self.assertIn("#1 Echo", choices)
        self.assertIn("#2 Echo", choices)
        self.assertFalse(event.sent)
        event = _FakeEvent("/tjatja echo -txt")
        (choices,) = await self.command(event, "cmd_tjatja")
        self.assertIn("/tjatja #编号 -txt", choices)
        self.assertFalse(event.sent)
        paths = []

        def reject(message):
            paths.append(Path(message.chain[0].file_))
            return OSError("no permission")

        failed = _FakeEvent("/tjatja #2", send_side_effect=reject)
        (error,) = await self.command(failed, "cmd_tjatja")
        self.assertIn("文件发送失败", error)
        self.assertEqual(paths[0].name, "chart-2.tja")
        self.assertFalse(paths[0].parent.exists())
        self.assertEqual(self.store.page()["count"], 2)

    async def test_oldest_audio_only_is_evicted_and_recovered_from_original_message(
        self,
    ):
        expected = self.save(self.wav, beat_bpms=(120, 120, 180, 180), bar_bpms=(120,))
        first = next(self.store.media.iterdir())
        os.utime(first, (10, 10))
        second = self.root / "second.wav"
        second.write_bytes(b"2" * 930000)
        self.save(second)
        self.save(second)
        upload = self.root / "files/audio_files/upload.wav"
        upload.parent.mkdir(parents=True)
        upload.write_bytes(b"original")
        unrelated = self.store.media / "never-delete.wav"
        unrelated.write_bytes(b"keep")
        usage = self.store.page()["storage"]
        self.assertEqual(usage["audio_count"], 2)
        self.assertEqual(
            usage["total_bytes"],
            usage["chart_bytes"] + self.wav.stat().st_size + 930000,
        )
        changed = await self.post(
            self.plugin.set_history_limit, {"limit_mb": 1, "expected": 1024}
        )
        self.assertLessEqual(changed["total_bytes"], history.MIB)
        self.assertEqual(changed["audio_bytes"], 930000)
        self.assertFalse(first.exists())
        self.assertEqual(self.store.tja(1), expected)
        self.assertEqual(self.store.page()["count"], 3)
        self.assertEqual(upload.read_bytes(), b"original")
        self.assertEqual(unrelated.read_bytes(), b"keep")
        self.assertTrue(second.exists())
        self.assertEqual(self.config["generation"]["history_limit_mb"], 1)
        self.assertEqual(
            (
                await self.post(
                    self.plugin.set_history_limit, {"limit_mb": 2, "expected": 1024}
                )
            )["status"],
            409,
        )
        wav = self.wav.read_bytes()

        async def action(name, **params):
            if name == "get_msg":
                self.assertEqual(params["message_id"], 5566)
                return {
                    "group_id": 123456,
                    "message": [{"type": "record", "data": {"file": "original.silk"}}],
                }
            if name == "get_record":
                return {"base64": base64.b64encode(wav).decode()}

        bot = SimpleNamespace(call_action=AsyncMock(side_effect=action))
        event = _FakeEvent("/tjar #1", bot=bot)
        with patch.object(self.main, "render_mp4", return_value=b"mp4") as render:
            self.assertEqual(await self.command(event, "cmd_tjar"), [])
        replay = render.call_args.args[0]
        self.assertIsNotNone(replay.audio_path)
        self.assertEqual(replay.beat_bpms, (120, 120, 180, 180))
        self.assertEqual(first.read_bytes(), wav)
        self.assertEqual(self.store.page()["storage"]["audio_count"], 1)
        self.assertEqual(self.store.page()["count"], 3)

    async def test_expired_or_wrong_group_falls_back_to_drums_then_manual_reply(self):
        self.save(self.wav)
        next(self.store.media.iterdir()).unlink()
        for stale in (
            None,
            {
                "group_id": 999,
                "message": [{"type": "record", "data": {"file": str(self.wav)}}],
            },
        ):
            bot = SimpleNamespace(call_action=AsyncMock(return_value=stale))
            event = _FakeEvent("/tjar #1", bot=bot)
            with patch.object(self.main, "render_mp4", return_value=b"drums") as render:
                self.assertEqual(await self.command(event, "cmd_tjar"), [])
            self.assertIsNone(render.call_args.args[0].audio_path)
            self.assertIn("纯鼓点", event.sent[0].chain[0].text)
            self.assertIn("重新引用", event.sent[0].chain[0].text)
            self.assertIsInstance(event.sent[-1].chain[0], _Video)
        manual = _FakeEvent(
            "/tjar #1", chain=[_Reply(chain=[_File("new.wav", resolved=self.wav)])]
        )
        with patch.object(self.main, "render_mp4", return_value=b"manual") as render:
            self.assertEqual(await self.command(manual, "cmd_tjar"), [])
        self.assertEqual(render.call_args.args[0].audio_name, "new.wav")
        self.assertFalse(self.store.page()["items"][0]["has_audio"])
        self.assertEqual(self.store.page()["count"], 1)

    async def test_attached_files_take_precedence_and_disabled_cache_keeps_message_id(
        self,
    ):
        self.config["generation"]["archive_chat_audio"] = False
        event = _FakeEvent(
            "/tja bpm=180",
            chain=[_Reply(id="222"), _File("music.wav", resolved=self.wav)],
            raw_message={"message_id": 333},
        )
        with patch.object(self.main, "render_mp4", return_value=b"mp4"):
            self.assertEqual(await self.command(event), [])
        self.assertFalse(self.store.media.exists())
        self.assertEqual(self.store.restore(1, self.root).message_id, "333")
        self.assertEqual(self.store.page()["items"][0]["source"], "file")

    async def test_concurrent_records_same_title_are_unique_paged_and_scoped(self):
        await asyncio.gather(
            *(asyncio.to_thread(self.save, title="Echo") for _ in range(12))
        )
        self.assertEqual([r["id"] for r in self.store.page(2)["items"]], [2, 1])
        (second,) = await self.command(_FakeEvent("/tjalist 2"), "cmd_tjalist")
        self.assertIn("#1 Echo", second)
        (choices,) = await self.command(_FakeEvent("/tjar echo"), "cmd_tjar")
        self.assertIn("同名", choices)
        self.assertIn("#12", choices)
        for command in ("/tjar #1", "/tjar Echo", "/tjalist"):
            event = _FakeEvent(command, group_id="other")
            (response,) = await self.command(
                event, "cmd_tjalist" if command == "/tjalist" else "cmd_tjar"
            )
            self.assertNotIn("Echo", response)
            self.assertFalse(event.sent)
        private = _FakeEvent("/tjar #1", group_id="")
        private.get_sender_id = lambda: "123456"
        self.assertNotEqual(
            history.chat_scope(private), history.chat_scope(_FakeEvent(""))
        )
        for key in ("../1", "0", True, "1 OR 1=1", ["1"]):
            with self.assertRaises(ValueError):
                self.store.tja(key)
        with self.plugin.jobs.slot(self.main.Limits.from_config(self.config)):
            (error,) = await self.command(_FakeEvent("/tjar #1"), "cmd_tjar")
            self.assertIn("全局生成上限", error)
            self.assertEqual(
                (await self.post(self.plugin.render_record, {"id": 1}))["status"], 409
            )

    async def test_oversize_and_limit_save_errors_leave_existing_audio_alone(self):
        self.save(self.wav)
        audio = next(self.store.media.iterdir())
        for limit in (0, True, -1, "1", 1048577):
            result = await self.post(
                self.plugin.set_history_limit, {"limit_mb": limit, "expected": 1024}
            )
            self.assertEqual(result["status"], 400)
        with patch.object(self.config, "save_config", side_effect=OSError):
            error = await self.post(
                self.plugin.set_history_limit, {"limit_mb": 1, "expected": 1024}
            )
        self.assertEqual(error["status"], 503)
        self.assertEqual(history.archive_limit(self.config), 1024)
        self.store.set_limit(1)
        large = self.root / "large.wav"
        large.write_bytes(b"x" * history.MIB)
        self.save(large)
        self.assertTrue(audio.exists())
        self.assertEqual(self.store.page()["storage"]["audio_count"], 1)
        self.assertEqual(self.store.page()["count"], 2)

    async def test_writing_another_record_can_evict_music_during_playback(self):
        self.store.set_limit(1)
        original = self.save(self.wav)
        audio = next(self.store.media.iterdir())
        os.utime(audio, (10, 10))
        with tempfile.TemporaryDirectory() as folder:
            playing = self.store.restore(1, Path(folder))
            other = self.root / "new.wav"
            other.write_bytes(b"x" * 940000)
            self.save(other)
            self.assertFalse(audio.exists())
            self.assertEqual(
                playing.chart.audio_path.read_bytes(), self.wav.read_bytes()
            )
        self.assertEqual(self.store.tja(1), original)
        self.assertEqual(self.store.page()["storage"]["audio_bytes"], 940000)

    async def test_missing_audio_and_storage_failure_still_deliver_the_result(self):
        event = self.quoted()
        with (
            patch.object(self.store, "_cache", side_effect=OSError("disk full")),
            patch.object(self.main, "render_mp4", return_value=b"mp4"),
        ):
            self.assertEqual(await self.command(event), [])
        self.assertIn("配乐保存失败", event.sent[-2].chain[0].text)
        self.assertIsInstance(event.sent[-1].chain[0], _Video)
        self.assertIn("#END", self.store.tja(1))
        with patch.object(self.store, "save", side_effect=OSError("unavailable")):
            result = await self.post(self.plugin.generate, {})
        self.assertIn("#END", result["tja"])
        self.assertIn("存档失败", result["archive_error"])

    async def test_page_upload_and_hit_sounds_use_original_library_outside_quota(self):
        paths = {}
        for field in ("audio_files", "don_sound", "ka_sound"):
            path = self.root / "files" / field / "test.wav"
            path.parent.mkdir(parents=True)
            path.write_bytes(self.wav.read_bytes())
            paths[field] = path
        tja = self.save(
            paths["audio_files"],
            source="page",
            don_sound_path=paths["don_sound"],
            ka_sound_path=paths["ka_sound"],
        )
        self.assertEqual(self.store.page()["storage"]["audio_bytes"], 0)
        restored = self.store.restore("1", self.root)
        self.assertEqual(restored.chart.don_sound_path, paths["don_sound"])
        self.assertEqual(restored.chart.ka_sound_path, paths["ka_sound"])
        self.assertEqual(restored.chart.audio_path, paths["audio_files"])
        self.assertEqual(self.store.tja(1), tja)
        with (
            patch.object(self.main.request, "query", {"id": "1"}),
            patch.object(
                self.main,
                "stream_response",
                side_effect=lambda chunks, **kw: b"".join(chunks),
            ),
        ):
            self.assertEqual(await self.plugin.record_audio(), self.wav.read_bytes())
        self.assertNotIn(str(self.root), json.dumps(self.store.page()))

    @unittest.skipUnless(which("ffmpeg"), "FFmpeg is required")
    async def test_real_ffmpeg_renders_saved_chart_with_and_without_music(self):
        # A sustained tone is audible between hits only in the first export.
        rate = 16000
        tone = 9000 * np.sin(2 * np.pi * 440 * np.arange(4 * rate) / rate)
        with wave.open(str(self.wav), "wb") as wav:
            wav.setparams((1, 2, rate, 0, "NONE", "not compressed"))
            wav.writeframes(tone.astype("<i2").tobytes())
        self.save(self.wav)
        for silent in (False, True):
            if silent:
                next(self.store.media.iterdir()).unlink()
            data = await self.post(self.plugin.render_record, {"id": 1})
            self.assertEqual(data["drums_only"], silent)
            video = base64.b64decode(data["video_mp4"])
            self.assertEqual(video[4:8], b"ftyp")
            decoded = await asyncio.to_thread(
                subprocess.run,
                [
                    which("ffmpeg"),
                    "-v",
                    "error",
                    "-i",
                    "pipe:0",
                    "-vn",
                    "-ac",
                    "1",
                    "-ar",
                    str(rate),
                    "-f",
                    "f32le",
                    "pipe:1",
                ],
                input=video,
                capture_output=True,
                check=True,
                timeout=10,
            )
            pcm = np.frombuffer(decoded.stdout, dtype="<f4")
            self.assertGreater(
                np.abs(pcm[round(1.5 * rate) : round(1.6 * rate)]).max(), 0.05
            )
            tail = pcm[round(3.4 * rate) : round(3.95 * rate)]
            self.assertEqual(np.sqrt(np.mean(tail**2)) < 0.005, silent)
        self.assertEqual(self.store.page()["count"], 1)
