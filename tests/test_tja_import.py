import asyncio
import base64
import io
import stat
import subprocess
import tarfile
import tempfile
import unittest
import zipfile
from importlib import import_module
from importlib.util import find_spec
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
    _Reply,
    _restore_astrbot_stubs,
    _Video,
)
from test_first8 import ROOT, chart_module

loader = import_module(f"{ROOT.name}.tja_import")
packs = import_module(f"{ROOT.name}.tja_bundle")
video = import_module(f"{ROOT.name}.video")
chat = import_module(f"{ROOT.name}.chat_audio")

CHART = """TITLE:夏祭り
BPM:120
WAVE:"音源/夏.OGG"
OFFSET:-0.25
COURSE:0
LEVEL:3
#START
1,
#END
COURSE:Oni
LEVEL:8
#START
#MEASURE 3/4
12
#BPMCHANGE 180
#SCROLL 2
34, // same measure
#DELAY 0.25
#SCROLL 1
5008,
#END
COURSE:4
LEVEL:10
#START
2112,
#END
"""
MUSIC = b"OggS_test"


def zip_bytes(files):
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w", zipfile.ZIP_DEFLATED) as pack:
        for name, contents in files:
            pack.writestr(name, contents)
    return stream.getvalue()


class ImportTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        saved = _install_astrbot_stubs(self.root)
        self.addCleanup(_restore_astrbot_stubs, saved)
        self.main = import_module(f"{ROOT.name}.main")
        config = _FakeConfig(defaults(SCHEMA), SCHEMA)
        self.plugin = self.main.TjaGenerator(_FakeContext(), config)
        self.base = chart_module.ChartRequest.from_config(config, self.root, [])
        self.pack = self.root / "original.zip"
        self.files = [
            ("__MACOSX/._other.tja", "bad"),
            ("曲/夏.tja", CHART.encode("utf-8-sig")),
            ("曲/音源/夏.ogg", MUSIC),
            ("曲/demo.mp3", b"ID3wrong"),
        ]
        self.pack.write_bytes(zip_bytes(self.files))

    def quoted(self, args="", **kwargs):
        attachment = _File("谱面.ZIP", resolved=self.pack)
        return _FakeEvent("/tja " + args, chain=[_Reply(chain=[attachment])], **kwargs)

    async def run_command(self, event):
        return [result.chain[0].text async for result in self.plugin.cmd_tja(event)]

    def load(self, args="", path=None):
        return loader.load_chart(chat.ChatChart(path or self.pack), args, self.base)[0]

    def test_exact_grid_tempo_scroll_roll_and_offset(self):
        chart = self.load()
        self.assertEqual((chart.title, chart.course, chart.level), ("夏祭り", "Oni", 8))
        self.assertEqual(chart.audio_path.read_bytes(), MUSIC)
        self.assertEqual(chart.offset, -0.25)
        self.assertEqual(chart.timeline.bars, ["1234", "5008"])
        self.assertEqual(chart.hit_scrolls, (1, 1, 2, 2))
        self.assertAlmostEqual(chart.duration, 2.5)
        for (p, _), when in zip(
            chart.timeline.notes, (0, 0.375, 0.75, 1.0), strict=True
        ):
            self.assertAlmostEqual(chart.seconds_at(p), when)
            self.assertAlmostEqual(chart.position_at(when), p)
        (roll,) = chart.timeline.rolls
        self.assertAlmostEqual(roll.start, 1.5)
        self.assertAlmostEqual(roll.end, 2.25)
        self.assertEqual(self.load("里").timeline.bars, ["2112"])
        self.assertEqual(self.load("简单").timeline.bars, ["1"])
        with self.assertRaisesRegex(ValueError, "难度"):
            self.load("困难")

    def test_nested_charts_and_branches(self):
        other = CHART.replace("夏祭り", "他").replace(
            "12\n", "#BRANCHSTART p,30,70\n#N\n00\n#E\n11\n#M\n22\n#BRANCHEND\n"
        )
        self.pack.write_bytes(
            zip_bytes(
                [
                    ("a.tja", CHART),
                    ("b.tja", other.encode("cp932")),
                    ("音源/夏.ogg", MUSIC),
                ]
            )
        )
        self.assertEqual(self.load().title, "夏祭り")
        chart = self.load("#2")
        self.assertEqual(chart.timeline.bars[0], "2234")
        self.assertEqual(chart.title, "他")
        self.assertEqual(self.load("#2 里").level, 10)
        with self.assertRaisesRegex(ValueError, "2 份"):
            self.load("#3")

    def test_tar_and_tgz_automatic_music_match(self):
        for ext, mode in (("tar", "w"), ("tgz", "w:gz"), ("tar.xz", "w:xz")):
            source = self.root / ("song." + ext)
            with tarfile.open(source, mode=mode) as pack:
                for name, content in (
                    ("a/music.tja", CHART.replace('WAVE:"音源/夏.OGG"', "").encode()),
                    ("a/Music.MP3", b"ID3music"),
                    ("a/demo.ogg", MUSIC),
                ):
                    member = tarfile.TarInfo(name)
                    member.size = len(content)
                    pack.addfile(member, io.BytesIO(content))
            self.assertEqual(
                self.load(path=source).audio_path.read_bytes(), b"ID3music"
            )

    @unittest.skipUnless(find_spec("pybit7z"), "pybit7z required")
    def test_7z_solid_pack(self):
        import pybit7z as seven

        path = self.root / "song.7z"
        with seven.lib7zip_context(large_page_mode=False) as library:
            writer = seven.BitArchiveWriter(library, seven.FormatSevenZip)
            writer.set_solid_mode(True)
            for name, data in self.files:
                writer.add_file(data.encode() if isinstance(data, str) else data, name)
            path.write_bytes(writer.compress_to())
        chart = self.load(path=path)
        self.assertEqual(chart.title, "夏祭り")
        self.assertEqual(chart.audio_path.read_bytes(), MUSIC)

    @unittest.skipUnless(find_spec("pybit7z"), "pybit7z required")
    def test_rar_pack(self):
        # Locally constructed RAR 4, store method, a.tja and test.ogg.
        path = self.root / "song.rar"
        path.write_bytes(
            base64.b64decode(
                "UmFyIRoHAM+QcwAADQAAAAAAAADJpnQAgCUAKQAAACkAAAACkMjbYgAAAAAUMAUAIAAAAGEudGph"
                "VElUTEU6UkFSCldBVkU6dGVzdC5vZ2cKI1NUQVJUCjEyMzQsCiNFTkRpe3QAgCgACQAAAAkAAAAC"
                "4oB/ugAAAAAUMAgAIAAAAHRlc3Qub2dnT2dnU190ZXN0xD17AEAHAA=="
            )
        )
        chart = self.load(path=path)
        self.assertEqual(chart.timeline.bars, ["1234"])
        self.assertEqual(chart.audio_path.read_bytes(), MUSIC)

    def test_legacy_chinese_zip_paths_and_chart(self):
        raw = zip_bytes(
            [
                (
                    "song.tja",
                    "TITLE:测试\nWAVE:音乐.ogg\n#START\n12,\n#END".encode("gbk"),
                ),
                ("song.ogg", MUSIC),
                ("demo.mp3", b"ID3demo"),
            ]
        )
        self.pack.write_bytes(raw.replace(b"song.ogg", "音乐.ogg".encode("gbk")))
        chart = self.load()
        self.assertEqual(chart.title, "测试")
        self.assertEqual(chart.audio_path.read_bytes(), MUSIC)

    def test_rejects_traversal_links_limits_and_malformed_data(self):
        link = zipfile.ZipInfo("music.ogg")
        link.create_system = 3
        link.external_attr = (stat.S_IFLNK | 0o777) << 16
        for bad in ("../outside", "/absolute", "C:\\outside", link):
            self.pack.write_bytes(zip_bytes([*self.files, (bad, b"test")]))
            with self.assertRaises(packs.PackError):
                packs.unpack(self.pack, 1)
        self.assertFalse((self.root / "selected.tja").exists())
        for broken in ("../a.ogg", "/etc/hosts", "https://example.com/song.ogg"):
            self.pack.write_bytes(
                zip_bytes(
                    [
                        ("test.tja", CHART.replace("音源/夏.OGG", broken)),
                        ("song.ogg", MUSIC),
                    ]
                )
            )
            with self.assertRaises(packs.PackError):
                packs.unpack(self.pack, 1)
        self.pack.write_bytes(zip_bytes(self.files))
        for field in ("MAX_CHART", "MAX_AUDIO", "MAX_EXPANDED", "MAX_FILES"):
            with patch.object(packs, field, 1), self.assertRaises(packs.PackError):
                packs.unpack(self.pack, 1)
        self.assertRaises(packs.PackError, packs.decode_chart, b"")

    def test_malformed_timing_and_notes(self):
        audio = self.root / "pair.ogg"
        audio.write_bytes(MUSIC)
        chart = self.root / "test.tja"
        for text in (
            "bad",
            CHART.replace("BPM:120", "BPM:nan"),
            CHART.replace("#SCROLL 2", "#SCROLL 0"),
            CHART.replace("3/4", "3/0"),
            CHART.replace("5008", "5000"),
            CHART.replace("5008", "1XYZ"),
            CHART.replace("0.25\n#SCROLL", "600\n#SCROLL"),
        ):
            with self.subTest(text=text):
                chart.write_bytes(text.encode())
                with self.assertRaises(chart_module.ChartConfigError):
                    loader.load_chart(chat.ChatChart(chart, audio), "", self.base)

    async def test_quoted_zip_bypasses_inference_and_all_persistent_storage(self):
        paths = []

        def capture(message):
            component = message.chain[0]
            if isinstance(component, _Video):
                paths.append(Path(component.path))
                self.assertEqual(paths[-1].read_bytes(), b"video")

        event = self.quoted(send_side_effect=capture)
        with (
            patch.object(self.main, "render_mp4", return_value=b"video") as render,
            patch.object(self.main, "_save_chat_video", side_effect=AssertionError),
            patch.object(self.plugin.model, "generate", side_effect=AssertionError),
            patch.object(self.plugin.history, "save", side_effect=AssertionError),
            patch.object(self.main, "fetch_song", side_effect=AssertionError),
        ):
            self.assertEqual(await self.run_command(event), [])
        chart, bars = render.call_args.args
        self.assertEqual(bars, ["1234", "5008"])
        self.assertTrue(render.call_args.kwargs["for_chat"])
        self.assertIn("不存档", event.sent[0].chain[0].text)
        self.assertEqual(paths[0].parent, chart.audio_path.parent)
        self.assertFalse(paths[0].parent.exists())
        self.assertFalse((self.root / "chat_videos").exists())
        self.assertFalse((self.root / "history").exists())
        self.assertTrue(self.pack.exists())
        self.assertEqual(self.plugin.jobs.active, 0)

    async def test_remote_group_file_and_hidden_extension(self):
        payload = base64.b64encode(self.pack.read_bytes()).decode()

        async def action(name, **kwargs):
            if name == "get_msg":
                return {
                    "group_id": 123456,
                    "message": [
                        {
                            "type": "file",
                            "data": {
                                "file_id": "archive-id",
                                "name": "upload",
                                "busid": 102,
                            },
                        }
                    ],
                }
            if name == "get_group_file_url":
                self.assertEqual(kwargs["file_id"], "archive-id")
                self.assertEqual(kwargs["group_id"], 123456)
                return {"data": {"base64": payload}}
            return None

        event = _FakeEvent(
            "/tja", chain=[_Reply(id="1234")], bot=SimpleNamespace(call_action=action)
        )
        with patch.object(self.main, "render_mp4", return_value=b"video") as render:
            self.assertEqual(await self.run_command(event), [])
        self.assertEqual(render.call_args.args[0].title, "夏祭り")
        self.assertIsInstance(event.sent[-1].chain[0], _Video)

    async def test_same_message_pair_in_either_order(self):
        song, score = self.root / "music.ogg", self.root / "test.tja"
        song.write_bytes(MUSIC)
        score.write_bytes(CHART.encode())
        items = [_File(song.name, resolved=song), _File(score.name, resolved=score)]
        for chain in (
            items,
            [_Reply(chain=items[::-1])],
            [items[0], _Reply(chain=[items[1]])],
            [items[1], _Reply(chain=[items[0]])],
        ):
            event = _FakeEvent("/tja 里", chain=chain)
            with patch.object(self.main, "render_mp4", return_value=b"video") as render:
                self.assertEqual(await self.run_command(event), [])
                self.assertEqual(render.call_args.args[0].course, "Edit")
        self.assertFalse((self.root / "history").exists())

    async def test_attachment_and_quoted_counterpart_from_onebot(self):
        song = self.root / "track.ogg"
        song.write_bytes(MUSIC)
        bot = SimpleNamespace(
            call_action=AsyncMock(
                return_value={
                    "group_id": 123456,
                    "message": [
                        {
                            "type": "file",
                            "data": {
                                "name": "score.tja",
                                "base64": base64.b64encode(CHART.encode()).decode(),
                            },
                        }
                    ],
                }
            )
        )
        event = _FakeEvent(
            "/tja", chain=[_File("track.ogg", resolved=song), _Reply(id="123")], bot=bot
        )
        with patch.object(self.main, "render_mp4", return_value=b"video") as render:
            self.assertEqual(await self.run_command(event), [])
        chart, _ = render.call_args.args
        self.assertIsInstance(chart, loader.ImportedChart)
        self.assertEqual(chart.course, "Oni")
        self.assertFalse(chart.audio_path.parent.exists())

    async def test_invalid_pack_arguments_only_suggest_help(self):
        event = self.quoted("#2 #3")
        self.assertEqual(await self.run_command(event), [self.main.USAGE_HINT])
        self.assertFalse(event.sent)

    async def test_invalid_packs_and_foreign_group_do_not_generate(self):
        with (
            patch.object(self.plugin.model, "generate", side_effect=AssertionError),
            patch.object(self.main, "render_mp4", side_effect=AssertionError),
        ):
            for payload, expected in (
                (b"bad", "谱包"),
                (zip_bytes([("demo.ogg", MUSIC)]), "tja"),
                (zip_bytes([("demo.tja", CHART)]), "mp3"),
                (zip_bytes([("demo.tja", CHART), ("track.mp3", b"not audio")]), "配乐"),
                (
                    zip_bytes([("x.tja", CHART), ("a.ogg", MUSIC), ("b.ogg", MUSIC)]),
                    "配乐",
                ),
            ):
                self.pack.write_bytes(payload)
                event = self.quoted()
                (error,) = await self.run_command(event)
                self.assertIn(expected, error)
                self.assertFalse(event.sent)
            bot = SimpleNamespace(
                call_action=AsyncMock(return_value={"group_id": 9999, "message": []})
            )
            (error,) = await self.run_command(
                _FakeEvent("/tja", chain=[_Reply()], bot=bot)
            )
            self.assertIn("失效", error)
        self.assertFalse((self.root / "history").exists())

    async def test_failed_send_cleans_up_and_replay_rejects_packages(self):
        def reject(msg):
            if isinstance(msg.chain[0], _Video):
                return OSError("send failed")
            return None

        with patch.object(self.main, "render_mp4", return_value=b"video") as render:
            (error,) = await self.run_command(self.quoted(send_side_effect=reject))
            self.assertIn("发送失败", error)
            self.assertFalse(render.call_args.args[0].audio_path.parent.exists())
        with self.assertRaises(chat.ChatAudioError):
            await chat.extract_chat_audio(self.quoted(), self.root)

    @unittest.skipUnless(which("ffmpeg"), "FFmpeg required")
    async def test_real_ogg_and_mp3_render_audible_music_in_video(self):
        for ext in ("ogg", "mp3"):
            song = self.root / ("track." + ext)
            await asyncio.to_thread(
                subprocess.run,
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    "sine=frequency=440:duration=3",
                    str(song),
                ],
                check=True,
            )
            self.pack.write_bytes(
                zip_bytes(
                    [
                        ("曲.tja", CHART.replace("音源/夏.OGG", song.name)),
                        (song.name, song.read_bytes()),
                    ]
                )
            )
            payloads = []

            def capture(msg, received=payloads):
                seg = msg.chain[0]
                if isinstance(seg, _Video):
                    received.append(Path(seg.path).read_bytes())

            self.assertEqual(
                await self.run_command(self.quoted(send_side_effect=capture)), []
            )
            self.assertIn(b"ftyp", payloads[0][:20])
            result = await asyncio.to_thread(
                subprocess.run,
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-i",
                    "pipe:0",
                    "-map",
                    "0:a:0",
                    "-ac",
                    "1",
                    "-ar",
                    "8000",
                    "-f",
                    "f32le",
                    "pipe:1",
                ],
                input=payloads[0],
                capture_output=True,
                check=True,
            )
            pcm = np.frombuffer(result.stdout, dtype="<f4")
            self.assertGreater(len(pcm), 4.4 * 8000)
            # Music starts 250 ms before the first hit, after a silent lead-in.
            self.assertLess(np.max(np.abs(pcm[:8000])), 0.001)
            self.assertGreater(np.std(pcm[10500:11800]), 0.01)
            self.assertGreater(np.max(np.abs(pcm[12000:13500])), 0.1)
        self.assertFalse((self.root / "history").exists())
