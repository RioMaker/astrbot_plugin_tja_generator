"""Public command and clock invariants of the independent meter model."""

import asyncio
import tempfile
import unittest
from dataclasses import replace
from importlib import import_module
from itertools import pairwise
from pathlib import Path
from unittest.mock import patch

from test_chart import SCHEMA, defaults
from test_chat_command import (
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
from test_first8 import ROOT, chart_module, first8

mayoi = import_module(f"{ROOT.name}.mayoi")
video = import_module(f"{ROOT.name}.video")
parse = chat_audio.parse_tja_command
COMMAND = "10 模型=里魔宵月"


class MayoiTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name)
        cfg = defaults(SCHEMA)
        cfg["model"]["seed"] = 281
        cfg["chart"]["beats"] = 32
        self.cfg = cfg
        self.chart = chart_module.ChartRequest.from_config(
            cfg, self.directory, SCHEMA["audio_files"]["file_types"]
        )
        self.options = first8.GenerationOptions.from_config(
            cfg, self.chart, specialist=mayoi.Mayoi.name
        )

    def test_explicit_argument_only_and_rating(self):
        spec = parse(COMMAND, has_audio=False)
        self.assertEqual((spec.course, spec.bpm, spec.level), ("Edit", 105, 10))
        self.assertEqual(spec.difficulty_constant, 10)
        self.assertIsNone(parse(COMMAND, has_audio=True).bpm)
        song = parse("夏祭り " + COMMAND, has_audio=False)
        self.assertEqual((song.song_query, song.specialist), ("夏祭り", "里魔宵月"))
        self.assertIsNone(parse("里魔宵月", has_audio=False).specialist)
        self.assertIsNone(parse("10", has_audio=True).specialist)
        self.assertEqual(parse("105 " + COMMAND, has_audio=True).bpm, 105)
        self.assertEqual(parse(COMMAND + " 鬼", has_audio=False).course, "Oni")
        for invalid, audio in (
            ("10", False),
            ("105 10", False),
            ("10 里魔宵月", True),
            ("10 模型=M1", True),
            ("10 模型=魔宵月", True),
            (COMMAND + " 【16，24】", False),
            (COMMAND + " 超车", True),
            (COMMAND + " 偏复合", True),
            (COMMAND + " 大饼=关闭", True),
            (COMMAND + " bpm=54", True),
        ):
            with (
                self.subTest(invalid=invalid),
                self.assertRaises(chat_audio.CommandUsageError),
            ):
                parse(invalid, has_audio=audio)
        with self.assertRaises(chart_module.ChartConfigError):
            first8.GenerationOptions.from_config(self.cfg, replace(self.chart, bpm=105))

    def test_real_model_is_seeded_and_preserves_short_odd_and_fast_clocks(self):
        model = mayoi.Mayoi()
        for beats, bpm in ((1, 240), (7, 55), (19, 179.25), (32, 105)):
            chart = replace(self.chart, beats=beats, bpm=bpm, level=10)
            result = model.generate(chart, self.options)
            meters = result["meter_units"]
            self.assertEqual(sum(meters), 4 * beats)
            bars = result["bars"]
            self.assertEqual(len(meters), len(bars))
            self.assertTrue(
                all(1 <= len(b) <= 2400 and set(b) <= set("01234") for b in bars)
            )
            positions = chart_module.notes_in_bars(
                bars, chart.last_measure_beats, meters
            )
            self.assertEqual(len(positions), result["hits"])
            times = [chart.seconds_at(p) for p, _ in positions]
            self.assertLess(times[-1], chart.duration)
            self.assertTrue(all(b - a >= 0.058 - 1e-8 for a, b in pairwise(times)))
        self.assertTrue(any(n % 4 for n in meters))
        self.assertEqual(result, model.generate(chart, self.options))
        self.assertNotEqual(
            bars, model.generate(chart, replace(self.options, seed=282))["bars"]
        )
        self.assertEqual(video._model_watermark(model.run, model.version), "里魔宵月")

    def test_change_inside_odd_measure_and_back_to_common_time(self):
        chart = replace(
            self.chart,
            bpm=120,
            beats=9,
            meter_units=(9, 11, 16),
            beat_bpms=(120, 120, 150, 150, 180, 180, 180, 180, 180),
        )
        bars = ["12", "1", "2"]
        tja = chart.render_tja(bars)
        self.assertIn("#MEASURE 9/16\n1000000002000000\n#BPMCHANGE 150\n00,", tja)
        self.assertIn("#MEASURE 11/16\n1000000\n#BPMCHANGE 180\n0000,", tja)
        self.assertIn("#MEASURE 16/16\n2,", tja)
        self.assertEqual(chart.bar_lines, (0, 9 / 16, 20 / 16, 36 / 16))
        notes = chart_module.notes_in_bars(
            bars, chart.last_measure_beats, chart.meter_units
        )
        self.assertEqual([p for p, _ in notes], [0, 9 / 32, 9 / 16, 20 / 16])
        self.assertAlmostEqual(chart.duration, 1 + 0.8 + 5 / 3)
        self.assertAlmostEqual(chart.seconds_at(notes[2][0]), 1.1)

    def test_corrupt_asset_is_rejected(self):
        model = mayoi.Mayoi()
        model.directory = self.directory
        (self.directory / "manifest.json").write_text("{}", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "校验失败"):
            model.generate(self.chart, self.options)

    def test_chat_with_and_without_record_never_runs_base_networks(self):
        saved = _install_astrbot_stubs(self.directory)
        self.addCleanup(_restore_astrbot_stubs, saved)
        main = import_module(f"{ROOT.name}.main")
        plugin = main.TjaGenerator(_FakeContext(), _FakeConfig(self.cfg, SCHEMA))
        initial = plugin.model.audio_release
        wav = _write_test_wav(
            self.directory / "drums.wav", duration=8, pulses_per_beat=4
        )

        async def run(event):
            return [item async for item in plugin.cmd_tja(event)]

        for audio in (False, True):
            chain = (
                [_Reply(chain=[_Record(file="drums.wav", converted=wav)])]
                if audio
                else []
            )
            event = _FakeEvent("/tja " + COMMAND, chain=chain)
            with (
                patch.object(
                    plugin.model._parameters, "generate", side_effect=AssertionError
                ),
                patch.object(
                    plugin.model._audio, "generate", side_effect=AssertionError
                ),
                patch.object(main, "render_mp4", return_value=b"mp4") as render,
            ):
                self.assertEqual(asyncio.run(run(event)), [])
                self.assertEqual(len(event.sent), 2)
                render.assert_called_once()
                chart, bars = render.call_args.args
                self.assertEqual(chart.model_run, mayoi.Mayoi.run)
                self.assertEqual(chart.difficulty_constant, 10)
                self.assertEqual(chart.course, "Edit")
                self.assertEqual(chart.mode, "audio" if audio else "parameters")
                self.assertIn("#MEASURE", chart.render_tja(bars))
                self.assertEqual(sum(chart.meter_units), chart.beats * 4)
                key = "2" if audio else "1"
                replay = plugin.history.restore(key, self.directory)
                self.assertEqual(replay.chart.meter_units, chart.meter_units)
                self.assertEqual(replay.bars, bars)
                self.assertEqual(replay.chart.render_tja(bars), plugin.history.tja(key))
                self.assertIs(plugin.model.audio_release, initial)
        self.assertFalse((self.directory / "audio8-selection.json").exists())
