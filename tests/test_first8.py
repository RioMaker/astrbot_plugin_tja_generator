import sys
import unittest
from dataclasses import replace
from importlib import import_module
from pathlib import Path

from test_chart import SCHEMA, defaults

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))
chart_module = import_module(f"{ROOT.name}.chart")
first8 = import_module(f"{ROOT.name}.first8")


class FirstEightTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = first8.FirstEightModel()

    def setUp(self):
        self.config = defaults(SCHEMA)
        self.chart = chart_module.ChartRequest.from_config(
            self.config, ROOT, SCHEMA["audio_files"]["file_types"]
        )

    def options(self):
        return first8.GenerationOptions.from_config(self.config, self.chart)

    def test_legacy_settings_and_limits(self):
        current = self.options()
        self.config.pop("model")
        self.config.pop("sampling")
        self.assertEqual(self.options(), current)
        for settings, message in (
            ({"measures": 16}, "8 小节"),
            ({"bpm": 119.5}, "120～240"),
            ({"course": "Hard"}, "Oni"),
        ):
            with self.subTest(settings=settings):
                chart = replace(self.chart, **settings)
                self.assertTrue(chart.blank_tja())
                with self.assertRaisesRegex(ValueError, message):
                    first8.GenerationOptions.from_config(self.config, chart)
        for settings in (
            {"source_constant": 11.2},
            {"seed": True},
            {"subdivision": "32"},
        ):
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                self.config["model"] = settings
                self.options()

    def test_custom_sampling_settings_are_validated(self):
        self.config["sampling"].update(temperature=1.2, top_k=5, top_p=0.85)
        options = self.options()
        self.assertEqual(
            (options.temperature, options.top_k, options.top_p), (1.2, 5, 0.85)
        )
        for settings, message in (
            (None, "自定义生成参数"),
            ({"temperature": 0}, "采样温度"),
            ({"temperature": 2.1}, "采样温度"),
            ({"top_k": True}, "Top-k"),
            ({"top_k": 126}, "Top-k"),
            ({"top_p": 0}, "Top-p"),
            ({"top_p": float("nan")}, "Top-p"),
        ):
            with self.subTest(settings=settings):
                self.config["sampling"] = settings
                with self.assertRaisesRegex(chart_module.ChartConfigError, message):
                    self.options()

    def test_saved_sampling_parameters_change_the_seeded_chart(self):
        self.chart = replace(self.chart, bpm=180.25)
        self.config["model"]["seed"] = 17
        default_bars = self.model.generate(self.chart, self.options())["bars"]
        for settings in ({"temperature": 0.4}, {"top_k": 1}, {"top_p": 0.45}):
            with self.subTest(settings=settings):
                self.config["sampling"] = settings
                options = self.options()
                result = self.model.generate(self.chart, options)
                self.assertNotEqual(result["bars"], default_bars)
                self.assertGreater(result["hits"], 0)
                self.assertEqual(result, self.model.generate(self.chart, options))

    def test_cpu_inference_and_seeded_tja(self):
        self.chart = replace(
            self.chart,
            bpm=180.25,
            course="Edit",
            title="夏祭练习",
            audio_name="节奏 样本.wav",
            offset=-0.125,
            level=7,
        )
        options = replace(self.options(), seed=17, source_constant=9.1)
        first = self.model.generate(self.chart, options)
        self.assertEqual(first, self.model.generate(self.chart, options))
        self.assertEqual(first["model"], "20261209-111400-first8")
        headers, music = first["tja"].split("#START\n")
        self.assertEqual(
            headers,
            "TITLE:夏祭练习\nBPM:180.25\nWAVE:节奏 样本.wav\nOFFSET:-0.125\n\n"
            "COURSE:Edit\nLEVEL:7\n\n",
        )
        *bars, end = music.splitlines()
        self.assertEqual(end, "#END")
        self.assertEqual(len(bars), 8)
        for bar in bars:
            self.assertRegex(bar, r"^[0-4]{16},$")
        self.assertEqual(
            first["hits"], sum(note in "1234" for bar in bars for note in bar)
        )
        self.assertGreater(first["hits"], 0)

    def test_sparse_grid_still_contains_notes_at_supported_bpm_boundaries(self):
        for bpm, subdivision in ((120, 4), (240, 48)):
            with self.subTest(bpm=bpm, subdivision=subdivision):
                chart = replace(self.chart, bpm=bpm)
                options = replace(
                    self.options(), seed=81, pressure="low", subdivision=subdivision
                )
                result = self.model.generate(chart, options)
                bars = result["tja"].split("#START\n")[1].splitlines()[:-1]
                self.assertEqual(len(bars), 8)
                for bar in bars:
                    self.assertRegex(bar, rf"^[0-4]{{{subdivision}}},$")
                self.assertGreater(result["hits"], 0)
