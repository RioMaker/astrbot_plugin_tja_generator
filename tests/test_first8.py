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
        self.config["model"]["subdivision"] = "16"
        current = self.options()
        self.config.pop("model")
        self.config.pop("sampling")
        self.assertEqual(self.options(), current)
        for settings, message in (
            ({"beats": 33}, "1～32 拍"),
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
            (None, "高级采样参数"),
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
        self.config["model"]["subdivision"] = "16"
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

    def test_configured_beats_bpm_and_difficulty_drive_generation(self):
        chart_settings = self.config["chart"]
        chart_settings.update(beats=7, bpm=180.25, difficulty_constant=9.1)
        self.config["model"].update(seed=17, source_constant=3.0, subdivision="16")

        def generate():
            chart = chart_module.ChartRequest.from_config(
                self.config, ROOT, SCHEMA["audio_files"]["file_types"]
            )
            return self.model.generate(
                chart, first8.GenerationOptions.from_config(self.config, chart)
            )

        result = generate()
        self.assertEqual(result["beats"], 7)
        self.assertIn("BPM:180.25\n", result["tja"])
        self.assertIn("\n#MEASURE 3/4\n", result["tja"])
        self.assertEqual([len(bar) for bar in result["bars"]], [16, 12])
        self.assertGreater(result["hits"], 0)

        chart_settings["difficulty_constant"] = 0.0
        self.assertIsNone(self.options().source_constant)
        self.assertNotEqual(generate()["bars"], result["bars"])
        chart_settings.update(bpm=240, difficulty_constant=9.1)
        self.assertNotEqual(generate()["bars"], result["bars"])
        chart_settings["difficulty_constant"] = 11.2
        with self.assertRaisesRegex(chart_module.ChartConfigError, "难度系数"):
            generate()

    def test_page_parameters_apply_only_to_the_current_request(self):
        self.config["chart"].update(bpm=150.5, beats=20, difficulty_constant=9.1)
        extensions = SCHEMA["audio_files"]["file_types"]
        parameters = {"bpm": 180.25, "beats": 7, "difficulty_constant": 0}
        chart = chart_module.ChartRequest.from_config(
            self.config, ROOT, extensions, parameters=parameters
        )
        options = first8.GenerationOptions.from_config(
            self.config, chart, parameters=parameters
        )
        self.assertEqual((chart.bpm, chart.beats), (180.25, 7))
        self.assertIsNone(options.source_constant)
        self.assertIn("#MEASURE 3/4", chart.blank_tja())
        defaults = chart_module.ChartRequest.from_config(self.config, ROOT, extensions)
        self.assertEqual((defaults.bpm, defaults.beats), (150.5, 20))
        self.assertEqual(
            first8.GenerationOptions.from_config(self.config, defaults).source_constant,
            9.1,
        )

        with self.assertRaisesRegex(chart_module.ChartConfigError, "总拍数"):
            chart_module.ChartRequest.from_config(
                self.config, ROOT, extensions, parameters={"beats": -1}
            )
        with self.assertRaisesRegex(chart_module.ChartConfigError, "难度系数"):
            first8.GenerationOptions.from_config(
                self.config, chart, parameters={"difficulty_constant": -1}
            )

    def test_sparse_grid_still_contains_notes_at_supported_bpm_boundaries(self):
        self.config["model"]["subdivision"] = "16"
        for bpm, subdivision, beats in ((120, 4, 1), (120, 4, 32), (240, 48, 32)):
            with self.subTest(bpm=bpm, subdivision=subdivision, beats=beats):
                chart = replace(self.chart, bpm=bpm, beats=beats)
                options = replace(
                    self.options(), seed=81, pressure="low", subdivision=subdivision
                )
                result = self.model.generate(chart, options)
                bars = result["bars"]
                self.assertEqual(len(bars), chart.measures)
                self.assertEqual(sum(map(len, bars)), beats * subdivision // 4)
                for bar in bars:
                    self.assertRegex(bar, r"^[0-4]+$")
                self.assertGreater(result["hits"], 0)

    def test_auto_sections_mix_rhythms_beyond_sixteenth(self):
        self.config["chart"].update(bpm=180.0, beats=32, difficulty_constant=9.5)
        self.config["model"].update(
            pressure="high", style="complex", subdivision="auto", seed=17
        )
        chart = chart_module.ChartRequest.from_config(
            self.config, ROOT, SCHEMA["audio_files"]["file_types"]
        )
        options = first8.GenerationOptions.from_config(self.config, chart)
        self.assertTrue(options.auto_sections)
        self.assertIsNotNone(options.bar_subdivisions)
        self.assertGreater(max(options.bar_subdivisions), 16)
        self.assertGreater(len(set(options.bar_rhythm_roles)), 1)

        first = self.model.generate(chart, options)
        self.assertEqual(first, self.model.generate(chart, options))
        self.assertEqual(len(first["bars"]), 8)
        self.assertTrue(any(len(bar) > 16 for bar in first["bars"]))
        self.assertGreater(len({len(bar) for bar in first["bars"]}), 1)

    def test_difficulty_constant_monotonically_controls_whole_song_density(self):
        bar_pressures = ("low",) * 4 + ("mid",) * 4 + ("high",) * 4
        hit_counts = []
        for constant in (3.0, 6.0, 8.5, 10.5):
            self.config["chart"].update(
                bpm=180.0, beats=48, difficulty_constant=constant
            )
            self.config["model"].update(
                pressure="mid", style="complex", subdivision="auto", seed=17
            )
            chart = chart_module.ChartRequest.from_config(
                self.config, ROOT, SCHEMA["audio_files"]["file_types"]
            )
            options = first8.GenerationOptions.from_config(
                self.config,
                chart,
                allow_extended=True,
                bar_pressures=bar_pressures,
            )
            result = self.model.generate(chart, options)
            hit_counts.append(result["hits"])
        self.assertLess(hit_counts[0], hit_counts[1])
        self.assertLess(hit_counts[1], hit_counts[2])
        self.assertLess(hit_counts[2], hit_counts[3])

    def test_allowed_subdivisions_constrains_dense_notes_while_keeping_scatter_notes(
        self,
    ):
        self.config["chart"].update(bpm=180.0, beats=32, difficulty_constant=9.8)
        self.config["model"].update(
            pressure="high", style="complex", subdivision="auto", seed=17
        )
        chart = chart_module.ChartRequest.from_config(
            self.config, ROOT, SCHEMA["audio_files"]["file_types"]
        )
        # Allow 16th and 24th (+ scatter 4th/8th), forbidding 48th.
        opt_16_24 = first8.GenerationOptions.from_config(
            self.config, chart, allowed_subdivisions=(16, 24)
        )
        self.assertNotIn(48, opt_16_24.bar_subdivisions)
        res_16_24 = self.model.generate(chart, opt_16_24)
        for bar in res_16_24["bars"]:
            self.assertNotEqual(len(bar), 48)
            self.assertIn(len(bar), (1, 4, 8, 12, 16, 24))

        # Allow only 16th (+ scatter 4th/8th), forbidding 12th/24th/48th.
        opt_16_only = first8.GenerationOptions.from_config(
            self.config, chart, allowed_subdivisions=(16,)
        )
        self.assertTrue(all(sub in (4, 8, 16) for sub in opt_16_only.bar_subdivisions))
        res_16_only = self.model.generate(chart, opt_16_only)
        for bar in res_16_only["bars"]:
            self.assertIn(len(bar), (1, 4, 8, 16))

    def test_avoids_long_monotone_eighth_loops_and_preserves_breathing_zones(self):
        def _measure_phrasing(bars: list[str]) -> tuple[int, int, int, int]:
            dense_parts = []
            for bar in bars:
                if bar == "0":
                    dense_parts.append("0" * first8.CELLS)
                else:
                    stride = first8.CELLS // len(bar)
                    dense_parts.append("".join(ch + "0" * (stride - 1) for ch in bar))
            dense = "".join(dense_parts)
            nonzero = [idx for idx, ch in enumerate(dense) if ch != "0"]
            gaps = [nonzero[i + 1] - nonzero[i] for i in range(len(nonzero) - 1)]
            cur_tight = max_tight = 0
            cur_norest = max_norest = 0
            cur_eighth = max_eighth = 0
            for gap in gaps:
                cur_tight = cur_tight + gap if gap < 6 else 0
                max_tight = max(max_tight, cur_tight)
                cur_norest = cur_norest + gap if gap < 9 else 0
                max_norest = max(max_norest, cur_norest)
                cur_eighth = cur_eighth + 1 if gap == 6 else 0
                max_eighth = max(max_eighth, cur_eighth)
            rest_zones = sum(1 for gap in gaps if gap >= 9)
            return max_tight, max_norest, max_eighth, rest_zones

        for seed in (17, 42, 77):
            with self.subTest(case="const_8_auto", seed=seed):
                self.config["chart"].update(
                    bpm=170.0, beats=64, difficulty_constant=8.0
                )
                self.config["model"].update(
                    pressure="mid", style="complex", subdivision="auto", seed=seed
                )
                chart = chart_module.ChartRequest.from_config(
                    self.config, ROOT, SCHEMA["audio_files"]["file_types"]
                )
                options = first8.GenerationOptions.from_config(
                    self.config, chart, allow_extended=True
                )
                res = self.model.generate(chart, options)
                max_tight, max_norest, max_eighth, rest_zones = _measure_phrasing(
                    res["bars"]
                )
                self.assertLessEqual(max_eighth, 7)
                self.assertLessEqual(max_tight, 48)
                self.assertLessEqual(max_norest, 78)
                self.assertGreaterEqual(rest_zones, 10)

            with self.subTest(case="const_8_audio_16_24", seed=seed):
                self.config["chart"].update(
                    bpm=170.0, beats=64, difficulty_constant=8.0
                )
                self.config["model"].update(
                    pressure="mid", style="complex", subdivision="auto", seed=seed
                )
                chart = chart_module.ChartRequest.from_config(
                    self.config, ROOT, SCHEMA["audio_files"]["file_types"]
                )
                options = first8.GenerationOptions.from_config(
                    self.config,
                    chart,
                    allow_extended=True,
                    bar_pressures=("low",) * 4
                    + ("mid",) * 4
                    + ("high",) * 4
                    + ("mid",) * 4,
                    bar_subdivisions=(16,) * 4 + (16,) * 4 + (24,) * 4 + (16,) * 4,
                    bar_rhythm_roles=("straight",) * 4
                    + ("straight",) * 4
                    + ("stream24",) * 4
                    + ("straight",) * 4,
                    allowed_subdivisions=(16, 24),
                )
                res = self.model.generate(chart, options)
                max_tight, max_norest, max_eighth, rest_zones = _measure_phrasing(
                    res["bars"]
                )
                self.assertLessEqual(max_eighth, 7)
                self.assertLessEqual(max_norest, 78)
                self.assertGreaterEqual(rest_zones, 10)
                for bar in res["bars"]:
                    self.assertNotEqual(len(bar), 48)

            with self.subTest(case="const_10_auto", seed=seed):
                self.config["chart"].update(
                    bpm=180.0, beats=64, difficulty_constant=10.0
                )
                self.config["model"].update(
                    pressure="mid", style="complex", subdivision="auto", seed=seed
                )
                chart = chart_module.ChartRequest.from_config(
                    self.config, ROOT, SCHEMA["audio_files"]["file_types"]
                )
                options = first8.GenerationOptions.from_config(
                    self.config, chart, allow_extended=True
                )
                res = self.model.generate(chart, options)
                max_tight, max_norest, max_eighth, rest_zones = _measure_phrasing(
                    res["bars"]
                )
                self.assertLessEqual(max_eighth, 7)
                self.assertLessEqual(max_tight, 72)
                self.assertLessEqual(max_norest, 120)
                self.assertGreaterEqual(rest_zones, 5)
