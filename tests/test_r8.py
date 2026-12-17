"""Regression tests for Audio8 R8 rhythm LM decoding, long-song planning, and safety checks."""

import itertools
import tempfile
import unittest
from dataclasses import replace
from importlib import import_module
from pathlib import Path
from unittest.mock import patch

from test_audio8 import audio8, generator
from test_audio_analysis import _render_pulse_track
from test_chart import SCHEMA, defaults
from test_first8 import ROOT, chart_module, first8
from test_releases import R2, R6, releases

rhythm_lm = import_module(f"{ROOT.name}.rhythm_lm")
tja_import = import_module(f"{ROOT.name}.tja_import")
R8 = "audio8-r8"


class R8Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pcm = _render_pulse_track(
            sr=22050,
            duration=24.0,
            events=[
                (i / 6, 0.85 if i % 4 == 0 else 0.45, 180.0, 0.2) for i in range(144)
            ],
        )

    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.path = Path(self.folder.name)
        self.service = generator.ChartGenerator(self.path)
        config = defaults(SCHEMA)
        config["chart"].update(bpm=180.0, beats=32, level=9)
        config["model"].update(seed=17, subdivision="16")
        request = chart_module.ChartRequest.from_config(config, ROOT, [])
        self.chart = replace(
            request,
            mode="audio",
            audio_name="pulse.wav",
            audio_path=ROOT / "pulse.wav",
        )
        self.options = replace(
            first8.GenerationOptions.from_config(config, self.chart),
            audio_pcm=self.pcm,
        )

    def test_corrupt_rhythm_lm_rejects_switch_and_recovers(self):
        self.service.switch(R8, R2)
        state_file = self.path / "audio8-selection.json"
        saved = state_file.read_bytes()
        local = self.path / "assets"
        import shutil

        shutil.copytree(audio8.ASSETS, local)
        (local / releases.RHYTHM_LM.rhythm_run / "rhythm_lm.json").write_bytes(
            b"corrupt"
        )
        with patch.object(audio8, "ASSETS", local):
            restored = generator.ChartGenerator(self.path).catalog()
            self.assertEqual(restored["active"], "audio8-r1")
            self.assertTrue(restored["warning"])
            with self.assertRaises(ValueError):
                generator.ChartGenerator(self.path).switch(R8, "audio8-r1")
        self.assertEqual(state_file.read_bytes(), saved)
        self.assertEqual(generator.ChartGenerator(self.path).catalog()["active"], R8)

    def test_r8_grid_legality_and_no_adjacent_ticks(self):
        self.service.switch(R8, R2)
        for sub, auto in ((16, False), (12, False), (48, False), (16, True)):
            with self.subTest(sub=sub, auto=auto):
                opts = replace(
                    self.options,
                    subdivision=sub,
                    auto_sections=auto,
                    expected_version=R8,
                )
                result = self.service.generate(self.chart, opts)
                self.assertEqual(result["model_version"], R8)
                self.assertGreater(result["hits"], 0)
                _, _, bars_lines = tja_import._course(result["tja"], "Oni")
                parsed_hits = sum(
                    ch in "1234"
                    for line in bars_lines
                    if not line.startswith("#")
                    for ch in line
                )
                self.assertEqual(parsed_hits, result["hits"])
                # Verify no 1-tick adjacent hits in 48-cell resolution
                for bar_raw in result["bars"]:
                    step = 48 // len(bar_raw)
                    positions = [i * step for i, ch in enumerate(bar_raw) if ch != "0"]
                    if not auto:
                        stride = 48 // sub
                        self.assertTrue(all(p % stride == 0 for p in positions))
                    if len(positions) > 1:
                        self.assertTrue(
                            all(b - a >= 2 for a, b in itertools.pairwise(positions))
                        )

    def test_r8_style_keeps_positions_and_sizes_and_orders_switches(self):
        self.service.switch(R8, R2)
        results = {}
        for style in ("stamina", "balanced", "complex"):
            results[style] = self.service.generate(
                self.chart, replace(self.options, style=style, expected_version=R8)
            )
        self.assertEqual(
            results["balanced"],
            self.service.generate(
                self.chart, replace(self.options, expected_version=R8)
            ),
        )
        for a, b in (("stamina", "balanced"), ("balanced", "complex")):
            cells_a = [int(c) for bar in results[a]["bars"] for c in bar]
            cells_b = [int(c) for bar in results[b]["bars"] for c in bar]
            self.assertEqual([x > 0 for x in cells_a], [x > 0 for x in cells_b])
            self.assertEqual([x >= 3 for x in cells_a], [x >= 3 for x in cells_b])

    def test_r8_long_song_respects_empty_bars_and_calibration(self):
        self.service.switch(R8, R2)
        # 64 beats (16 bars) with silence in middle bars 8..11
        pcm = self.pcm.copy()
        sr = 22050
        # 16 bars at 180 BPM = 21.33s; bars 8..11 are [10.67s, 16.0s]
        pcm[int(10.7 * sr) : int(15.9 * sr)] = 0.0
        long_chart = replace(self.chart, beats=64, level=9)
        opts = replace(
            self.options,
            audio_pcm=pcm,
            source_constant=9.5,
            expected_version=R8,
        )
        result = self.service.generate(long_chart, opts)
        self.assertEqual(result["model_version"], R8)
        self.assertEqual(len(result["bars"]), 16)
        self.assertIn("calibration", result)
        self.assertGreater(result["hits"], 0)
        # Switch back cleanly
        self.assertEqual(self.service.switch(R6, R8)["active"], R6)
        self.assertEqual(self.service.switch(R2, R6)["active"], R2)
