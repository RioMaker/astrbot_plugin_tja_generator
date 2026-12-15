import json
import shutil
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
from test_audio8 import audio8, generator
from test_audio_analysis import _render_pulse_track
from test_first8 import ROOT, chart_module, first8
from test_releases import releases

sections = audio8.sections
R5 = releases.SECTIONAL


class SectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = audio8.AudioEightModel(R5)
        cls.chart = chart_module.ChartRequest(
            "audio",
            "",
            "R5",
            "Oni",
            8,
            150,
            0,
            96,
            "song.wav",
            False,
            audio_path=ROOT / "song.wav",
        )
        # A quiet interlude straddles the 8-bar inference boundary.
        pcm = _render_pulse_track(
            sr=22050,
            duration=38.4,
            events=[
                (i / 10, 0.9 if i % 4 == 0 else 0.35, 180.0, 0.3)
                for i in range(384)
                if not 80 <= i < 176 and (i % 2 == 0 or i >= 240)
            ],
        )
        cls.opts = first8.GenerationOptions(
            "mid", "balanced", 16, 8.5, 17, audio_pcm=pcm
        )
        cls.mel = audio8.features(pcm)

    def generate(self, chart=None, **changes):
        return self.model.generate_features(
            self.mel, chart or self.chart, replace(self.opts, **changes)
        )

    def test_trained_graph_and_cross_window_break(self):
        self.model.verify()
        result = self.generate()
        self.assertEqual(self.generate(), result)
        self.assertEqual(result["section_run"], R5.section_run)
        self.assertNotIn("NaN", json.dumps(result, allow_nan=False))
        self.assertTrue(
            any(
                s["first"] <= 7 and s["last"] >= 10 and not s["hits"]
                for s in result["sections"]
            )
        )
        self.assertGreater(
            sum(s["hits"] for s in result["sections"] if s["first"] >= 12), 0
        )
        self.assertNotEqual(
            result["bars"],
            audio8.AudioEightModel(releases.ADAPTIVE).generate_features(
                self.mel, self.chart, self.opts
            )["bars"],
        )
        self.check_summary(result, self.chart)

    def check_summary(self, result, chart):
        rows = result["sections"]
        self.assertEqual(
            [s["first"] for s in rows], [1] + [s["last"] + 1 for s in rows[:-1]]
        )
        self.assertEqual(rows[-1]["last"], chart.measures)
        self.assertEqual(sum(s["hits"] for s in rows), result["hits"])
        self.assertAlmostEqual(
            sum(s["seconds"] for s in rows), chart.duration, delta=0.0051 * len(rows)
        )
        for row in rows:
            bars = result["bars"][row["first"] - 1 : row["last"]]
            self.assertEqual(row["hits"], sum(len(b) - b.count("0") for b in bars))

    def test_partial_bar_tempo_grid_and_offsets(self):
        chart = replace(
            self.chart, bpm=150, bar_bpms=(150,) * 8 + (180,) * 12, beats=79, offset=0.8
        )
        grids = (4, 8, 12, 16, 24, 48) * 3 + (16, 16)
        result = self.generate(chart, bar_subdivisions=grids)
        self.check_summary(result, chart)
        self.assertIn("#BPMCHANGE 180", result["tja"])
        self.assertIn("#MEASURE 3/4", result["tja"])
        for i, bar in enumerate(result["bars"]):
            beats = 3 if i == 19 else 4
            for tick, digit in enumerate(bar):
                if digit != "0":
                    self.assertEqual((tick * beats * grids[i]) % (4 * len(bar)), 0)
                    if i == 0:
                        self.assertGreaterEqual(tick / len(bar), 0.5)
        with self.assertRaises(audio8.AudioAnalysisError):
            self.generate(replace(self.chart, offset=-100.0))

    def test_short_clip_uses_prior_without_artificial_endings(self):
        chart = replace(self.chart, beats=32)
        old = audio8.AudioEightModel(releases.ADAPTIVE)
        with patch.object(sections, "predict", side_effect=AssertionError):
            result = self.generate(chart)
        self.assertEqual(result["sections"], [])
        self.assertEqual(
            result["tja"], old.generate_features(self.mel, chart, self.opts)["tja"]
        )

    def test_target_constant_and_color_are_independent_controls(self):
        totals = [self.generate(source_constant=c)["hits"] for c in (7.5, 8.5, 9.5)]
        self.assertLess(totals[0], totals[1])
        self.assertLess(totals[1], totals[2])
        base = self.generate()
        other = self.generate(style="complex", seed=29, big_style="off")
        self.assertEqual(base["sections"], other["sections"])
        self.assertFalse(set("34") & set("".join(other["bars"])))

    def test_specialist_stats_reflect_final_notes(self):
        service = generator.ChartGenerator()
        service.switch(R5.id, releases.STABLE.id)
        for specialist in ("滚奏", "超车"):
            result = service.generate(
                self.chart, replace(self.opts, specialist=specialist)
            )
            self.check_summary(result, self.chart)
            self.assertEqual(result["base_version"], R5.id)

    def test_section_file_damage_never_changes_a_pin(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            service = generator.ChartGenerator(root)
            service.switch(R5.id, releases.STABLE.id)
            pin = root / "audio8-selection.json"
            saved = pin.read_bytes()
            local = root / "local"
            shutil.copytree(audio8.ASSETS, local)
            (local / R5.section_run / "sections.onnx").write_bytes(b"damaged")
            with patch.object(audio8, "ASSETS", local):
                fallback = generator.ChartGenerator(root)
                self.assertEqual(fallback.audio_release, releases.LEGACY)
                with self.assertRaisesRegex(ValueError, "checksum"):
                    fallback.switch(R5.id, releases.LEGACY.id)
            self.assertEqual(pin.read_bytes(), saved)
            self.assertEqual(generator.ChartGenerator(root).audio_release, R5)

    def test_only_valid_whole_song_reports_are_shown(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "audio8" / R5.section_run
            folder.mkdir(parents=True)
            bad = json.loads(
                (audio8.ASSETS / R5.section_run / "test.json").read_bytes()
            )
            bad["versions"][R5.id]["hashes"]["sections"] = "unrelated"
            (folder / "test.json").write_text(json.dumps(bad))
            with patch.object(releases, "MODEL_DIR", Path(tmp)):
                self.assertIsNone(releases.score_report(test=True)["sections"])
                self.assertIsNone(releases.section_report())
                self.assertIn(R5.id, releases.score_report()["versions"])

    def test_segment_edges_follow_changes_and_retain_true_silence(self):
        signal = np.repeat([3, 10, 3], [6, 7, 9])
        self.assertEqual(
            sections.boundaries(signal, signal / 10, signal * 0), [0, 6, 13, 22]
        )
        chart = replace(self.chart, beats=17)
        summary = sections.summary([0, 2, 4, 5], chart, ["1111", "0", "0", "0", "1011"])
        self.assertEqual(summary[1]["seconds"], 4.8)
        self.assertEqual(summary[1]["last"], 4)
        self.assertEqual(summary[-1]["fast_pairs"], 1)

    def test_invalid_planner_output_fails_closed(self):
        class Broken:
            def run(self, outputs, values):
                return (np.full((1, 9, 5), np.nan),)

        with self.assertRaisesRegex(ValueError, "乐段"):
            sections.predict(Broken(), np.zeros((9, 67), np.float32))
