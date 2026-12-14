import hashlib
import json
import unittest
from dataclasses import replace
from importlib import import_module
from unittest.mock import patch

import numpy as np
from test_audio8 import generator
from test_chart import SCHEMA, defaults
from test_first8 import ROOT, chart_module, first8
from test_video import video

swift = import_module(f"{ROOT.name}.swift32")


class Swift32Tests(unittest.TestCase):
    def setUp(self):
        config = defaults(SCHEMA)
        config["chart"].update(bpm=180, beats=32, difficulty_constant=9.5)
        config["model"].update(seed=17, subdivision="16")
        self.chart = chart_module.ChartRequest.from_config(config, ROOT, [])
        self.options = first8.GenerationOptions.from_config(config, self.chart)
        self.router = generator.ChartGenerator()

    def test_onnx_is_trained_pinned_and_repeatable(self):
        model = swift.Swift32()
        folder = ROOT / "models" / model.code / model.run
        self.assertEqual(
            hashlib.sha256((folder / "swift32.onnx").read_bytes()).hexdigest(),
            model.sha256,
        )
        for name in ("training", "val", "test", "test-r3"):
            report = json.loads((folder / f"{name}.json").read_bytes())
            self.assertEqual(report["sha256"], model.sha256)
            self.assertEqual(report["run"], model.run)
            if name == "training":
                self.assertEqual(report["split"], "train")
                self.assertGreater(report["don"] * report["kat"], 0)
            else:
                self.assertEqual(report["generation"]["split"], name.split("-")[0])
                self.assertEqual(
                    report["generation"]["base"],
                    "audio8-r3" if name.endswith("-r3") else "audio8-r2",
                )
                self.assertGreater(report["generation"]["adjacent_32"], 0)
        base = self.router.generate(self.chart, self.options)
        options = replace(self.options, specialist=model.code)
        enhanced = self.router.generate(self.chart, options)
        self.assertEqual(enhanced, self.router.generate(self.chart, options))
        self.assertEqual(self.router.generate(self.chart, self.options), base)
        self.assertEqual(enhanced["hits"], base["hits"] + enhanced["added_32"])
        self.assertGreater(enhanced["added_32"], 0)
        self.assertEqual(enhanced["tja"], self.chart.render_tja(enhanced["bars"]))
        self.assertEqual(
            video._model_watermark(enhanced["model"], enhanced["model_version"]),
            "Swift32  ·  " + model.run[:15],
        )

    def test_exact_mixed_grid_tail_timing_and_changed_hit_indices(self):
        for tail in (1, 2, 3, 4):
            chart = replace(self.chart, beats=4 + tail, bar_bpms=(180, 150))
            mixed = list("100" * 16)
            mixed[8] = "2"
            mixed[36] = "3"
            bars = ["".join(mixed), "1212" * tail]
            original = video._notes_in_bars(bars, tail)
            big = next(i for i, (_, note) in enumerate(original) if note == "3")
            result = {"model": "original", "bars": bars, "changed_hits": [big]}
            out = swift.Swift32().apply(chart, result, 10.5)
            combined = video._notes_in_bars(out["bars"], tail)
            self.assertEqual(
                [combined[i] for i in out["changed_hits"]], [original[big]]
            )
            self.assertTrue(set(original).issubset(combined))
            inserted = set(combined) - set(original)
            self.assertEqual({combined[i] for i in out["added_hits"]}, inserted)
            self.assertEqual(len(inserted), out["added_32"])
            self.assertTrue(inserted)
            self.assertIn("#BPMCHANGE 150", out["tja"])
            if tail < 4:
                self.assertIn(f"#MEASURE {tail}/4", out["tja"])
            for t, note in inserted:
                self.assertIn(note, "12")
                self.assertEqual((96 * t) % 6, 3)
                self.assertLess(chart.seconds_at(t), chart.duration)
                self.assertGreater(abs(t - original[big][0]), 12 / 96)
                self.assertIn(t - 1 / 32, [prev for prev, _ in original])
                self.assertAlmostEqual(
                    chart.seconds_at(t) - chart.seconds_at(t - 1 / 32),
                    60 / chart.bar_bpms[int(t)] / 8,
                )

    def test_odd_32nd_targets_are_hidden_from_network_inputs(self):
        grid = np.zeros((1, 96), np.uint8)
        grid[0, ::6] = 1
        pos, x = swift.candidates(grid)
        grid[0, 3::6] = 2
        after, y = swift.candidates(grid)
        np.testing.assert_equal(pos, after)
        np.testing.assert_equal(x, y)
        grid[0, 6] = 2
        self.assertFalse(np.array_equal(x, swift.candidates(grid)[1]))

    def test_bad_specialist_cannot_switch_or_break_primary_model(self):
        error = chart_module.ChartConfigError
        with self.assertRaises(error):
            self.router.switch("swift32", "audio8-r2")
        with self.assertRaises(error):
            self.router.generate(
                self.chart, replace(self.options, specialist="audio8-r1")
            )
        with patch.object(
            swift, "load_cpu_session", side_effect=ValueError("checksum")
        ):
            with self.assertRaisesRegex(error, "雨燕"):
                self.router.generate(
                    self.chart, replace(self.options, specialist="swift32")
                )
            self.assertTrue(self.router.generate(self.chart, self.options)["hits"])
        self.assertEqual(self.router.audio_release.id, "audio8-r2")
