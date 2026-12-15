import hashlib
import json
import unittest
from dataclasses import replace
from importlib import import_module
from io import BytesIO
from unittest.mock import patch

import numpy as np
from test_audio8 import generator
from test_chart import SCHEMA, defaults
from test_first8 import ROOT, chart_module, first8
from test_video import video

overtake = import_module(f"{ROOT.name}.overtake")
training = import_module(f"{ROOT.name}.tools.build_overtake")


class OvertakeTests(unittest.TestCase):
    def setUp(self):
        config = defaults(SCHEMA)
        config["chart"].update(bpm=180, beats=32, difficulty_constant=9.5)
        config["model"].update(seed=17, subdivision="16")
        self.chart = chart_module.ChartRequest.from_config(config, ROOT, [])
        self.options = first8.GenerationOptions.from_config(config, self.chart)
        self.router = generator.ChartGenerator()
        self.model = overtake.Overtake()

    def test_weights_and_partitions(self):
        folder = self.model.weights.parent
        digest = hashlib.sha256(self.model.weights.read_bytes()).hexdigest()
        self.assertEqual(digest, self.model.sha256)
        for name in ("training", "val", "test", "test-r3"):
            report = json.loads((folder / f"{name}.json").read_bytes())
            self.assertEqual(report["sha256"], digest)
            self.assertEqual(report["run"], self.model.run)
            if name == "training":
                self.assertEqual(report["split"], "train")
                self.assertEqual(report["code"], "C1")
                self.assertGreater(report["crossings"], 0)
                self.assertLess(report["max_error"], 1e-5)
            else:
                stats = report["generation"]
                self.assertEqual(stats["split"], name.split("-")[0])
                self.assertEqual(
                    stats["base"], "audio8-r3" if name.endswith("r3") else "audio8-r2"
                )
                self.assertGreater(stats["verified_crossings"], 0)
                self.assertLess(stats["max_distance_bars"], 0.9)

    def test_ranking_is_repeatable_and_all_original_hits_are_preserved(self):
        base = self.router.generate(self.chart, self.options)
        options = replace(self.options, specialist="超车")
        result = self.router.generate(self.chart, options)
        self.assertEqual(result, self.router.generate(self.chart, options))
        self.assertEqual(self.router.generate(self.chart, self.options), base)
        self.assertEqual(result["base_model"], base["model"])
        self.assertEqual(result["model_version"], "C1")
        self.assertEqual(
            video._model_watermark(result["model"], result["model_version"]), "超车"
        )
        self.assertEqual(result["bars"], base["bars"])
        self.assertEqual(result["hits"], base["hits"])
        self.assertTrue(result["overtake_hits"])
        self.assertEqual(
            len(result["overtake_hits"]), result["tja"].count("#SCROLL 1\n")
        )
        notes = chart_module.notes_in_bars(base["bars"], 4)
        for i in result["overtake_hits"]:
            a, b = result["hit_scrolls"][i : i + 2]
            self.assertEqual(b, 1)
            self.assertTrue(1 < a <= 2)
            gap = notes[i + 1][0] - notes[i][0]
            self.assertTrue(0.18 < gap * a / (a - 1) < 0.72)

    def test_mid_bar_scroll_and_reset_at_barline_preserve_partial_tail(self):
        chart = replace(
            self.chart, beats=6, bar_bpms=(180, 150), hit_scrolls=(1, 1.5, 2, 1)
        )
        self.assertIn(
            "#START\n10\n#SCROLL 1.5\n2,\n#SCROLL 1\n#BPMCHANGE 150\n"
            "#MEASURE 2/4\n#SCROLL 2\n3\n#SCROLL 1\n04,\n#END",
            chart.render_tja(["102", "304"]),
        )
        for beats in (1, 2, 3, 4):
            chart = replace(self.chart, beats=4 + beats, bar_bpms=(180, 150))
            result = {"bars": ["0", "12" * beats], "changed_hits": [1], "model": "r4"}
            updated = self.model.apply(chart, result, 10.0)
            self.assertEqual(updated["changed_hits"], [1])
            self.assertEqual(len(updated["overtake_hits"]), 1)
            self.assertIn("#BPMCHANGE 150", updated["tja"])
            if beats != 4:
                self.assertIn(f"#MEASURE {beats}/4", updated["tja"])

    def test_no_crossing_over_tempo_change_or_long_rest(self):
        chart = replace(self.chart, beats=8, bar_bpms=(180, 150))
        for bars in (["0001", "2"], ["1", "2"], ["0", "1"], ["0", "0"]):
            result = self.model.apply(chart, {"model": "test", "bars": bars}, 9)
            self.assertEqual(result["overtake_hits"], [])
            self.assertEqual(result["tja"], chart.render_tja(bars))

    def test_labels_require_visible_pass_and_are_hidden_from_inputs(self):
        lines = [
            "#SCROLL 2",
            "1",
            "#SCROLL 1",
            "2",
            "#SCROLL 1.01",
            "1",
            "#SCROLL 1",
            "2,",
            "#BPMCHANGE 180",
            "12,",
        ]
        first, second = training.phrases(lines)
        self.assertEqual(first[:, 0].tolist(), [0, 0.25, 0.5, 0.75])
        self.assertEqual(second[:, 0].tolist(), [1, 1.5])
        idx, x = overtake.candidates(first[:, 0], first[:, 1])
        valid, y = training.labels(first, idx)
        self.assertTrue(valid.all())
        self.assertEqual(y.tolist(), [1, 0, 0])
        first[:, 2] = 1
        self.assertFalse(training.labels(first, idx)[1].any())
        np.testing.assert_array_equal(
            x, overtake.candidates(first[:, 0], first[:, 1])[1]
        )

    def test_two_notes_swap_visible_order_in_preview(self):
        chart = replace(self.chart, beats=4, bpm=240, hit_scrolls=(2, 1))
        centers = []
        for lead in (0.4, 0.125):
            with patch.object(video, "LEAD_IN", lead), BytesIO() as stream:
                video._write_frames(stream, chart, ["1200"], 1, raw=True)
                frame = np.frombuffer(stream.getvalue(), dtype=np.uint8).reshape(
                    video.HEIGHT, video.WIDTH, 3
                )
                line = frame[video.LANE_TOP + video.LANE_HEIGHT // 2, video.LANE_X :]
                delta = line[:, 0].astype(int) - line[:, 2]
                centers.append(
                    (
                        np.flatnonzero(delta > 60).mean(),
                        np.flatnonzero(delta < -60).mean(),
                    )
                )
        for (don, ka), lead in zip(centers, (0.4, 0.125)):
            self.assertAlmostEqual(don, 61 + 2 * lead * video.PIXELS_PER_BAR, delta=2)
            self.assertAlmostEqual(
                ka, 61 + (lead + 0.25) * video.PIXELS_PER_BAR, delta=2
            )
        self.assertGreater(centers[0][0], centers[0][1])
        self.assertLess(centers[1][0], centers[1][1])

    def test_missing_onnx_only_affects_c1(self):
        with patch.object(
            overtake, "load_cpu_session", side_effect=ValueError("checksum")
        ):
            with self.assertRaisesRegex(chart_module.ChartConfigError, "「超车」"):
                self.router.generate(self.chart, replace(self.options, specialist="C1"))
            self.assertTrue(self.router.generate(self.chart, self.options)["hits"])
        with self.assertRaises(chart_module.ChartConfigError):
            self.router.switch("C1", "audio8-r2")
