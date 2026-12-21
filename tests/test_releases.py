import json
import shutil
import tempfile
import unittest
from dataclasses import replace
from importlib import import_module
from pathlib import Path
from unittest.mock import patch

import numpy as np
from test_audio8 import audio8, generator
from test_audio_analysis import _render_pulse_track
from test_chart import SCHEMA, defaults
from test_first8 import ROOT, chart_module, first8

releases = import_module(f"{ROOT.name}.releases")
coloring = import_module(f"{ROOT.name}.coloring")
R1, R2, R3, R4 = "audio8-r1", "audio8-r2", "audio8-r3", "audio8-r4"
R4_GRU = "audio8-r4-gru"
R5 = "audio8-r5"
R6 = "audio8-r6"
R8 = "audio8-r8"
R9 = "audio8-r9"
R10 = "audio8-r10"


class RegistryTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.path = Path(work.name)
        self.generator = generator.ChartGenerator(self.path)
        self.state = self.path / "audio8-selection.json"

    def test_can_pin_default_and_restore_a_previous_version(self):
        self.assertEqual(self.generator.catalog()["active"], R2)
        self.assertFalse(self.generator.catalog()["pinned"])
        for version in (R2, R4, R3, R4_GRU, R5, R6, R8, R9, R10, R3, R1, R2):
            active = self.generator.catalog()["active"]
            result = self.generator.switch(version, active)
            self.assertTrue(result["pinned"])
            self.assertEqual(result["active"], version)
            self.generator = generator.ChartGenerator(self.path)
            self.assertEqual(result, self.generator.catalog())
        self.assertEqual(
            set(result["benchmark"]["versions"]),
            {R1, R2, R3, R4, R4_GRU, R5, R6, R8, R9},
        )
        self.assertEqual(result["benchmark"]["temperature"], 0.75)
        self.assertEqual(result["test_benchmark"]["split"], "test")
        for report in (result["benchmark"], result["test_benchmark"]):
            scores = report["versions"]
            self.assertEqual(scores[R5], scores[R4])
            self.assertEqual(scores[R6], scores[R5])
            self.assertEqual(set(report["calibration"]["versions"]), {R2, R5, R6})
            self.assertEqual(set(report["sections"]["versions"]), {R4, R5})
            self.assertEqual(
                {scores[v]["common"] for v in (R1, R2, R3, R4, R4_GRU, R5, R6)},
                {scores[R1]["common"]},
            )
            self.assertLess(scores[R8]["rhythm_jsd"], scores[R4]["rhythm_jsd"])
            self.assertLess(scores[R8]["rhythm_bi_jsd"], scores[R4]["rhythm_bi_jsd"])
            self.assertLess(scores[R9]["rhythm_jsd"], scores[R4]["rhythm_jsd"])
            self.assertLess(scores[R9]["rhythm_bi_jsd"], scores[R4]["rhythm_bi_jsd"])
            self.assertGreater(scores[R9]["triple"], scores[R4]["triple"])
            self.assertGreater(scores[R9]["color"], scores[R4]["color"])
            self.assertEqual(
                {scores[v]["size"] for v in (R2, R3)}, {scores[R1]["size"]}
            )
            self.assertEqual(scores[R4]["color"], scores[R2]["color"])
            self.assertEqual(scores[R4_GRU]["color"], scores[R3]["color"])
            self.assertEqual(scores[R4_GRU]["big_f1"], scores[R4]["big_f1"])
            self.assertEqual(scores[R4]["big_near"], 0)
            self.assertGreater(scores[R4]["big_f1"], scores[R2]["big_f1"])
            for release in (R2, R3, R4, R4_GRU, R8):
                s = scores[release]
                self.assertLess(s["stamina"], s["balanced"])
                self.assertLess(s["balanced"], s["complex"])
                self.assertLessEqual(s["ordered"], s["style_windows"])

    def test_missing_joint_model_keeps_previous_pin(self):
        self.generator.switch(R8, R2)
        saved = self.state.read_bytes()
        for version in (R9, R10):
            with (
                self.subTest(version=version),
                patch.object(
                    audio8.audio8m, "load_manifest", side_effect=FileNotFoundError
                ),
                self.assertRaises(FileNotFoundError),
            ):
                self.generator.switch(version, R8)
            self.assertEqual(self.generator.catalog()["active"], R8)
            self.assertEqual(self.state.read_bytes(), saved)

    def test_missing_optional_graph_on_restart_keeps_saved_pin(self):
        self.generator.switch(R3, R2)
        saved = self.state.read_bytes()
        missing = self.path / "missing"
        with patch.object(audio8, "ASSETS", missing):
            restored = generator.ChartGenerator(self.path).catalog()
            self.assertEqual(restored["active"], R1)
            self.assertTrue(restored["warning"])
            self.assertFalse(restored["pinned"])
        self.assertEqual(self.state.read_bytes(), saved)
        self.assertEqual(generator.ChartGenerator(self.path).catalog()["active"], R3)

    def test_unknown_stale_and_busy_requests_never_write(self):
        for invalid in ("../../color.onnx", "", 1, None, []):
            with (
                self.subTest(invalid=invalid),
                self.assertRaises(chart_module.ChartConfigError),
            ):
                self.generator.switch(invalid, R2)
        with self.assertRaises(generator.InferenceBusyError):
            self.generator.switch(R3, R1)
        with self.generator._lock, self.assertRaises(generator.InferenceBusyError):
            self.generator.switch(R3, R2)
        self.assertFalse(self.state.exists())
        self.assertEqual(self.generator.catalog()["active"], R2)

    def test_broken_graph_palette_or_write_cannot_change_active_or_pinned(self):
        self.generator.switch(R1, R2)
        current = self.generator._audio
        saved = self.state.read_bytes()
        local = self.path / "test-assets"
        shutil.copytree(audio8.ASSETS, local)
        for name in ("color_gru.onnx", "palette.json"):
            file = local / releases.EXPERIMENTAL.extras / name
            file.write_bytes(b"corrupt")
            with patch.object(audio8, "ASSETS", local), self.assertRaises(ValueError):
                self.generator.switch(R3, R1)
            self.assertIs(self.generator._audio, current)
            self.assertEqual(self.state.read_bytes(), saved)
        with (
            patch.object(generator.os, "replace", side_effect=OSError),
            self.assertRaises(OSError),
        ):
            self.generator.switch(R2, R1)
        self.assertIs(self.generator._audio, current)
        self.assertEqual(self.state.read_bytes(), saved)
        self.assertEqual(set(self.path.iterdir()), {self.state, local})

    def test_invalid_pins_warn_and_allow_recovery(self):
        for damaged in (
            "{",
            '{"version": "future"}',
            '{"version": "audio8-r3","hashes": {}}',
        ):
            self.state.write_text(damaged, "utf-8")
            service = generator.ChartGenerator(self.path)
            self.assertEqual(service.catalog()["active"], R1)
            self.assertTrue(service.catalog()["warning"])
            self.assertFalse(service.switch(R2, R1)["warning"])

    def test_missing_or_mismatched_scores_are_not_advertised(self):
        payload = json.loads(releases.SCORES.read_bytes())
        payload["versions"][R3]["hashes"]["gru"] = "earlier"
        with patch.object(releases, "SCORES", self.path / "report.json"):
            self.assertIsNone(releases.score_report())
            releases.SCORES.write_text(json.dumps(payload), "utf-8")
            self.assertEqual(
                set(releases.score_report()["versions"]),
                {R1, R2, R4, R4_GRU, R5, R6, R8, R9},
            )
            releases.SCORES.write_text("broken", "utf-8")
            self.assertEqual(self.generator.switch(R1, R2)["active"], R1)

    def test_stale_policy_scores_do_not_hide_other_benchmarks(self):
        run = Path("audio8") / releases.CALIBRATED.policy_run
        payload = json.loads((releases.MODEL_DIR / run / "test.json").read_bytes())
        payload["versions"][R6]["hashes"]["policy"] = "older"
        (self.path / run).mkdir(parents=True)
        (self.path / run / "test.json").write_text(json.dumps(payload), "utf-8")
        with patch.object(releases, "MODEL_DIR", self.path):
            result = releases.score_report(test=True)
            self.assertIsNone(result["calibration"])
            self.assertIn(R6, result["versions"])

    def test_timing_is_scored_separately_per_split(self):
        catalog = self.generator.catalog()
        for key, groups, fixed, follow in (
            ("benchmark", 78, (983, 2582), (2196, 2554)),
            ("test_benchmark", 87, (1072, 2837), (2331, 2824)),
        ):
            with self.subTest(key=key):
                timing = catalog[key]["timing"]
                self.assertEqual(timing["groups"], groups)
                self.assertNotEqual(timing["groups"], catalog[key]["groups"])
                self.assertEqual(timing["beats"], 32)
                self.assertEqual(timing["tolerance_ms"], 50)
                for clock, (matched, predicted) in (
                    ("fixed", fixed),
                    ("follow", follow),
                ):
                    self.assertEqual(set(timing[clock]), {"original", "ramp", "step"})
                    self.assertAlmostEqual(
                        timing[clock]["ramp"], 2 * matched / (32 * groups + predicted)
                    )

    def test_first_beat_score_counts_clips_separately(self):
        for path, expected in (
            (releases.TIMING_SCORES, (71, 72)),
            (releases.TEST_TIMING_SCORES, (80, 81)),
        ):
            raw = json.loads(path.read_bytes())
            for clock, count in zip(("fixed", "follow"), expected):
                self.assertEqual(raw[clock]["original"]["first_within_30ms"], count)
                for item in raw[clock].values():
                    self.assertLessEqual(item["first_within_30ms"], raw["groups"])

    def test_bad_timing_does_not_hide_other_scores_or_prevent_switching(self):
        payload = json.loads(releases.TIMING_SCORES.read_bytes())
        path = self.path / "timing.json"
        with patch.object(releases, "TIMING_SCORES", path):
            self.assertIsNone(releases.score_report()["timing"])
            for invalid in (
                {"split": "test"},
                {"algorithm_sha256": "stale"},
                {"groups": 0},
                {"beats": 8},
                {"tolerance_ms": 100},
                {"follow": {}},
                {"fixed": {"original": {"matched": 9000, "predicted": 10}}},
                {"fixed": {"original": {"matched": True, "predicted": 10}}},
            ):
                with self.subTest(invalid=invalid):
                    path.write_text(json.dumps(payload | invalid), "utf-8")
                    report = releases.score_report()
                    self.assertIsNone(report["timing"])
                    self.assertIn(R3, report["versions"])
            path.write_text("broken", "utf-8")
            result = self.generator.switch(R4_GRU, R2)
            self.assertEqual(result["active"], R4_GRU)
            self.assertIsNone(result["benchmark"]["timing"])
            self.assertIsNotNone(result["test_benchmark"]["timing"])

    def test_gear_hints_match_published_test_scores(self):
        report = releases.score_report(test=True)
        hints = SCHEMA["model"]["items"]
        for version in (R1, R2, R3, R4, R4_GRU, R5, R6):
            scores = report["versions"][version]
            self.assertIn(f"{scores['color']:.2%}", hints["audio_style"]["hint"])
            self.assertIn(f"{scores['big_f1']:.2%}", hints["audio_big"]["hint"])
        for clock in ("fixed", "follow"):
            ramp = report["timing"][clock]["ramp"]
            self.assertIn(f"{ramp:.2%}", hints["audio_timing"]["hint"])


class AudioColorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pcm = _render_pulse_track(
            sr=22050,
            duration=16,
            events=[(i / 6, 0.8 if i % 2 == 0 else 0.4, 180.0, 0.2) for i in range(96)],
        )

    def setUp(self):
        self.config = defaults(SCHEMA)
        self.config["model"].update(seed=17, subdivision="16")
        self.config["chart"].update(beats=32, bpm=180, level=10)
        self.chart = replace(
            chart_module.ChartRequest.from_config(self.config, ROOT, []),
            mode="audio",
            audio_name="pulse.wav",
            audio_path=ROOT / "pulse.wav",
        )

    def test_r1_to_r3_preserve_positions_and_sizes_across_bar_boundary(self):
        service = generator.ChartGenerator()
        base = replace(
            first8.GenerationOptions.from_config(self.config, self.chart),
            audio_pcm=self.pcm,
        )
        self.assertEqual((base.style, base.temperature), ("balanced", 0.75))
        chart = replace(self.chart, beats=43)
        reference = audio8.AudioEightModel(releases.LEGACY).generate(chart, base)

        def positions(result):
            cells = map(int, "".join(result["bars"]))
            return [int(v > 0) + int(v >= 3) for v in cells]

        for version in (R2, R3, R1):
            service.switch(version, service.catalog()["active"])
            result = service.generate(chart, base)
            self.assertEqual(result["model_version"], version)
            self.assertEqual(result, service.generate(chart, base))
            self.assertEqual(positions(reference), positions(result))
            cold = service.generate(chart, replace(base, temperature=0.1))
            hot = service.generate(chart, replace(base, temperature=2.0))
            self.assertEqual(positions(cold), positions(hot))
            self.assertEqual(positions(cold), positions(reference))
            if version == R1:
                self.assertEqual(cold, reference)
                self.assertEqual(hot, reference)
                with self.assertRaises(chart_module.ChartConfigError):
                    service.generate(chart, replace(base, require_audio_controls=True))
            else:
                self.assertNotEqual(cold["bars"], hot["bars"])
        with self.assertRaises(generator.InferenceBusyError):
            service.generate(chart, replace(base, expected_version=R2))

    def test_style_lanes_in_order_on_runs_crossing_the_eighth_bar(self):
        ticks = np.r_[np.arange(324, 420, 3), np.arange(435, 474, 3)]
        n = len(ticks)
        sizes = np.arange(n) % 4 + 1
        for release in (releases.STABLE, releases.EXPERIMENTAL):
            model = audio8.AudioEightModel(release)
            rates = []
            for style in coloring.STYLES:
                result = coloring.recolor(
                    ticks,
                    np.zeros((n, 24), np.float32),
                    sizes,
                    np.zeros((1, 3), np.float32),
                    model._runtime[1],
                    *model._colors,
                    seed=123,
                    temperature=0.75,
                    style=style,
                    first_draws=np.random.default_rng(123).random(n),
                )
                np.testing.assert_array_equal(result >= 3, sizes >= 3)
                rates.append(
                    int(np.count_nonzero(np.diff(result % 2)[np.diff(ticks) == 3]))
                )
            self.assertEqual(rates, sorted(rates))
            self.assertEqual(len(set(rates)), 3)
        self.assertEqual(list(coloring.burst_bounds(ticks)), [(0, 32), (32, n)])

    def test_settings_are_separate_and_validated(self):
        self.config["model"].update(audio_style="stamina", style="complex")
        self.config["sampling"].update(audio_temperature=1.5, temperature=0.9)
        for mode, expected in (
            ("audio", ("stamina", 1.5)),
            ("parameters", ("complex", 0.9)),
        ):
            options = first8.GenerationOptions.from_config(
                self.config, replace(self.chart, mode=mode)
            )
            self.assertEqual((options.style, options.temperature), expected)
        for invalid in (0, 2.1, float("nan"), [], True):
            self.config["sampling"]["audio_temperature"] = invalid
            with self.assertRaises(chart_module.ChartConfigError):
                first8.GenerationOptions.from_config(self.config, self.chart)
        self.config["sampling"]["audio_temperature"] = 0.75
        self.config["model"]["audio_style"] = "invalid"
        with self.assertRaises(chart_module.ChartConfigError):
            first8.GenerationOptions.from_config(self.config, self.chart)
