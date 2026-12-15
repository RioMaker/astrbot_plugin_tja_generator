import json
import shutil
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import test_sections
from test_audio8 import audio8, generator
from test_releases import releases

peak = audio8.peak
calibration = audio8.calibration
R6 = releases.CALIBRATED


class CalibrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixture = test_sections.SectionTests
        fixture.setUpClass()
        cls.chart, cls.opts, cls.mel = fixture.chart, fixture.opts, fixture.mel
        cls.model = audio8.AudioEightModel(R6)
        cls.model.verify()

    def generate(self, chart=None, **opts):
        return self.model.generate_features(
            self.mel, chart or self.chart, replace(self.opts, **opts)
        )

    def check_peak(self, result, chart):
        notes = peak.expand(chart, result["bars"])
        self.assertEqual(np.count_nonzero(notes), result["hits"])
        start, value, x = peak.hardest(chart, notes, self.model._policy["peak"])
        plan = result["calibration"]
        self.assertEqual((plan["first"], plan["last"]), (start + 1, start + 4))
        self.assertEqual(plan["peak"], round(value, 4))
        self.assertEqual(plan["peak_nps"], round(x[0], 2))
        self.assertEqual(plan["nps"], round(result["hits"] / chart.duration, 2))
        self.assertEqual(sum(s["hits"] for s in result["sections"]), result["hits"])
        self.assertTrue(1 <= plan["attempts"] <= 3)
        self.assertTrue(json.dumps(result, allow_nan=False))

    def test_target_and_exported_notes_with_rests_and_partial_bar(self):
        chart = replace(self.chart, bar_bpms=(150,) * 8 + (180,) * 16, beats=95)
        result = self.generate(chart, source_constant=9.5)
        self.assertEqual(result, self.generate(chart, source_constant=9.5))
        self.assertIn("LEVEL:8", result["tja"])
        self.assertIn("#MEASURE 3/4", result["tja"])
        self.assertEqual(result["calibration"]["target"], 9.5)
        self.assertEqual(
            set(result["calibration"]["roles"]), {"verse", "chorus", "rest"}
        )
        self.assertTrue(all(not set(b) - {"0"} for b in result["bars"][6:10]))
        self.check_peak(result, chart)
        self.assertTrue(all(len(bar) == 16 for bar in result["bars"][:-1]))
        self.assertEqual(len(result["bars"][-1]), 12)
        with self.assertRaises(audio8.AudioAnalysisError):
            self.generate(replace(chart, offset=-100.0))

    def test_short_clip_never_uses_policy(self):
        chart = replace(self.chart, beats=32)
        with patch.object(self.model, "_action", side_effect=AssertionError):
            result = self.generate(chart)
        self.assertNotIn("calibration", result)
        old = audio8.AudioEightModel(releases.ADAPTIVE)
        self.assertEqual(
            result["tja"], old.generate_features(self.mel, chart, self.opts)["tja"]
        )

    def test_post_specialist_measurement_reads_actual_grid(self):
        service = generator.ChartGenerator()
        service.switch(R6.id, releases.STABLE.id)
        for specialist in ("滚奏", "超车"):
            result = service.generate(
                self.chart,
                replace(self.opts, source_constant=10.5, specialist=specialist),
            )
            self.assertEqual(result["base_version"], R6.id)
            self.check_peak(result, self.chart)

    def test_peak_is_contiguous_and_invariant_to_header_and_padding(self):
        base = np.zeros((12, 48), np.int8)
        base[4:8, ::3] = [1, 2] * 8
        chart = replace(self.chart, beats=48)
        coefs = self.model._policy["peak"]
        i, grade, _ = peak.hardest(chart, base, coefs)
        self.assertEqual(i, 4)
        padded = np.pad(base, ((4, 8), (0, 0)))
        j, second, _ = peak.hardest(replace(self.chart, level=3), padded, coefs)
        self.assertEqual(j, i + 4)
        self.assertAlmostEqual(grade, second)
        valid = np.ones(len(base), bool)
        valid[5] = False
        self.assertLess(peak.hardest(chart, base, coefs, valid)[1], grade)
        self.assertIsNone(peak.hardest(chart, base * 0, coefs))

    def test_total_budget_accounts_for_duration_without_padding(self):
        def describe(lo, hi, bpm):
            mask = np.zeros((24, 48), bool)
            mask[lo:hi, ::6] = True
            return calibration.describe(
                replace(self.chart, bpm=bpm),
                8.5,
                mask,
                self.model._policy["anchors"],
                [0, 24],
                np.zeros(24),
                -np.ones(24),
            )

        first = describe(4, 14, 120)
        self.assertEqual(first.ideal_hits, describe(9, 19, 120).ideal_hits)
        self.assertAlmostEqual(
            first.ideal_hits, describe(4, 14, 240).ideal_hits * 2, delta=1
        )
        self.assertAlmostEqual(
            first.ideal_hits * 2, describe(2, 22, 120).ideal_hits, delta=3
        )
        self.assertIsNone(describe(0, 0, 120))

    def test_burst_both_accents_kept_on_eligible_grids_only(self):
        mask = np.zeros((1, 48), bool)
        mask[0, :7:3] = True
        song = SimpleNamespace(valid=np.ones_like(mask), scores=mask.astype(float))
        state = SimpleNamespace(target=10, emphasis=[1], activity=[1])
        curve = [[9, 1], [11, 1]]

        def burst(options):
            return calibration.add_bursts(
                state, self.chart, options, (16,), mask, song, curve
            )

        auto = replace(self.opts, auto_sections=True, bar_subdivisions=(16,))
        np.testing.assert_array_equal(burst(self.opts), mask)
        np.testing.assert_array_equal(
            burst(replace(auto, allowed_subdivisions=(16,))), mask
        )
        np.testing.assert_array_equal(np.flatnonzero(burst(auto)), [0, 2, 4, 6])
        song.valid[0, 5] = False
        np.testing.assert_array_equal(burst(auto), mask)

    def test_corrupt_policy_does_not_change_existing_pin(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            service = generator.ChartGenerator(folder)
            service.switch(R6.id, releases.STABLE.id)
            pin = folder / "audio8-selection.json"
            saved = pin.read_bytes()
            local = folder / "assets"
            shutil.copytree(audio8.ASSETS, local)
            (local / R6.policy_run / "policy.json").write_text("{}", "utf-8")
            with patch.object(audio8, "ASSETS", local):
                restored = generator.ChartGenerator(folder)
                self.assertEqual(restored.audio_release, releases.LEGACY)
                with self.assertRaises(ValueError):
                    restored.switch(R6.id, releases.LEGACY.id)
            self.assertEqual(pin.read_bytes(), saved)


class BanditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tools = Path(__file__).resolve().parents[1] / "tools"
        with patch.object(sys, "path", [str(tools), *sys.path]):
            import train_calibration

        cls.training = train_calibration

    def test_whole_chart_rating_and_header_are_not_reward_terms(self):
        sample = {
            "peak": 9,
            "clip_grade": 9,
            "hits": 600,
            "ideal_hits": 600,
            "mean_tps": 6,
        }
        curve = [(9, 6, 10)]
        variations = [
            {},
            {"level": 1, "v2": 1, "v3": 2},
            {"peak": 8},
            {"clip_grade": 8},
            {"hits": 300},
            {"mean_tps": 3},
        ]
        rows = {"target": 9, "samples": [sample | diff for diff in variations]}
        np.testing.assert_allclose(
            self.training.rewards(rows, curve), [0, 0, -0.6, -0.4, -0.275, -0.225]
        )

    def test_expected_reward_gradient_with_entropy(self):
        rng = np.random.default_rng(17)
        x = rng.normal(size=(4, 2))
        rewards = rng.normal(size=(4, 3))
        weights = [rng.normal(size=shape) for shape in ((2, 4), 4, (4, 3), 3)]

        def loss():
            a, b, c, d = weights
            p = np.exp(np.tanh(x @ a + b) @ c + d)
            p /= p.sum(axis=1, keepdims=True)
            return (p * (0.04 * np.log(p) - rewards)).sum() / len(x)

        gradients = self.training.gradient(weights, x, rewards, 0.04)
        for w, g in zip(weights, gradients, strict=True):
            direction = rng.normal(size=w.shape)
            delta = 1e-5 * direction
            w += delta
            high = loss()
            w -= 2 * delta
            low = loss()
            w += delta
            self.assertAlmostEqual((high - low) / 2e-5, (direction * g).sum(), places=7)
