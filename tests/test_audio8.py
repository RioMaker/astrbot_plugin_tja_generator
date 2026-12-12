import tempfile
import unittest
from dataclasses import replace
from importlib import import_module
from pathlib import Path
from unittest.mock import patch

import numpy as np
from test_audio_analysis import _render_pulse_track
from test_chart import SCHEMA, defaults
from test_first8 import ROOT, chart_module, first8

audio8 = import_module(f"{ROOT.name}.audio8")
generator = import_module(f"{ROOT.name}.generator")


class AudioEightTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = generator.ChartGenerator()
        cls.pcm = _render_pulse_track(
            sr=22050,
            duration=16.0,
            events=[(i / 6, 0.8 if i % 2 == 0 else 0.4, 180.0, 0.2) for i in range(96)],
        )

    def setUp(self):
        config = defaults(SCHEMA)
        config["chart"].update(bpm=180.0, beats=32, level=8)
        config["model"].update(seed=17, subdivision="16")
        request = chart_module.ChartRequest.from_config(config, ROOT, [])
        self.chart = replace(
            request, mode="audio", audio_name="pulse.wav", audio_path=ROOT / "pulse.wav"
        )
        self.options = replace(
            first8.GenerationOptions.from_config(config, self.chart), audio_pcm=self.pcm
        )

    def test_both_models_are_routed_and_audio_seed_is_repeatable(self):
        self.assertEqual(self.options.source_constant, 8.0)
        audio = self.model.generate(self.chart, self.options)
        self.assertEqual(audio["model"], "20261212-152124-audio8")
        self.assertEqual(audio, self.model.generate(self.chart, self.options))
        previous = self.model.generate(
            replace(self.chart, mode="parameters", audio_path=None, audio_name=""),
            replace(self.options, audio_pcm=None),
        )
        self.assertEqual(previous["model"], "20261209-111400-first8")
        self.assertNotEqual(audio["bars"], previous["bars"])

    def test_placement_depends_on_music_and_target_constant(self):
        counts = []
        for constant in (7.5, 8.5, 9.5):
            result = self.model.generate(
                self.chart, replace(self.options, source_constant=constant)
            )
            self.assertEqual(
                result["hits"], sum(c != "0" for b in result["bars"] for c in b)
            )
            counts.append(result["hits"])
        self.assertLess(counts[0], counts[1])
        self.assertLess(counts[1], counts[2])
        shifted = self.model.generate(
            self.chart,
            replace(
                self.options, source_constant=9.5, audio_pcm=np.roll(self.pcm, 1838)
            ),
        )
        self.assertNotEqual(
            [c != "0" for c in "".join(result["bars"])],
            [c != "0" for c in "".join(shifted["bars"])],
        )

    def test_positive_offset_and_partial_measure_never_hit_padding(self):
        # At 180 BPM the audio starts two beats in and lasts exactly four beats.
        pcm = self.pcm[: 4 * 7350]
        result = self.model.generate(
            replace(self.chart, offset=2 / 3, beats=7),
            replace(self.options, audio_pcm=pcm),
        )
        self.assertEqual([len(bar) for bar in result["bars"]], [16, 12])
        self.assertIn("#MEASURE 3/4", result["tja"])
        cells = "".join(result["bars"])
        self.assertEqual(cells[:8], "0" * 8)
        self.assertEqual(cells[24:], "0" * 4)
        self.assertGreater(result["hits"], 0)

    def test_invalid_or_missing_audio_cannot_use_the_parameter_model(self):
        for chart, pcm in (
            (replace(self.chart, audio_path=None), self.pcm),
            (replace(self.chart, offset=-30.0), self.pcm),
            (self.chart, np.zeros(22050)),
            (self.chart, np.full(22050, np.nan)),
            (self.chart, np.zeros(100)),
        ):
            with self.assertRaises(audio8.AudioAnalysisError):
                self.model.generate(chart, replace(self.options, audio_pcm=pcm))
        self.assertGreater(self.model.generate(self.chart, self.options)["hits"], 0)

    def test_grid_limits_and_priority_on_mixed_grid(self):
        scores = np.zeros(48, dtype=np.float32)
        scores[[0, 3, 6, 9]] = 0.9
        auto = replace(self.options, auto_sections=True)
        for opts, stride in (
            (self.options, 2),
            (auto, 3),
            (replace(auto, allowed_subdivisions=(24,)), 2),
            (replace(auto, allowed_subdivisions=(16, 24)), 3),
        ):
            mask = audio8._grid_mask(scores, (24,), opts)
            np.testing.assert_array_equal(
                np.flatnonzero(mask), np.arange(0, 48, stride)
            )
        probs = np.array([0.1, 0.7, 0.9, 0.1, 0.5])
        self.assertEqual(audio8._select_hits(probs, np.ones(5, dtype=bool)), [2, 4])

    def test_windows_share_color_history_and_do_not_collide_on_boundary(self):
        class Placement:
            calls = 0

            def run(session, outputs, inputs):
                session.calls += 1
                np.testing.assert_array_equal(inputs["cond"], [[0.0, 1.0, 0.25]])
                self.assertEqual(inputs["frames"].shape, (1, 384, 255))
                logits = np.full((1, 384), -40.0, dtype=np.float32)
                logits[0, [370, 373, 380, 383] if session.calls == 1 else [0, 2]] = 40.0
                return logits, np.zeros((1, 384, 24), dtype=np.float32)

        class Color:
            def run(self, outputs, inputs):
                history.append((inputs["history"].copy(), inputs["gaps"].copy()))
                return (np.array([[40.0, -40.0]], dtype=np.float32),)

        history = []
        model = audio8.AudioEightModel()
        model._runtime = (Placement(), Color(), "test")
        result = model.generate(
            replace(self.chart, beats=33, course="Edit"),
            replace(self.options, subdivision=48, source_constant=8.5),
        )
        self.assertEqual(result["hits"], 5)
        self.assertEqual(result["bars"][-1], "002000000000")
        np.testing.assert_array_equal(history[0][0], [[0, 0, 0, 0]])
        np.testing.assert_array_equal(history[0][1], [[13, 13, 13, 13]])
        np.testing.assert_array_equal(history[-1][0], [[2, 2, 2, 2]])
        np.testing.assert_array_equal(history[-1][1], [[13, 13, 6, 3]])

    def test_both_graphs_are_verified(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for filename in ("manifest.json", "placement.onnx", "color.onnx"):
                (folder / filename).write_bytes((audio8.ASSETS / filename).read_bytes())
            for graph in ("color.onnx", "placement.onnx"):
                (folder / graph).write_bytes(b"invalid")
                with (
                    self.subTest(graph=graph),
                    patch.object(audio8, "ASSETS", folder),
                    self.assertRaisesRegex(ValueError, f"checksum mismatch: {graph}"),
                ):
                    audio8.AudioEightModel().generate(self.chart, self.options)

    def test_inference_slot_is_shared(self):
        for mode in ("audio", "parameters"):
            with self.model._lock, self.assertRaises(generator.InferenceBusyError):
                self.model.generate(replace(self.chart, mode=mode), self.options)
